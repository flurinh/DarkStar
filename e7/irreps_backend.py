"""Equivariant-op backend abstraction.

Every equivariant primitive the encoder uses goes through an ``IrrepsBackend`` so
the compiled cuEquivariance kernels (``CuetBackend``, CUDA) can be swapped for a
pure-torch oracle (``RefBackend``, CPU/CI) with NO hard import at module load
(E7/DESIGN §8). ``make_backend('cuet')`` on a CPU-only or import-failing box
degrades to ``RefBackend`` instead of crashing.

Phase-0 scope (resolves de-risk open-question #3): cuet is exercised on the
**invariant (0e) path** — the encoder asks the backend only for 0e→0e linears, so
``CuetBackend`` wires ``cuet.Linear`` onto the real forward path on GPU while the
geometric transformation laws (dipole, quadrupole, pseudoscalar) are checked in
explicit Cartesian torch (basis-unambiguous, CPU). ``RefBackend`` additionally
implements a full block-diagonal equivariant linear + Wigner-D rotate (l=0,1,2) +
parity reflect so the equivariance/oracle unit tests have a genuine reference.
Full 1o/2e tensor products through cuet (with ``SphericalHarmonics`` basis
matching) are a Phase-1 gate.

Layout convention: irreps strings are ``"Ax0e + Bx1o + Cx2e + Dx0o"``; feature
tensors are ``mul_ir`` (e3nn default) — a block for irrep ``(mul, l)`` occupies
``mul*(2l+1)`` contiguous columns laid out as ``[mul, 2l+1]`` (mul-major).
"""
from __future__ import annotations

import abc
import re
import warnings
from typing import List, Tuple

import torch
import torch.nn as nn

_IRREP_RE = re.compile(r"^\s*(?:(\d+)\s*x\s*)?(\d+)([eo])\s*$")


def parse_irreps(s: str) -> List[Tuple[int, int, int]]:
    """'4x0e + 2x1o' -> [(mul, l, p), ...] with p=+1 (even) / -1 (odd)."""
    out: List[Tuple[int, int, int]] = []
    for tok in s.split("+"):
        m = _IRREP_RE.match(tok)
        if not m:
            raise ValueError(f"bad irrep token {tok!r} in {s!r}")
        mul = int(m.group(1)) if m.group(1) else 1
        l = int(m.group(2))
        p = 1 if m.group(3) == "e" else -1
        if l > 2:
            raise NotImplementedError("RefBackend supports l<=2 (Phase 0)")
        out.append((mul, l, p))
    return out


def irreps_dim(s: str) -> int:
    return sum(mul * (2 * l + 1) for mul, l, _ in parse_irreps(s))


# ───────────────────────── l=2 ↔ traceless-symmetric 3×3 ─────────────────────
def _vec5_to_mat3(v: torch.Tensor) -> torch.Tensor:
    """[...,5] -> [...,3,3] traceless symmetric (self-consistent oracle basis)."""
    v0, v1, v2, v3, v4 = (v[..., i] for i in range(5))
    zero = torch.zeros_like(v0)
    row0 = torch.stack([v0, v2, v3], dim=-1)
    row1 = torch.stack([v2, v1, v4], dim=-1)
    row2 = torch.stack([v3, v4, -(v0 + v1) + zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _mat3_to_vec5(m: torch.Tensor) -> torch.Tensor:
    return torch.stack([m[..., 0, 0], m[..., 1, 1], m[..., 0, 1],
                        m[..., 0, 2], m[..., 1, 2]], dim=-1)


class IrrepsBackend(abc.ABC):
    """Swappable equivariant primitives. Only ``linear`` differs between backends;
    ``rotate``/``reflect``/``dim`` are shared, device-agnostic torch (usable as the
    correctness oracle for both)."""

    name: str = "base"

    @abc.abstractmethod
    def linear(self, irreps_in: str, irreps_out: str, *, bias: bool = False) -> nn.Module:
        ...

    def dim(self, irreps: str) -> int:
        return irreps_dim(irreps)

    def rotate(self, feats: torch.Tensor, irreps: str, R: torch.Tensor) -> torch.Tensor:
        """Apply Wigner-D(R) blockwise. feats [..., dim]; R [3,3] proper rotation."""
        specs = parse_irreps(irreps)
        R = R.to(feats.dtype).to(feats.device)
        out = []
        off = 0
        for mul, l, _ in specs:
            d = 2 * l + 1
            seg = feats[..., off:off + mul * d].reshape(*feats.shape[:-1], mul, d)
            if l == 0:
                rot = seg
            elif l == 1:
                rot = torch.einsum("ij,...mj->...mi", R, seg)
            else:  # l == 2
                M = _vec5_to_mat3(seg)
                M = torch.einsum("ij,...jk,lk->...il", R, M, R)
                rot = _mat3_to_vec5(M)
            out.append(rot.reshape(*feats.shape[:-1], mul * d))
            off += mul * d
        return torch.cat(out, dim=-1)

    def reflect(self, feats: torch.Tensor, irreps: str) -> torch.Tensor:
        """Full inversion (P = -I): multiply each block by its parity label p."""
        specs = parse_irreps(irreps)
        out = []
        off = 0
        for mul, l, p in specs:
            d = 2 * l + 1
            seg = feats[..., off:off + mul * d]
            out.append(seg * float(p))
            off += mul * d
        return torch.cat(out, dim=-1)


# ───────────────────────────── pure-torch reference ─────────────────────────
class _RefLinear(nn.Module):
    """Block-diagonal equivariant linear (mul_ir layout). One weight matrix
    [mul_out, mul_in] per matched irrep (l, p), shared across the 2l+1 components;
    optional bias only on 0e blocks (a constant is 0e-equivariant)."""

    def __init__(self, irreps_in: str, irreps_out: str, bias: bool = False):
        super().__init__()
        self.in_specs = parse_irreps(irreps_in)
        self.out_specs = parse_irreps(irreps_out)
        self.irreps_in, self.irreps_out = irreps_in, irreps_out
        # index input blocks by (l, p)
        in_by_key = {}
        off = 0
        for mul, l, p in self.in_specs:
            in_by_key[(l, p)] = (off, mul)
            off += mul * (2 * l + 1)
        self.in_dim = off
        self.weights = nn.ParameterDict()
        self.biases = nn.ParameterDict()
        self._plan = []  # (out_off, out_mul, l, in_off, in_mul, wkey)
        off = 0
        for j, (mul, l, p) in enumerate(self.out_specs):
            key = (l, p)
            if key in in_by_key:
                in_off, in_mul = in_by_key[key]
                wkey = f"w{j}"
                w = nn.Parameter(torch.empty(mul, in_mul))
                nn.init.kaiming_uniform_(w, a=5 ** 0.5)
                self.weights[wkey] = w
                self._plan.append((off, mul, l, in_off, in_mul, wkey))
                if bias and l == 0 and p == 1:
                    self.biases[wkey] = nn.Parameter(torch.zeros(mul))
            off += mul * (2 * l + 1)
        self.out_dim = off

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(*x.shape[:-1], self.out_dim)
        for out_off, out_mul, l, in_off, in_mul, wkey in self._plan:
            d = 2 * l + 1
            seg = x[..., in_off:in_off + in_mul * d].reshape(*x.shape[:-1], in_mul, d)
            w = self.weights[wkey]
            mixed = torch.einsum("oi,...id->...od", w, seg)  # mix multiplicities
            if wkey in self.biases:
                mixed = mixed + self.biases[wkey].reshape(out_mul, 1)
            out[..., out_off:out_off + out_mul * d] = mixed.reshape(*x.shape[:-1], out_mul * d)
        return out


class RefBackend(IrrepsBackend):
    name = "ref"

    def linear(self, irreps_in: str, irreps_out: str, *, bias: bool = False) -> nn.Module:
        return _RefLinear(irreps_in, irreps_out, bias=bias)


# ───────────────────────────── cuEquivariance ───────────────────────────────
class _CuetLinearWrap(nn.Module):
    """Wraps cuet.Linear (mul_ir layout, O3). Flattens leading batch dims to
    [B*, dim] contiguous (cuet requires 2D contiguous CUDA input)."""

    def __init__(self, irreps_in: str, irreps_out: str, bias: bool = False):
        super().__init__()
        import cuequivariance as cue
        import cuequivariance_torch as cuet
        with cue.assume(cue.O3):
            self._in = cue.Irreps(_to_cue(irreps_in))
            self._out = cue.Irreps(_to_cue(irreps_out))
            # keep mul_ir (e3nn layout) to match RefBackend's basis; explicit to silence the warning
            self.lin = cuet.Linear(self._in, self._out, layout=cue.mul_ir)
        self.in_dim = self._in.dim
        self.out_dim = self._out.dim
        # bias is equivariant ONLY on even scalars (0e). Add a learnable bias on those columns.
        self.bias = None
        if bias:
            mask = torch.zeros(self.out_dim)
            off = 0
            for mul, l, p in parse_irreps(irreps_out):
                if l == 0 and p == 1:
                    mask[off:off + mul] = 1.0
                off += mul * (2 * l + 1)
            self.register_buffer("bias_mask", mask)
            self.bias = nn.Parameter(torch.zeros(self.out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        y = self.lin(x.reshape(-1, x.shape[-1]).contiguous())
        if self.bias is not None:
            y = y + self.bias * self.bias_mask
        return y.reshape(*lead, self.out_dim)


def _to_cue(s: str) -> str:
    # our token 'Ax0e' matches cue's 'Ax0e' format directly
    return " + ".join(tok.strip() for tok in s.split("+"))


class CuetBackend(IrrepsBackend):
    name = "cuet"

    def linear(self, irreps_in: str, irreps_out: str, *, bias: bool = False) -> nn.Module:
        return _CuetLinearWrap(irreps_in, irreps_out, bias=bias)


def make_backend(name: str = "cuet") -> IrrepsBackend:
    """Guarded factory. 'cuet' needs the compiled CUDA kernels AND a live GPU;
    anything missing falls back to RefBackend with a warning (never crashes)."""
    if name == "ref":
        return RefBackend()
    if name == "cuet":
        try:
            import cuequivariance  # noqa: F401
            import cuequivariance_torch  # noqa: F401
            if not torch.cuda.is_available():
                raise RuntimeError("cuet kernels are CUDA-only; no GPU visible")
            return CuetBackend()
        except Exception as e:  # ImportError, RuntimeError, arch mismatch, …
            warnings.warn(f"cuet backend unavailable ({e}); falling back to RefBackend")
            return RefBackend()
    raise ValueError(f"unknown backend {name!r}")
