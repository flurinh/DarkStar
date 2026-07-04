"""
slot_ae.py
==========

Slot autoencoder over laminate subgraphs (plain PyTorch, CPU-friendly).

    encoder : node features -> typed-edge message passing (FoF vs anchor
              bridges) -> SLOT ATTENTION -> K slot latents  z (K, D)
    decoder : n query vectors cross-attend to the slots -> n positions.
              Queries are noise, so the decoder is a conditional SET
              generator: it can regenerate the geometry at ANY n from the
              same latents (matches the any-N extraction of laminates.py).
    loss    : bidirectional chamfer on positions — the placeholder
              geometry loss; the loss menu (velocities, masking /
              latent stabilization, cross-N consistency, physics heads)
              is deliberately deferred.

Units: positions enter/leave the network divided by S_POS = 10 Mpc — a
GLOBAL constant (never per-sample normalization: absolute extent stays a
feature).  Chamfer is reported in Mpc.

Usage:
    python slot_ae.py --steps 400          # train demo on the fixed-law bank
    python slot_ae.py --encode-bank 6      # dump latents + G tables for the
                                           # later dark-energy probe
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

from laminates import LaminateBank

S_POS = 10.0        # Mpc     -> feature units (global constants, not
S_VEL = 100.0       # km/s       per-sample normalization)


# ----------------------------------------------------------------------------
# data adapter
# ----------------------------------------------------------------------------

class BankAdapter:
    """Wraps a LaminateBank; standardizes properties with GLOBAL stats
    (from laminate 0) and emits torch tensors."""

    def __init__(self, bank: LaminateBank):
        self.bank = bank
        p0 = bank.laminate(0)["props"]
        self.p_mu = p0.mean(0)
        self.p_sd = p0.std(0) + 1e-9

    def sample(self, n: int, rng: np.random.Generator,
               laminate=None) -> dict:
        s = self.bank.extract(n, laminate=laminate, rng=rng)
        props = (s["props"] - self.p_mu) / self.p_sd
        x = np.concatenate([s["pos"] / S_POS, s["vel"] / S_VEL, props],
                           axis=1)
        e = s["edges"]
        if len(e) == 0:                       # N=1 corner: self-loop
            e = np.zeros((1, 2), np.int64)
            et = np.zeros(1, np.int64)
        else:                                 # symmetrize for directed MP
            e = np.concatenate([e, e[:, ::-1]], axis=0)
            et = np.concatenate([s["edge_type"], s["edge_type"]])
        return dict(
            x=torch.tensor(x, dtype=torch.float32),
            pos=torch.tensor(s["pos"] / S_POS, dtype=torch.float32),
            edges=torch.tensor(np.ascontiguousarray(e), dtype=torch.long),
            etype=torch.tensor(et, dtype=torch.long),
            G=torch.tensor(s["G"], dtype=torch.float32),
            laminate=s["laminate"], n=s["n"])


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------

class EdgeMP(nn.Module):
    """One round of typed-edge message passing (mean aggregation)."""

    def __init__(self, d: int):
        super().__init__()
        self.type_emb = nn.Embedding(2, 8)
        self.msg = nn.Sequential(nn.Linear(2 * d + 4 + 8, d), nn.SiLU(),
                                 nn.Linear(d, d))
        self.upd = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(),
                                 nn.Linear(d, d))

    def forward(self, h, pos, edges, etype):
        src, dst = edges[:, 0], edges[:, 1]
        rel = pos[dst] - pos[src]
        dist = rel.norm(dim=1, keepdim=True)
        m = self.msg(torch.cat([h[src], h[dst], rel, dist,
                                self.type_emb(etype)], dim=1))
        agg = torch.zeros_like(h).index_add_(0, dst, m)
        cnt = torch.zeros(h.size(0), 1).index_add_(
            0, dst, torch.ones(len(dst), 1)).clamp(min=1)
        return h + self.upd(torch.cat([h, agg / cnt], dim=1))


class SlotAttention(nn.Module):
    """Locatello et al. slot attention (K slots, iterative)."""

    def __init__(self, k: int, d: int, iters: int = 3):
        super().__init__()
        self.k, self.d, self.iters = k, d, iters
        self.mu = nn.Parameter(torch.randn(1, k, d) * 0.3)
        self.logsig = nn.Parameter(torch.zeros(1, k, d) - 1.0)
        self.q = nn.Linear(d, d, bias=False)
        self.kk = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(),
                                 nn.Linear(d, d))
        self.n_in = nn.LayerNorm(d)
        self.n_s = nn.LayerNorm(d)
        self.n_m = nn.LayerNorm(d)

    def forward(self, h):                                # h: (n, d)
        n = h.size(0)
        h = self.n_in(h)
        k_, v_ = self.kk(h), self.v(h)
        slots = self.mu[0] + self.logsig[0].exp() * torch.randn(
            self.k, self.d)
        for _ in range(self.iters):
            q_ = self.q(self.n_s(slots)) * self.d ** -0.5
            att = torch.softmax(q_ @ k_.T, dim=0)        # over SLOTS
            att = att / att.sum(dim=1, keepdim=True).clamp(min=1e-8)
            upd = att @ v_                               # (k, d)
            slots = self.gru(upd, slots)
            slots = slots + self.mlp(self.n_m(slots))
        return slots                                     # (k, d)


class SlotEncoder(nn.Module):
    def __init__(self, d_in: int, d: int = 64, k_slots: int = 8,
                 mp_rounds: int = 3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(),
                                 nn.Linear(d, d))
        self.mps = nn.ModuleList([EdgeMP(d) for _ in range(mp_rounds)])
        self.slots = SlotAttention(k_slots, d)

    def forward(self, x, pos, edges, etype):
        h = self.inp(x)
        for mp in self.mps:
            h = mp(h, pos, edges, etype)
        return self.slots(h)


class SlotDecoder(nn.Module):
    """n noise queries cross-attend to the slots -> n positions.
    A conditional set generator: any n from the same latents."""

    def __init__(self, d: int = 64, d_q: int = 32, rounds: int = 2):
        super().__init__()
        self.q_in = nn.Linear(d_q, d)
        self.rounds = rounds
        self.attn_q = nn.ModuleList([nn.Linear(d, d, bias=False)
                                     for _ in range(rounds)])
        self.attn_k = nn.ModuleList([nn.Linear(d, d, bias=False)
                                     for _ in range(rounds)])
        self.attn_v = nn.ModuleList([nn.Linear(d, d, bias=False)
                                     for _ in range(rounds)])
        self.mlps = nn.ModuleList([nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            for _ in range(rounds)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(),
                                  nn.Linear(d, 3))
        self.d_q, self.d = d_q, d

    def forward(self, slots, n: int):
        q = self.q_in(torch.randn(n, self.d_q))
        for r in range(self.rounds):
            a = torch.softmax(self.attn_q[r](q) @ self.attn_k[r](slots).T
                              * self.d ** -0.5, dim=1)
            q = q + a @ self.attn_v[r](slots)
            q = q + self.mlps[r](q)
        return self.head(q)                              # (n, 3) in S_POS


class SlotAutoencoder(nn.Module):
    def __init__(self, d_in: int, d: int = 64, k_slots: int = 8):
        super().__init__()
        self.enc = SlotEncoder(d_in, d, k_slots)
        self.dec = SlotDecoder(d)

    def forward(self, batch):
        slots = self.enc(batch["x"], batch["pos"], batch["edges"],
                         batch["etype"])
        rec = self.dec(slots, batch["n"])
        return slots, rec


def chamfer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = torch.cdist(a, b)
    return 0.5 * (d.min(dim=1).values.mean() + d.min(dim=0).values.mean())


# ----------------------------------------------------------------------------
# training demo + latent dump for the later physics probe
# ----------------------------------------------------------------------------

def train_demo(steps: int = 400, n_laminates: int = 6, seed: int = 0,
               n_lo: int = 24, n_hi: int = 192, accum: int = 4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = BankAdapter(LaminateBank(n_laminates=n_laminates,
                                    law_mode="fixed"))
    d_in = 3 + 3 + data.p_mu.shape[0]
    model = SlotAutoencoder(d_in)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params, "
          f"{d_in} input features, 8 slots x 64d")
    running = []
    for step in range(1, steps + 1):
        n = int(np.exp(rng.uniform(np.log(n_lo), np.log(n_hi))))
        batch = data.sample(n, rng)
        _, rec = model(batch)
        loss = chamfer(rec, batch["pos"])
        (loss / accum).backward()
        if step % accum == 0:
            opt.step()
            opt.zero_grad()
        running.append(loss.item() * S_POS)
        if step % 50 == 0:
            print(f"  step {step:>4}: chamfer = "
                  f"{np.mean(running[-50:]):.2f} Mpc")
    torch.save(model.state_dict(), "slot_ae.pt")
    print("saved slot_ae.pt")
    return model, data


def encode_bank(n_laminates: int = 6, n_views: int = 8, n: int = 256,
                seed: int = 1):
    """Dump slot latents + coupling tables: the dataset for the later
    'predict the dark-energy function from the latents' probe."""
    rng = np.random.default_rng(seed)
    data = BankAdapter(LaminateBank(n_laminates=n_laminates,
                                    law_mode="fixed"))
    d_in = 3 + 3 + data.p_mu.shape[0]
    model = SlotAutoencoder(d_in)
    model.load_state_dict(torch.load("slot_ae.pt", weights_only=True))
    model.eval()
    Z, Gs, lam = [], [], []
    with torch.no_grad():
        for li in range(n_laminates):
            for _ in range(n_views):
                b = data.sample(n, rng, laminate=li)
                slots = model.enc(b["x"], b["pos"], b["edges"], b["etype"])
                Z.append(slots.flatten().numpy())
                Gs.append(b["G"].numpy())
                lam.append(li)
    np.savez_compressed("data_latents.npz", z=np.stack(Z),
                        G=np.stack(Gs), laminate=np.array(lam))
    print(f"data_latents.npz: {len(Z)} views x latent dim {Z[0].size}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--laminates", type=int, default=6)
    ap.add_argument("--encode-bank", type=int, default=0)
    args = ap.parse_args()
    if args.encode_bank:
        encode_bank(n_laminates=args.encode_bank)
    else:
        train_demo(steps=args.steps, n_laminates=args.laminates)
