"""it6 P4 core: analytic σ-smoothing must be EXACT.

The identity that makes the multi-σ objective sound: a mixture with one tiny
kernel per GT galaxy, smoothed analytically by σ, must reproduce the KDE target
at σ (deltas ⊛ G_σ) up to the target's unit-mean normalization. If this holds,
"evaluation resolution" is a pure loss-side knob — fully decoupled from bands.
"""
import math
import torch

from ..types import GaussianMixture
from ..density_decoder import eval_density, eval_density_smoothed
from ..losses import smoothed_target_density


def _delta_mixture(pts: torch.Tensor, sigma0: float, aniso: bool) -> GaussianMixture:
    B, N, _ = pts.shape
    means = pts.reshape(B, N, 1, 3)
    w = torch.ones(B, N, 1)
    keep = torch.ones(B, N, dtype=torch.bool)
    if aniso:
        L = torch.zeros(B, N, 1, 3, 3)
        L[..., 0, 0] = L[..., 1, 1] = L[..., 2, 2] = 1.0 / sigma0
        return GaussianMixture(means=means, log_sigma=torch.zeros(B, N, 1),
                               weights=w, chi_gate=torch.zeros(B, N, 1, 3),
                               keep_mask=keep, prec_chol=L)
    return GaussianMixture(means=means,
                           log_sigma=torch.full((B, N, 1), math.log(sigma0)),
                           weights=w, chi_gate=torch.zeros(B, N, 1, 3),
                           keep_mask=keep, prec_chol=None)


def _unit_mean(x):
    return x / x.mean(dim=1, keepdim=True).clamp_min(1e-12)


def test_smoothing_matches_kde_target():
    torch.manual_seed(0)
    B, N, Q, SIG = 2, 24, 400, 0.25
    pts = torch.rand(B, N, 3) * 2.0 - 1.0
    nm = torch.ones(B, N, dtype=torch.bool)
    query = torch.rand(B, Q, 3) * 2.4 - 1.2
    tgt = _unit_mean(smoothed_target_density(pts, query, nm, SIG).target.float())
    for aniso in (True, False):
        mix = _delta_mixture(pts, sigma0=0.004, aniso=aniso)
        pred = _unit_mean(eval_density_smoothed(mix, query, SIG).float())
        err = float((pred - tgt).abs().max() / tgt.max())
        assert err < 0.02, f"analytic smoothing != KDE target (aniso={aniso}, err={err})"


def test_sigma_zero_is_identity():
    torch.manual_seed(1)
    pts = torch.rand(1, 8, 3)
    mix = _delta_mixture(pts, sigma0=0.1, aniso=True)
    q = torch.rand(1, 64, 3)
    assert torch.equal(eval_density_smoothed(mix, q, 0.0), eval_density(mix, q))


def test_smoothing_is_contraction():
    """Coarser σ ⇒ smoother field: variance of the rendered density must fall."""
    torch.manual_seed(2)
    pts = torch.rand(1, 16, 3) * 2.0
    mix = _delta_mixture(pts, sigma0=0.05, aniso=True)
    q = torch.rand(1, 512, 3) * 2.0
    v = [float(_unit_mean(eval_density_smoothed(mix, q, s)).var())
         for s in (0.05, 0.15, 0.4)]
    assert v[0] > v[1] > v[2]


def test_gradients_flow_through_smoothing():
    torch.manual_seed(3)
    pts = torch.rand(1, 6, 3)
    mix = _delta_mixture(pts, sigma0=0.05, aniso=True)
    mix = GaussianMixture(means=mix.means.clone().requires_grad_(True),
                          log_sigma=mix.log_sigma, weights=mix.weights,
                          chi_gate=mix.chi_gate, keep_mask=mix.keep_mask,
                          prec_chol=mix.prec_chol)
    d = eval_density_smoothed(mix, torch.rand(1, 32, 3), 0.3)
    d.sum().backward()
    assert mix.means.grad is not None and torch.isfinite(mix.means.grad).all()
    assert float(mix.means.grad.abs().sum()) > 0
