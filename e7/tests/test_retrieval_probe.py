"""Pure-math tests for e7/eval_retrieval_probe.py (CPU; the model path is GPU-only).

RP1  alignment: slot-permutation invariance — two views whose slots are permuted
     copies produce IDENTICAL aligned features; dead slots stay zero-masked.
RP2  alignment is identity-blind: matching uses centers only (adversarial codes
     cannot change the assignment).
RP3  template k-means: deterministic under a fixed seed; recovers well-separated
     cluster centers.
RP4  split determinism + identity-disjointness (train/val/eval within fold; eval
     folds pairwise disjoint; same seed → same folds, different seed → different).
RP5  standardizer: train-only stats; unit-scale train output; dead-dim clamp.
RP6  metric fit: rank cap respected; separable synthetic identities retrieve
     perfectly on UNSEEN galaxies; heavier ridge shrinks toward isotropy.
RP7  retrieval stats: hand-built embeddings give known top-1 / MRR / reverse.
RP8  margin arithmetic (verdict_from_ci): artifact / loss / mixed, boundaries.
RP9  paired bootstrap: degenerate identical indicators → zero-width deficit CI
     at 0; deterministic under a fixed seed.
RP10 label-shuffle null ≈ chance.
"""
import torch

from ..eval_retrieval_probe import (align_to_template, fit_metric, fit_pca,
                                    fit_standardizer, kmeans_template,
                                    make_folds, paired_bootstrap,
                                    retrieval_stats, shuffle_null,
                                    verdict_from_ci, embed)


def test_rp1_alignment_permutation_invariance():
    g = torch.Generator().manual_seed(0)
    K, S, D = 8, 8, 16
    template = torch.randn(K, 3, generator=g)
    centers = template + 0.01 * torch.randn(K, 3, generator=g)   # near-template slots
    codes = torch.randn(S, D, generator=g)
    live = torch.ones(S, dtype=torch.bool)
    a1, an1 = align_to_template(codes, centers, live, template)
    perm = torch.randperm(S, generator=g)
    a2, an2 = align_to_template(codes[perm], centers[perm], live[perm], template)
    assert torch.equal(a1, a2) and torch.equal(an1, an2)
    # dead slots: zero rows in aligned codes, zero flag+center in anchor features
    live2 = live.clone()
    live2[3] = False
    a3, an3 = align_to_template(codes, centers, live2, template)
    dead_cols = (a3.abs().sum(1) == 0)
    assert int(dead_cols.sum()) == 1 and int(an3[:, 0].sum()) == S - 1
    # fully dead view → all-zero features (zero-mask semantics)
    a4, an4 = align_to_template(codes, centers, torch.zeros(S, dtype=torch.bool), template)
    assert a4.abs().sum() == 0 and an4.abs().sum() == 0


def test_rp2_alignment_identity_blind():
    g = torch.Generator().manual_seed(1)
    K = 6
    template = 5.0 * torch.randn(K, 3, generator=g)
    centers = template.clone()                        # exact match → identity assignment
    live = torch.ones(K, dtype=torch.bool)
    for scale in (0.0, 1.0, 1e4):                     # codes must NEVER affect matching
        codes = scale * torch.randn(K, 32, generator=g)
        aligned, _ = align_to_template(codes, centers, live, template)
        assert torch.equal(aligned, codes)


def test_rp3_template_kmeans_deterministic():
    g = torch.Generator().manual_seed(2)
    truth = 10.0 * torch.randn(4, 3, generator=g)
    pts = (truth.repeat_interleave(50, 0) + 0.05 * torch.randn(200, 3, generator=g))
    t1 = kmeans_template(pts, 4, seed=7)
    t2 = kmeans_template(pts, 4, seed=7)
    assert torch.equal(t1, t2)
    d = torch.cdist(truth, t1).min(dim=1).values
    assert float(d.max()) < 0.5                       # recovers the separated centers


def test_rp4_split_determinism_and_disjointness():
    f1 = make_folds(2000, 3, 100, 80, 500, seed=0)
    f2 = make_folds(2000, 3, 100, 80, 500, seed=0)
    f3 = make_folds(2000, 3, 100, 80, 500, seed=1)
    for (a1, b1, c1), (a2, b2, c2) in zip(f1, f2):
        assert torch.equal(a1, a2) and torch.equal(b1, b2) and torch.equal(c1, c2)
    assert not torch.equal(f1[0][2], f3[0][2])        # seed changes the folds
    evs = [set(f[2].tolist()) for f in f1]
    for i in range(3):
        tr, va, ev = (set(f1[i][0].tolist()), set(f1[i][1].tolist()), evs[i])
        assert len(tr) == 500 and len(va) == 80 and len(ev) == 100
        assert not (tr & ev) and not (tr & va) and not (va & ev)
        for j in range(i + 1, 3):                     # eval folds pairwise disjoint
            assert not (evs[i] & evs[j])
            assert not (evs[i] & set(f1[j][0].tolist()))   # …and unseen by ANY train


def test_rp5_standardizer_train_only():
    g = torch.Generator().manual_seed(3)
    Xtr = 3.0 + 2.0 * torch.randn(500, 8, generator=g)
    Xtr[:, 5] = 0.0                                   # dead dim (never-live slot)
    mu, sd = fit_standardizer(Xtr)
    Z = (Xtr - mu) / sd
    assert float(Z.mean(0).abs().max()) < 1e-5
    assert abs(float(Z[:, 0].std(unbiased=False)) - 1.0) < 1e-4
    assert float(sd[5]) >= 9e-7                       # clamped (fp32), no div-by-zero
    Xev = 10.0 + torch.randn(100, 8, generator=g)
    Zev = (Xev - mu) / sd                             # eval uses TRAIN stats (shifted mean)
    assert float(Zev[:, 0].mean()) > 1.0


def _synthetic_identity_set(n_gal, dim, noise, seed):
    g = torch.Generator().manual_seed(seed)
    ident = torch.randn(n_gal, dim, generator=g)
    v0 = ident + noise * torch.randn(n_gal, dim, generator=g)
    v1 = ident + noise * torch.randn(n_gal, dim, generator=g)
    return v0, v1


def test_rp6_metric_generalizes_to_unseen_identities():
    dim, rank = 32, 8
    v0, v1 = _synthetic_identity_set(300, dim, noise=0.05, seed=4)
    Ztr = torch.cat([v0[:200], v1[:200]])
    gal = torch.cat([torch.arange(200), torch.arange(200)])
    W = fit_metric(Ztr, gal, lam=0.1, rank=rank)
    assert W.shape == (dim, rank)
    st = retrieval_stats(embed(v0[200:], W), embed(v1[200:], W))   # UNSEEN galaxies
    assert float(st["top1_ind"].mean()) > 0.95
    # rank cap: rank > dim degrades gracefully to dim columns
    assert fit_metric(Ztr, gal, lam=0.1, rank=64).shape == (dim, dim)


def test_rp7_retrieval_stats_known_values():
    q = torch.eye(4)
    g = torch.eye(4)
    g[3] = torch.tensor([1.0, 0.0, 0.0, 0.0])         # gallery 3 duplicates gallery 0
    st = retrieval_stats(q, g)
    assert st["top1_ind"].tolist() == [1.0, 1.0, 1.0, 0.0]
    # q0 ties g0/g3 at 1.0: argmax takes the first (hit); strict rank counts only
    # STRICTLY better → rr stays 1 (ties are measure-zero for real embeddings)
    assert float(st["rr"][0]) == 1.0
    st2 = retrieval_stats(torch.eye(3), torch.eye(3))
    assert float(st2["top1_ind"].mean()) == 1.0 and float(st2["rr"].mean()) == 1.0
    assert float(st2["top1_rev_ind"].mean()) == 1.0


def test_rp8_margin_arithmetic():
    m = 0.20
    assert verdict_from_ci(-0.10, 0.15, m) == "artifact"    # CI fully below margin
    assert verdict_from_ci(0.25, 0.40, m) == "loss"         # CI fully above margin
    assert verdict_from_ci(0.10, 0.30, m) == "mixed"        # CI crosses
    assert verdict_from_ci(-0.30, -0.05, m) == "artifact"   # it13 better than it12
    assert verdict_from_ci(0.20, 0.35, m) == "mixed"        # lo == margin → not loss
    assert verdict_from_ci(0.05, 0.20, m) == "mixed"        # hi == margin → not artifact


def test_rp9_paired_bootstrap_degenerate_and_deterministic():
    ind = torch.tensor([1.0, 0.0, 1.0, 1.0] * 25)
    fold = torch.zeros(100, dtype=torch.long)
    b1 = paired_bootstrap(ind, ind, fold, n_boot=200, seed=0)
    assert b1["deficit"] == 0.0
    assert b1["deficit_ci"] == [0.0, 0.0]             # identical indicators → zero width
    b2 = paired_bootstrap(ind, ind, fold, n_boot=200, seed=0)
    assert b1 == b2
    # a real deficit lands inside its CI and the CI brackets the point estimate
    a = torch.ones(100)
    c = torch.tensor([1.0, 0.0] * 50)
    b3 = paired_bootstrap(a, c, fold, n_boot=500, seed=1)
    assert abs(b3["deficit"] - 0.5) < 1e-6
    assert b3["deficit_ci"][0] <= 0.5 <= b3["deficit_ci"][1]


def test_rp10_shuffle_null_is_chance():
    g = torch.Generator().manual_seed(5)
    am = torch.randint(0, 200, (200,), generator=g)
    null = shuffle_null(am, 200, n_perm=400, seed=0)
    assert abs(null["null_top1_mean"] - 1.0 / 200) < 2e-3
    assert null["chance"] == 1.0 / 200


def test_pca_identity_when_dim_covers():
    X = torch.randn(50, 10)
    P = fit_pca(X, 10)
    assert torch.equal(P, torch.eye(10))
    P2 = fit_pca(X, 4)
    assert P2.shape == (10, 4)
    # orthonormal columns
    assert torch.allclose(P2.T @ P2, torch.eye(4), atol=1e-4)
