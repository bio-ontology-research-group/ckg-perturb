"""Standardized Perturb-seq evaluation metrics matching Ahlmann-Eltze (2025),
Systema (Viñas Torné et al. 2025/2026), and TxPert (Wenkel et al. 2025).

All inputs are delta profiles relative to control: D_obs = Y_obs - ctrl,
D_pred = Y_pred - ctrl, and train_mean = mean(D_train) on the scored gene set.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def pearson_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation; constant predictions score 0.0 (never dropped)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    nx = np.linalg.norm(xc, axis=-1)
    ny = np.linalg.norm(yc, axis=-1)
    return np.where((nx > 1e-12) & (ny > 1e-12), (xc * yc).sum(axis=-1) / np.maximum(nx * ny, 1e-300), 0.0)


def mean_orth_pearson_rows(
    pred_delta: np.ndarray,
    obs_delta: np.ndarray,
    train_mean_delta: np.ndarray,
) -> np.ndarray:
    """Row-wise Pearson correlation after projecting out the centered training-mean direction.

    Removes the component of both (pred - train_mean) and (obs - train_mean) along the
    centered training-mean vector mu_c. Any prediction of the form a * train_mean + b * 1
    (including train_mean a=1, no-change a=0, and global shrinkage toward zero) has
    identically zero projected residual and scores exactly 0.0.
    """
    p = np.asarray(pred_delta, dtype=np.float64)
    y = np.asarray(obs_delta, dtype=np.float64)
    m = np.asarray(train_mean_delta, dtype=np.float64)
    if m.ndim == 1:
        m = np.broadcast_to(m[None, :], y.shape)
    pc = (p - m) - (p - m).mean(axis=-1, keepdims=True)
    yc = (y - m) - (y - m).mean(axis=-1, keepdims=True)
    mc = m - m.mean(axis=-1, keepdims=True)
    m_sq = (mc * mc).sum(axis=-1, keepdims=True)
    valid_m = m_sq > 1e-24
    proj_p = np.where(valid_m, ((pc * mc).sum(axis=-1, keepdims=True) / np.maximum(m_sq, 1e-300)) * mc, 0.0)
    proj_y = np.where(valid_m, ((yc * mc).sum(axis=-1, keepdims=True) / np.maximum(m_sq, 1e-300)) * mc, 0.0)
    p_orth = pc - proj_p
    y_orth = yc - proj_y
    pn = np.linalg.norm(p_orth, axis=-1)
    pc_n = np.linalg.norm(pc, axis=-1)
    yn = np.linalg.norm(y_orth, axis=-1)
    yc_n = np.linalg.norm(yc, axis=-1)
    ok = (pn > np.maximum(1e-12, 1e-12 * pc_n)) & (yn > np.maximum(1e-12, 1e-12 * yc_n))
    return np.where(ok, (p_orth * y_orth).sum(axis=-1) / np.maximum(pn * yn, 1e-300), 0.0)


def prediction_centered_pearson_rows(
    pred_delta: np.ndarray,
    obs_delta: np.ndarray,
    train_mean_delta: np.ndarray,
    fold_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Within-fold prediction-centered correlation corr(p_i - mean_j(p_j), y_i - mu_tr).

    Any target-independent constant predictor within each fold (including train_mean,
    no-change, or a non-member constant baseline) scores identically 0.0 without using
    test-set labels.
    """
    p = np.asarray(pred_delta, dtype=np.float64)
    y = np.asarray(obs_delta, dtype=np.float64)
    m = np.asarray(train_mean_delta, dtype=np.float64)
    if m.ndim == 1:
        m = np.broadcast_to(m[None, :], y.shape)
    p_adj = np.empty_like(p)
    if fold_ids is None:
        p_adj[:] = p - p.mean(axis=0, keepdims=True)
    else:
        f = np.asarray(fold_ids)
        for fid in np.unique(f):
            mask = f == fid
            p_adj[mask] = p[mask] - p[mask].mean(axis=0, keepdims=True)
    return pearson_rows(p_adj, y - m)


def l2_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64), axis=-1)


def top_k_de_pearson(pred_ref: np.ndarray, obs_ref: np.ndarray, k: int = 20) -> np.ndarray:
    """Per-perturbation Pearson correlation on each perturbation's top-k true |obs_ref| genes."""
    n = obs_ref.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        idx = np.argsort(-np.abs(obs_ref[i]))[:k]
        out[i] = float(pearson_rows(pred_ref[i, idx], obs_ref[i, idx]))
    return out


def top_k_de_mse(pred_delta: np.ndarray, obs_delta: np.ndarray, k: int = 20) -> np.ndarray:
    """Per-perturbation MSE on each perturbation's top-k true |obs_delta| DE genes (PertAdapt Table 2)."""
    n = obs_delta.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        idx = np.argsort(-np.abs(obs_delta[i]))[:k]
        diff = pred_delta[i, idx] - obs_delta[i, idx]
        out[i] = float(np.mean(diff * diff))
    return out


def centroid_accuracy(pred_delta: np.ndarray, obs_delta: np.ndarray) -> np.ndarray:
    """Exact Systema centroid accuracy (mlbio-epfl/systema/evaluation/centroid_accuracy.py).

    For each perturbation i, fraction of other ground-truth perturbations j != i whose
    Euclidean distance to pred_delta[i] is strictly greater than ||pred_delta[i] - obs_delta[i]||_2.
    Random/constant predictor scores ~0.5.
    """
    dists = cdist(pred_delta, obs_delta, metric="euclidean")  # (N, N)
    self_d = np.diag(dists)[:, None]
    n = dists.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    return (dists > self_d).sum(axis=1) / float(n - 1)


def retrieval_score(pred_delta: np.ndarray, obs_delta: np.ndarray) -> np.ndarray:
    """Fold-scoped Pearson-delta retrieval score with exact mid-rank tie credit.

    For each perturbation i, scores the fraction of other ground-truth perturbations
    j != i beaten by cor(pred_i, obs_i), giving 0.5 credit to exact ties. Any
    zero-variance prediction (including no-change pred = 0 or a constant vector)
    has undefined Pearson correlation and receives exact chance credit 0.5.
    """
    p = pred_delta - pred_delta.mean(axis=1, keepdims=True)
    o = obs_delta - obs_delta.mean(axis=1, keepdims=True)
    pn = np.linalg.norm(p, axis=1, keepdims=True)
    on = np.linalg.norm(o, axis=1, keepdims=True)
    p_valid = pn.ravel() > 1e-12
    o_valid = on.ravel() > 1e-12
    p_unit = np.where(pn > 1e-12, p / np.maximum(pn, 1e-300), 0.0)
    o_unit = np.where(on > 1e-12, o / np.maximum(on, 1e-300), 0.0)
    sim = p_unit @ o_unit.T  # (N, N): sim[i, j] = cor(pred_i, obs_j)
    self_s = np.diag(sim)[:, None]
    n = sim.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    # Fractional mid-rank tie policy: strict wins + 0.5 * ties (excluding self diagonal i == j)
    eps = 1e-12
    gt = (self_s > sim + eps).sum(axis=1)
    eq = (np.abs(self_s - sim) <= eps).sum(axis=1) - 1  # exclude i == i
    scores = (gt + 0.5 * eq) / float(n - 1)
    # Any degenerate zero-variance prediction or observation receives exact 0.5 chance score
    return np.where(p_valid & o_valid, scores, 0.5)


def evaluate_predictions(
    pred_delta: np.ndarray,
    obs_delta: np.ndarray,
    train_mean_delta: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-perturbation metric vectors.

    train_mean_delta can be shape (M,) for test evaluation or (N, M) for LOO evaluation.
    """
    ref = np.asarray(train_mean_delta, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[None, :]
    r_delta = pearson_rows(pred_delta, obs_delta)
    l2 = l2_rows(pred_delta, obs_delta)
    pred_sys = pred_delta - ref
    obs_sys = obs_delta - ref
    r_sys = pearson_rows(pred_sys, obs_sys)
    r_sys20 = top_k_de_pearson(pred_sys, obs_sys, k=20)
    top20_mse = top_k_de_mse(pred_delta, obs_delta, k=20)
    cent_acc = centroid_accuracy(pred_delta, obs_delta)
    retr = retrieval_score(pred_delta, obs_delta)
    return {
        "r_delta": r_delta,
        "r_sys": r_sys,
        "r_sys20": r_sys20,
        "l2": l2,
        "centroid_acc": cent_acc,
        "retrieval": retr,
        "top20_mse": top20_mse,
    }


def summarize_metrics(m: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    idx = slice(None) if mask is None else np.where(mask)[0]
    return {k: float(np.mean(v[idx])) for k, v in m.items()}


def paired_gene_bootstrap(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    genes: list[str],
    n_boot: int = 5000,
    seed: int = 20261208,
) -> dict[str, float]:
    """Paired percentile bootstrap resampling unique gene symbols (keeping repeated observations together)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    uniq = sorted(set(genes))
    g2idx: dict[str, list[int]] = {g: [] for g in uniq}
    for i, g in enumerate(genes):
        g2idx[g].append(i)
    # Sum and count per gene for O(G * n_boot) exact vectorized cluster bootstrap
    g_sum = np.array([diff[g2idx[g]].sum() for g in uniq], dtype=np.float64)
    g_cnt = np.array([len(g2idx[g]) for g in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = g_sum[draws].sum(axis=1) / g_cnt[draws].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "delta": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_obs": int(len(diff)),
        "n_genes": int(len(uniq)),
    }


def paired_gene_signflip_p(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    genes: list[str],
    n_perm: int = 10000,
    seed: int = 20261208,
) -> float:
    """Two-sided paired cluster sign-flip permutation p-value (flipping sign per unique gene)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    uniq = sorted(set(genes))
    g2idx: dict[str, list[int]] = {g: [] for g in uniq}
    for i, g in enumerate(genes):
        g2idx[g].append(i)
    g_sum = np.array([diff[g2idx[g]].sum() for g in uniq], dtype=np.float64)
    obs = abs(float(g_sum.sum()))
    rng = np.random.default_rng(seed)
    # Chunked to avoid excessive memory for large n_perm * G
    ge = 0
    chunk = 2000
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(m, len(uniq)))
        perm_stats = np.abs(signs @ g_sum)
        ge += int(np.sum(perm_stats >= obs - 1e-15))
    return float((ge + 1) / (n_perm + 1))


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]
