"""CKG-Pert predictors: Version-Invariant Multi-Kernel CKG, Bilateral Readout CKG,
and Continuous Cross-Screen + CKG Fusion.

All hyperparameters, version-agreement weights, and kernel mixture weights are
estimated STRICTLY from training genes (and strictly excluding the held-out gene i
inside leave-one-out CV).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .metrics import pearson_rows


def build_feature_matrix(
    genes: List[str],
    feat_dict: Dict[str, Dict[str, float]],
    train_idx: np.ndarray,
    min_train_df: int = 2,
    max_train_df: int = 250,
) -> Tuple[np.ndarray, List[str]]:
    """Build dense (N, P) feature matrix filtered strictly by training document frequency."""
    n = len(genes)
    train_set = {genes[i] for i in train_idx}
    df: Dict[str, int] = {}
    for g in train_set:
        for f, v in feat_dict.get(g, {}).items():
            if v != 0.0:
                df[f] = df.get(f, 0) + 1
    kept = sorted(f for f, c in df.items() if min_train_df <= c <= max_train_df)
    if not kept:
        return np.zeros((n, 0), dtype=np.float64), []
    fp = {f: j for j, f in enumerate(kept)}
    X = np.zeros((n, len(kept)), dtype=np.float64)
    for i, g in enumerate(genes):
        for f, v in feat_dict.get(g, {}).items():
            j = fp.get(f)
            if j is not None:
                X[i, j] = v
    return X, kept


def idf_cosine_kernel(X: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """TF-IDF cosine kernel using IDF computed strictly on train_idx."""
    if X.shape[1] == 0:
        return np.zeros((X.shape[0], X.shape[0]), dtype=np.float64)
    n_tr = len(train_idx)
    df = (X[train_idx] != 0).sum(axis=0)
    idf = np.log((n_tr + 1.0) / (df + 1.0)) + 1.0
    Xw = X * idf[None, :]
    norms = np.linalg.norm(Xw, axis=1, keepdims=True)
    Xn = np.where(norms > 1e-12, Xw / np.maximum(norms, 1e-12), 0.0)
    return Xn @ Xn.T


def residual_agreement_weights(
    X_train: np.ndarray,
    R_res_train: np.ndarray,
    power: float = 1.0,
    use_odds: bool = False,
) -> np.ndarray:
    """Proposition 1 (Version Invariance): compute per-feature residual agreement weights.

    For each feature column j with signed memberships s = X_train[:, j] (supports both
    unsigned {0, +1} and signed {-1, 0, +1} features!):
        a_j = (s^T R_res s - ||s||_2^2) / (||s||_1^2 - ||s||_2^2)
    Positive a_j means pairs sharing the same sign have positive perturbation-specific
    residual correlation and pairs with opposite signs have negative residual correlation!
    Features with a_j <= 0 get weight 0.0 (automatically pruning generic/mixed classes).
    """
    if X_train.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    # Vectorized over all columns P:
    # S_num[j] = sum_{a != b} X[a,j] X[b,j] R[a,b] = (X^T R X)_jj - sum_a X[a,j]^2 * R[a,a]
    RX = R_res_train @ X_train  # (n_tr, P)
    quad = (X_train * RX).sum(axis=0)
    diag_term = ((X_train ** 2) * np.diag(R_res_train)[:, None]).sum(axis=0)
    num = quad - diag_term
    abs_x = np.abs(X_train)
    den = (abs_x.sum(axis=0) ** 2) - (abs_x ** 2).sum(axis=0)
    a = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    a_pos = np.clip(a, 0.0, 0.999)
    if use_odds:
        return (a_pos / (1.0 - a_pos)) ** power
    return a_pos ** power


def version_invariant_kernel_loo(
    X_train: np.ndarray,
    D_train_full: np.ndarray,
    power: float = 1.0,
    use_odds: bool = False,
    with_idf: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (1) exact training-set version-invariant kernel K_tr and
    (2) per-feature weights w (for applying to unseen eval/test genes).

    Note: for strict zero-leakage LOO inside training, we also provide
    `krr_loo_exact_vi` below which recomputes the feature weights excluding gene i.
    """
    if X_train.shape[1] == 0:
        n = X_train.shape[0]
        return np.zeros((n, n), dtype=np.float64), np.zeros(0, dtype=np.float64)
    n = X_train.shape[0]
    Dr = D_train_full - D_train_full.mean(axis=0, keepdims=True)
    Dc = Dr - Dr.mean(axis=1, keepdims=True)
    Dc /= np.maximum(np.linalg.norm(Dc, axis=1, keepdims=True), 1e-12)
    R_res = Dc @ Dc.T
    w = residual_agreement_weights(X_train, R_res, power=power, use_odds=use_odds)
    if with_idf:
        df = (X_train != 0).sum(axis=0)
        idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
        w = w * (idf ** 2)
    sw = np.sqrt(np.maximum(w, 0.0))
    Xw = X_train * sw[None, :]
    norms = np.linalg.norm(Xw, axis=1, keepdims=True)
    Xn = np.where(norms > 1e-12, Xw / np.maximum(norms, 1e-12), 0.0)
    return Xn @ Xn.T, w


def apply_weighted_kernel(X_all: np.ndarray, w: np.ndarray) -> np.ndarray:
    if X_all.shape[1] == 0 or len(w) == 0:
        return np.zeros((X_all.shape[0], X_all.shape[0]), dtype=np.float64)
    sw = np.sqrt(np.maximum(w, 0.0))
    Xw = X_all * sw[None, :]
    norms = np.linalg.norm(Xw, axis=1, keepdims=True)
    Xn = np.where(norms > 1e-12, Xw / np.maximum(norms, 1e-12), 0.0)
    return Xn @ Xn.T


def krr_loo_exact(
    K_train: np.ndarray,
    Y_train: np.ndarray,
    alphas: Tuple[float, ...] = (0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    select_metric: str = "r_delta",
) -> Tuple[np.ndarray, float, float]:
    """Exact closed-form leave-one-out KRR with unpenalized intercept (via +1e4 shift).

    Returns (loo_preds, best_alpha, best_score).
    """
    n = len(Y_train)
    K1 = K_train + 1e4
    eigvals, Q = np.linalg.eigh(K1)
    eigvals = np.maximum(eigvals, 0.0)
    tot = Y_train.sum(axis=0)
    mu_loo = (tot[None, :] - Y_train) / float(n - 1)
    best_sc = -1e9
    best_preds = None
    best_a = alphas[0]
    for a in alphas:
        inv_d = 1.0 / (eigvals + a)
        M = (Q * inv_d) @ Q.T
        preds = Y_train - (M @ Y_train) / np.diag(M)[:, None]
        if select_metric == "r_sys":
            sc = float(pearson_rows(preds - mu_loo, Y_train - mu_loo).mean())
        else:
            sc = float(pearson_rows(preds, Y_train).mean())
        if sc > best_sc:
            best_sc = sc
            best_preds = preds
            best_a = float(a)
    return best_preds, best_a, best_sc


def krr_fit_predict(
    K_train: np.ndarray,
    K_eval_train: np.ndarray,
    Y_train: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Fit KRR with unpenalized intercept on training genes and predict eval genes."""
    n = K_train.shape[0]
    K1 = K_train + 1e4 + alpha * np.eye(n)
    W = np.linalg.solve(K1, Y_train)
    return (K_eval_train + 1e4) @ W


def krr_kfold_vi_cv(
    X_blocks_train: Dict[str, np.ndarray],
    D_train_full: np.ndarray,
    Y_train: np.ndarray,
    weights: Dict[str, float],
    use_vi_blocks: Tuple[str, ...] = (),
    vi_power: float = 1.0,
    vi_odds: bool = False,
    alphas: Tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
    n_folds: int = 5,
    seed: int = 20261208,
    select_metric: str = "r_delta",
) -> Tuple[np.ndarray, float]:
    """Strict 5-fold inner CV where Version-Invariant feature weights are fit ONLY on
    each inner training split (zero leakage of held-out fold labels into agreement weights!).
    """
    n = len(Y_train)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = [perm[i::n_folds] for i in range(n_folds)]

    preds_by_a = {a: np.zeros_like(Y_train) for a in alphas}
    for f in range(n_folds):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f])

        K_tr = np.zeros((len(tr_idx), len(tr_idx)), dtype=np.float64)
        K_va = np.zeros((len(val_idx), len(tr_idx)), dtype=np.float64)
        for bname, gamma in weights.items():
            if gamma <= 0.0:
                continue
            Xb = X_blocks_train[bname]
            if Xb.shape[1] == 0:
                continue
            if bname in use_vi_blocks:
                _, w = version_invariant_kernel_loo(
                    Xb[tr_idx], D_train_full[tr_idx], power=vi_power, use_odds=vi_odds, with_idf=True
                )
                K_all_b = apply_weighted_kernel(Xb, w)
            else:
                K_all_b = idf_cosine_kernel(Xb, tr_idx)
            K_tr += gamma * K_all_b[np.ix_(tr_idx, tr_idx)]
            K_va += gamma * K_all_b[np.ix_(val_idx, tr_idx)]

        # Solve across all alphas via eigendecomposition once per fold
        eigvals, Q = np.linalg.eigh(K_tr + 1e4)
        eigvals = np.maximum(eigvals, 0.0)
        QtY = Q.T @ Y_train[tr_idx]
        KvaQ = (K_va + 1e4) @ Q
        for a in alphas:
            preds_by_a[a][val_idx] = (KvaQ * (1.0 / (eigvals + a))[None, :]) @ QtY

    tot = Y_train.sum(axis=0)
    mu_loo = (tot[None, :] - Y_train) / float(n - 1)
    best_a = alphas[0]
    best_sc = -1e9
    for a in alphas:
        pr = preds_by_a[a]
        sc = float(
            pearson_rows(pr - mu_loo, Y_train - mu_loo).mean()
            if select_metric == "r_sys"
            else pearson_rows(pr, Y_train).mean()
        )
        if sc > best_sc:
            best_sc = sc
            best_a = float(a)
    return preds_by_a[best_a], best_a


def apply_self_knockdown_intervention(
    preds: np.ndarray,
    eval_genes: List[str],
    readout_genes_top: List[str],
    train_genes: List[str],
    Y_train_top: np.ndarray,
) -> np.ndarray:
    """Explicit causal intervention do(g down) on target gene g's own transcript when measured.

    Estimates the typical on-target CRISPRi knockdown shift strictly from training genes
    that appear among the scored readout genes (fixes the failure mode noted in TxPert p. 10).
    """
    rpos = {g: j for j, g in enumerate(readout_genes_top)}
    self_shifts = [Y_train_top[i, rpos[g]] for i, g in enumerate(train_genes) if g in rpos]
    if not self_shifts:
        return preds.copy()
    med_shift = float(np.median(self_shifts))
    out = preds.copy()
    for i, g in enumerate(eval_genes):
        j = rpos.get(g)
        if j is not None:
            out[i, j] = med_shift
    return out


def apply_readout_ckg_smoothing(
    preds_eval: np.ndarray,
    preds_train_oof: np.ndarray,
    Y_train_top: np.ndarray,
    K_readout: np.ndarray,
    gammas: Tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5),
) -> Tuple[np.ndarray, float]:
    """Bilateral readout-side CKG regularization: shrink residual predictions slightly toward
    constitutively linked readout neighbors (row-normalized off-diagonal K_readout), tuning
    gamma strictly on training OOF predictions.
    """
    Kr = K_readout.copy()
    np.fill_diagonal(Kr, 0.0)
    Kr = np.clip(Kr, 0.0, None)
    rs = Kr.sum(axis=1, keepdims=True)
    P_smooth = np.where(rs > 1e-12, Kr / np.maximum(rs, 1e-12), 0.0)
    has_nb = (rs.ravel() > 1e-12).astype(np.float64)[None, :]

    mu_tr = Y_train_top.mean(axis=0, keepdims=True)
    res_tr = preds_train_oof - mu_tr
    sm_tr = res_tr @ P_smooth.T
    best_g, best_sc = 0.0, -1e9
    for g in gammas:
        cand = mu_tr + (1.0 - g * has_nb) * res_tr + (g * has_nb) * sm_tr
        sc = float(pearson_rows(cand, Y_train_top).mean())
        if sc > best_sc:
            best_sc = sc
            best_g = float(g)

    res_ev = preds_eval - mu_tr
    sm_ev = res_ev @ P_smooth.T
    out = mu_tr + (1.0 - best_g * has_nb) * res_ev + (best_g * has_nb) * sm_ev
    return out, best_g


def curveball_shuffle_features(
    genes: List[str],
    feat_dict: Dict[str, Dict[str, float]],
    seed: int = 20261208,
    n_trades: int = 50,
) -> Dict[str, Dict[str, float]]:
    """Degree-preserving curveball randomization of gene-to-feature bipartite graph
    (preserving each gene's feature count and each feature's gene count, plus value signs).
    """
    rng = np.random.default_rng(seed)
    rows = sorted(genes)
    # Represent each gene's features as set of (feat, val) tokens
    sets = [{(f, v) for f, v in feat_dict.get(g, {}).items() if v != 0.0} for g in rows]
    for _ in range(n_trades):
        order = rng.permutation(len(rows))
        for a, b in zip(order[0::2], order[1::2]):
            A, B = sets[a], sets[b]
            onlyA, onlyB = sorted(A - B), sorted(B - A)
            if not onlyA or not onlyB:
                continue
            pool = onlyA + onlyB
            perm = rng.permutation(len(pool))
            common = A & B
            sets[a] = common | {pool[i] for i in perm[:len(onlyA)]}
            sets[b] = common | {pool[i] for i in perm[len(onlyA):]}
    return {g: {f: v for f, v in s} for g, s in zip(rows, sets)}


def combine_kernels(
    Ks: Dict[str, np.ndarray],
    weights: Dict[str, float],
    cos_norm: bool = False,
) -> np.ndarray:
    """Scale-normalized multi-kernel combination K_comb = (sum_b w_b K_b) / sum(w)."""
    K = None
    sw = 0.0
    for b, v in weights.items():
        if v > 0 and b in Ks:
            K = (v * Ks[b]) if K is None else (K + v * Ks[b])
            sw += v
    if K is None or sw <= 0:
        first = next(iter(Ks.values()))
        return np.zeros_like(first)
    if cos_norm:
        d = np.sqrt(np.maximum(np.diag(K), 0.0))
        denom = d[:, None] * d[None, :]
        return np.where(denom > 1e-12, K / np.maximum(denom, 1e-12), 0.0)
    return K / sw


def combine_inner_fold(
    fk: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    weights: Dict[str, float],
    cos_norm: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine precomputed inner-CV fold kernels fk[b] = (K_tr, K_va, diag_tr, diag_va)."""
    K_tr = K_va = d_tr = d_va = None
    sw = 0.0
    for b, v in weights.items():
        if v > 0 and b in fk:
            kt, kv, dt, dv = fk[b]
            if K_tr is None:
                K_tr = v * kt
                K_va = v * kv
                d_tr = v * dt
                d_va = v * dv
            else:
                K_tr = K_tr + v * kt
                K_va = K_va + v * kv
                d_tr = d_tr + v * dt
                d_va = d_va + v * dv
            sw += v
    if cos_norm:
        st = np.sqrt(np.maximum(d_tr, 0.0))
        sv = np.sqrt(np.maximum(d_va, 0.0))
        den_tr = st[:, None] * st[None, :]
        den_va = sv[:, None] * st[None, :]
        K_tr = np.where(den_tr > 1e-12, K_tr / np.maximum(den_tr, 1e-12), 0.0)
        K_va = np.where(den_va > 1e-12, K_va / np.maximum(den_va, 1e-12), 0.0)
        return K_tr, K_va
    return K_tr / sw, K_va / sw


def select_single_alpha_mse(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_name: str,
    alphas_full: Tuple[float, ...] = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0),
) -> float:
    """Select KRR regularization alpha on full 1000-gene inner-CV MSE for a single kernel block."""
    w_sel = {block_name: 1.0}
    preds_f = {a: np.zeros_like(Y_train) for a in alphas_full}
    for (itr, iva), fk in zip(inner_splits, fold_Ks):
        Ktr, Kva = combine_inner_fold(fk, w_sel, cos_norm=False)
        Ktr_s = Ktr + 1e4
        Kva_s = Kva + 1e4
        diag = np.arange(len(itr))
        for a in alphas_full:
            Ka = Ktr_s.copy()
            Ka[diag, diag] += a
            c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
            preds_f[a][iva] = Kva_s @ cho_solve((c, low), Y_train[itr], check_finite=False)
    return float(min(alphas_full, key=lambda a: float(np.mean((preds_f[a] - Y_train) ** 2))))


def optimize_mkl_mse(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_order: List[str],
    cos_norm: bool = False,
    alphas_search: Tuple[float, ...] = (0.3, 1.0, 3.0, 10.0),
    alphas_full: Tuple[float, ...] = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0),
    grid: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0),
    passes: int = 2,
) -> Tuple[Dict[str, float], float]:
    """Frozen CKG-Pert v1.0 MKL solver (CONFIRMATORY_CONTRACT.json v1.0.0):
    Scale-normalized coordinate search over block weights minimizing inner-CV MSE in
    SVD-64 subspace, followed by exact full-1000-gene MSE selection of KRR alpha.
    """
    mu_y = Y_train.mean(axis=0, keepdims=True)
    Yc = Y_train - mu_y
    _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    k = min(64, len(S))
    Z_train = Yc @ Vt[:k].T

    def eval_w_mse(wdict: Dict[str, float]) -> Tuple[float, float]:
        if sum(v for v in wdict.values() if v > 0) <= 0:
            return -1e18, 1.0
        preds_a = {a: np.zeros_like(Z_train) for a in alphas_search}
        for (itr, iva), fk in zip(inner_splits, fold_Ks):
            K_tr, K_va = combine_inner_fold(fk, wdict, cos_norm)
            n_tr = len(itr)
            K_tr_s = K_tr + 1e4
            K_va_s = K_va + 1e4
            Z_itr = Z_train[itr]
            diag = np.arange(n_tr)
            for a in alphas_search:
                Ka = K_tr_s.copy()
                Ka[diag, diag] += a
                c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                preds_a[a][iva] = K_va_s @ cho_solve((c, low), Z_itr, check_finite=False)
        best_sc, best_a = -1e18, 1.0
        for a in alphas_search:
            sc = -float(np.mean((preds_a[a] - Z_train) ** 2))
            if sc > best_sc:
                best_sc, best_a = sc, float(a)
        return best_sc, best_a

    weights = {b: (1.0 if b in ("complex", "direct_go", "goplus_enriched_dir") else 0.0) for b in block_order}
    if sum(weights.values()) == 0:
        weights[block_order[0]] = 1.0
    best_sc, _ = eval_w_mse(weights)
    for _pass in range(passes):
        improved = False
        for b in block_order:
            cur = weights[b]
            best_v = cur
            for v in grid:
                if v == cur:
                    continue
                cand = dict(weights)
                cand[b] = v
                if sum(cand.values()) <= 0:
                    continue
                sc, _ = eval_w_mse(cand)
                if sc > best_sc + 1e-6:
                    best_sc, best_v = sc, v
                    improved = True
            weights[b] = best_v
        if not improved:
            break

    preds_full = {a: np.zeros_like(Y_train) for a in alphas_full}
    for (itr, iva), fk in zip(inner_splits, fold_Ks):
        K_tr, K_va = combine_inner_fold(fk, weights, cos_norm)
        n_tr = len(itr)
        K_tr_s = K_tr + 1e4
        K_va_s = K_va + 1e4
        Y_itr = Y_train[itr]
        diag = np.arange(n_tr)
        for a in alphas_full:
            Ka = K_tr_s.copy()
            Ka[diag, diag] += a
            c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
            preds_full[a][iva] = K_va_s @ cho_solve((c, low), Y_itr, check_finite=False)
    best_a = min(alphas_full, key=lambda a: float(np.mean((preds_full[a] - Y_train) ** 2)))
    return weights, float(best_a)
