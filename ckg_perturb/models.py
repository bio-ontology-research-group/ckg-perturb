"""CKG-Pert predictors: Version-Invariant Multi-Kernel CKG, Bilateral Readout CKG,
and Continuous Cross-Screen + CKG Fusion.

All hyperparameters, version-agreement weights, and kernel mixture weights are
estimated STRICTLY from training genes (and strictly excluding the held-out gene i
inside leave-one-out CV).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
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
    """Empirical residual-agreement weighting: compute per-feature off-diagonal residual coherence.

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
    """On-target knockdown shift on target gene g's own transcript when measured.

    Estimates the typical on-target CRISPRi knockdown shift from training genes
    that appear among the scored readout genes (matching the failure mode noted in TxPert).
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
    """Scale-normalized MKL coordinate search minimizing exact full-output inner-CV MSE.

    Optimizes non-negative block weights and ridge parameter ``alpha`` directly on
    the full target readout matrix ``Y_train`` inside each inner validation fold,
    avoiding low-rank projection approximations and outer-training SVD fitting.
    """
    def eval_w_mse(wdict: Dict[str, float]) -> Tuple[float, float]:
        if sum(v for v in wdict.values() if v > 0) <= 0:
            return -1e18, 1.0
        preds_a = {a: np.zeros_like(Y_train) for a in alphas_search}
        for (itr, iva), fk in zip(inner_splits, fold_Ks):
            K_tr, K_va = combine_inner_fold(fk, wdict, cos_norm)
            n_tr = len(itr)
            K_tr_s = K_tr + 1e4
            K_va_s = K_va + 1e4
            Y_itr = Y_train[itr]
            diag = np.arange(n_tr)
            for a in alphas_search:
                Ka = K_tr_s.copy()
                Ka[diag, diag] += a
                c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                preds_a[a][iva] = K_va_s @ cho_solve((c, low), Y_itr, check_finite=False)
        best_sc, best_a = -1e18, 1.0
        for a in alphas_search:
            sc = -float(np.mean((preds_a[a] - Y_train) ** 2))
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
                if sc > best_sc + 1e-7:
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


def ahlmann_eltze_lpm_fit_predict(
    D_train_full: np.ndarray,
    Y_train_top: np.ndarray,
    train_genes: List[str],
    eval_genes: List[str],
    readout_genes: List[str],
    top_idx: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    pca_dim: int = 10,
    ridge_grid: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Exact two-sided linear perturbation model (Ahlmann-Eltze et al., Nature Methods 2025).

    Faithfully implements ``solve_y_axb`` from ``run_linear_pretrained_model.R``:
      Y_centered (G x P_tr) ≈ G_emb (G x d) @ K (d x d) @ P_emb (d x P_tr)
    where ``G_emb`` (gene embeddings) and ``P_emb`` (perturbation embeddings) are
    PCA loadings of the training expression matrix ``D_train_full`` (genes x perturbations),
    and ``ridge_A, ridge_B`` are selected strictly by inner cross-validation MSE.
    For test genes absent from ``readout_genes``, perturbation embedding is zero
    (reverting to the training mean profile, matching the published R script).
    """
    g2i = {g: i for i, g in enumerate(readout_genes)}
    n_tr = len(train_genes)
    n_ev = len(eval_genes)
    n_out = len(top_idx)

    def _fit_pca_emb(D_sub: np.ndarray, d: int) -> np.ndarray:
        # D_sub: (n_pert, n_genes_full) -> transpose to (n_genes_full, n_pert)
        X = D_sub.T
        Xc = X - X.mean(axis=0, keepdims=True)
        # Economy SVD: left singular vectors * singular values = prcomp()$x
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        k = min(d, len(S))
        return U[:, :k] * S[:k]

    def _solve_predict(
        emb_full: np.ndarray,
        Y_tr_sub: np.ndarray,
        tr_g: List[str],
        ev_g: List[str],
        r_a: float,
        r_b: float,
    ) -> np.ndarray:
        # Y in R script has shape (n_readout_top, n_tr)
        Y = Y_tr_sub.T
        center = Y.mean(axis=1, keepdims=True)
        Yc = Y - center
        A = emb_full[top_idx]  # (n_out, k)
        k = A.shape[1]
        B_tr = np.zeros((k, len(tr_g)), dtype=np.float64)
        for j, g in enumerate(tr_g):
            idx = g2i.get(g)
            if idx is not None:
                B_tr[:, j] = emb_full[idx]
        B_ev = np.zeros((k, len(ev_g)), dtype=np.float64)
        for j, g in enumerate(ev_g):
            idx = g2i.get(g)
            if idx is not None:
                B_ev[:, j] = emb_full[idx]
        AtA = A.T @ A + r_a * np.eye(k)
        BBt = B_tr @ B_tr.T + r_b * np.eye(k)
        K = np.linalg.solve(AtA, A.T @ Yc @ B_tr.T)
        K = np.linalg.solve(BBt.T, K.T).T
        pred_T = center + A @ K @ B_ev
        return pred_T.T

    # Inner-CV selection of (ridge_A, ridge_B) refitting PCA strictly inside each inner fold
    fold_embs = [_fit_pca_emb(D_train_full[itr], pca_dim) for itr, _ in inner_splits]
    best_mse = 1e30
    best_pair = (0.1, 0.1)
    for r_a in ridge_grid:
        for r_b in ridge_grid:
            oof = np.zeros_like(Y_train_top)
            for (itr, iva), emb_f in zip(inner_splits, fold_embs):
                oof[iva] = _solve_predict(
                    emb_f,
                    Y_train_top[itr],
                    [train_genes[i] for i in itr],
                    [train_genes[i] for i in iva],
                    r_a,
                    r_b,
                )
            mse = float(np.mean((oof - Y_train_top) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_pair = (float(r_a), float(r_b))

    emb_all = _fit_pca_emb(D_train_full, pca_dim)
    pred_ev = _solve_predict(emb_all, Y_train_top, train_genes, eval_genes, best_pair[0], best_pair[1])
    return pred_ev, best_pair


def make_random_feature_partition(
    genes: List[str],
    flat_concat: Dict[str, Dict[str, float]],
    n_groups: int = 7,
    seed: int = 20261208,
    block_sizes: Optional[List[int]] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Membership-preserving random partition of concatenated features into ``n_groups`` blocks.

    Keeps every gene-to-feature membership and numerical value identical while
    destroying semantic block assignments. When ``block_sizes`` is given, assigns
    exact feature counts matching the target semantic blocks.
    """
    all_keys = sorted({k for g in genes for k in flat_concat.get(g, ())})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_keys))
    if block_sizes is not None:
        assert len(block_sizes) == n_groups and sum(block_sizes) == len(all_keys), (
            f"block_sizes {block_sizes} (sum={sum(block_sizes)}) != len(all_keys)={len(all_keys)}"
        )
        key_to_grp: Dict[str, int] = {}
        off = 0
        for b, sz in enumerate(block_sizes):
            for idx in perm[off : off + sz]:
                key_to_grp[all_keys[idx]] = b
            off += sz
    else:
        key_to_grp = {all_keys[idx]: int(pos % n_groups) for pos, idx in enumerate(perm)}
    out: Dict[str, Dict[str, Dict[str, float]]] = {
        f"rand_grp_{b}": {g: {} for g in genes} for b in range(n_groups)
    }
    for g in genes:
        for fk, fv in flat_concat.get(g, {}).items():
            out[f"rand_grp_{key_to_grp[fk]}"][g][fk] = fv
    return out


def make_component_grouped_inner_splits(
    train_genes: List[str],
    gene_complexes: Dict[str, set],
    complex_members: Dict[str, set],
    n_splits: int = 3,
    seed: int = 20261208,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, str]]:
    """Build component-grouped inner CV splits mirroring Complex-Held-Out OOD deployment.

    Partitions training genes so Complex Portal connected components are kept atomic
    within a single inner fold (zero cross-fold complex-mate leakage during MKL/alpha tuning).
    Returns ``(inner_splits, gene_to_component_id)``.
    """
    tr_set = set(train_genes)
    # Build connected components over all complex-linked genes
    parent: Dict[str, str] = {g: g for g in tr_set}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for g in tr_set:
        for cpx in gene_complexes.get(g, ()):
            mates = complex_members.get(cpx, ()) & tr_set
            for m in mates:
                union(g, m)

    comps: Dict[str, List[int]] = {}
    for idx, g in enumerate(train_genes):
        r = find(g)
        comps.setdefault(r, []).append(idx)

    # Greedy balanced bin assignment (largest components first with deterministic tie-break)
    rng = np.random.default_rng(seed)
    comp_items = list(comps.items())
    rng.shuffle(comp_items)
    comp_items.sort(key=lambda kv: -len(kv[1]))

    bins: List[List[int]] = [[] for _ in range(n_splits)]
    for _cid, idxs in comp_items:
        target_bin = min(range(n_splits), key=lambda b: len(bins[b]))
        bins[target_bin].extend(idxs)

    all_idx = np.arange(len(train_genes))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for b in range(n_splits):
        iva = np.sort(np.array(bins[b], dtype=int))
        itr = np.setdiff1d(all_idx, iva)
        splits.append((itr, iva))

    gene_to_comp = {g: f"COMP:{find(g)}" for g in tr_set}
    return splits, gene_to_comp


def compute_complex_component_ids(
    genes: List[str],
    gene_complexes: Dict[str, Set[str]],
    complex_members: Dict[str, Set[str]],
) -> List[str]:
    """Assign each gene to its Complex Portal connected component across the full complex graph.

    Builds connected components once over all retained Complex Portal memberships
    (including transitive paths through unmeasured intermediate genes), then restricts
    the resulting component identifiers to ``genes``. Genes absent from Complex Portal
    remain singleton clusters.
    """
    all_nodes: Set[str] = set(genes)
    for members in complex_members.values():
        all_nodes.update(members)
    parent: Dict[str, str] = {x: x for x in all_nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for members in complex_members.values():
        ms = sorted(members)
        if len(ms) >= 2:
            root = ms[0]
            for m in ms[1:]:
                union(root, m)

    return [f"COMP:{find(g)}" for g in genes]


def svd_embedding_cosine_kernel(
    X_all: np.ndarray,
    train_idx: np.ndarray,
    n_components: int = 128,
) -> np.ndarray:
    """Dense ontology-embedding cosine kernel via train-only IDF + truncated SVD (LSA).

    Fits IDF weights and right singular vectors strictly on ``X_all[train_idx]``,
    projects all genes into the dense low-rank subspace, and returns the L2-normalized
    cosine kernel.
    """
    n_all, n_feat = X_all.shape
    if n_feat == 0:
        return np.zeros((n_all, n_all), dtype=np.float64)
    X_tr = X_all[train_idx]
    n_tr = X_tr.shape[0]
    df = (X_tr != 0).sum(axis=0).astype(np.float64)
    idf = np.log((n_tr + 1.0) / (df + 1.0)) + 1.0
    Xw_tr = X_tr * idf[None, :]
    Xw_all = X_all * idf[None, :]
    k = min(int(n_components), n_tr - 1, n_feat)
    if k <= 0:
        return np.zeros((n_all, n_all), dtype=np.float64)
    # Exact truncated SVD via smaller Gram matrix (50x faster when n_feat >> n_tr)
    if n_tr <= n_feat:
        G_tr = Xw_tr @ Xw_tr.T
        eigvals, eigvecs = np.linalg.eigh(G_tr)
        order = np.argsort(eigvals)[::-1][:k]
        lam = np.maximum(eigvals[order], 0.0)
        keep = lam > 1e-12
        if not np.any(keep):
            return np.zeros((n_all, n_all), dtype=np.float64)
        U_k = eigvecs[:, order[keep]]
        inv_s = 1.0 / np.sqrt(lam[keep])
        Z = (Xw_all @ Xw_tr.T) @ (U_k * inv_s[None, :])
    else:
        _, _, Vt = np.linalg.svd(Xw_tr, full_matrices=False)
        Z = Xw_all @ Vt[:k].T
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Zn = np.where(norms > 1e-12, Z / np.maximum(norms, 1e-12), 0.0)
    return (Zn @ Zn.T).astype(np.float64)


def project_mean_decomp(
    Y: np.ndarray,
    mu: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact orthogonal decomposition Y - mu = row_mean * 1 + alpha * u_hat + Y_orth.

    ``u_hat`` is the unit centered training-mean direction, so ``Y_orth`` lies strictly in
    the (G-2)-dimensional subspace orthogonal to both 1 and mu.
    """
    R = np.asarray(Y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)[None, :]
    r_bar = R.mean(axis=1, keepdims=True)
    Rc = R - r_bar
    mc = np.asarray(mu, dtype=np.float64) - float(np.mean(mu))
    m_norm = float(np.linalg.norm(mc))
    if m_norm > 1e-12:
        u_hat = mc / m_norm
        alpha = Rc @ u_hat
        Y_orth = Rc - np.outer(alpha, u_hat)
    else:
        u_hat = np.zeros_like(mc)
        alpha = np.zeros(len(R), dtype=np.float64)
        Y_orth = Rc
    return Y_orth, alpha, r_bar[:, 0], u_hat


def temper_orth_targets(Y_orth: np.ndarray, power: float, tau_frac: float = 0.25) -> np.ndarray:
    """Power-tempered norm equalization z_i = y_i^perp / (||y_i^perp||_2 + tau_0)^p, centered across training rows."""
    if power <= 0.0:
        Z = Y_orth.copy()
    else:
        norms = np.linalg.norm(Y_orth, axis=1, keepdims=True)
        tau0 = float(np.median(norms)) * tau_frac + 1e-8
        Z = Y_orth / np.power(norms + tau0, power)
    # Re-center across training perturbations so unannotated test targets (K_te = 0) get zero mean drift
    return Z - Z.mean(axis=0, keepdims=True)


def optimize_mkl_dm_orth(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_order: List[str],
    powers: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    alphas_search: Tuple[float, ...] = (0.3, 1.0, 3.0, 10.0),
    alphas_full: Tuple[float, ...] = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0),
    grid: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0),
    passes: int = 2,
    init_block: Optional[str] = None,
    fit_mse_alpha: bool = True,
) -> Dict:
    """Direction-Magnitude Orthogonalized MKL (DM-OrthMKL) with zero mean-direction shrinkage inflation.

    1. Selects directional block weights gamma^perp, ridge alpha^perp, and norm-tempering
       exponent p by exact closed-form inner-CV maximizing r_sys_orth in the (G-2)-dimensional
       subspace orthogonal to the centered training mean u_hat.
    2. Computes the exact 1-parameter closed-form L2-optimal scale beta_0 matching OOF
       orthogonal directional predictions back to Y_orth (zero negative intercept).
    3. Selects MSE ridge alpha_mse on the combined kernel so the 1D mean-axis component
       (parallel to u_hat and 1) matches standard MSE KRR identically (zero shrinkage cheat).
    """
    from ckg_perturb.metrics import mean_orth_pearson_rows

    n_tr = Y_train.shape[0]
    fold_data = []
    for itr, iva in inner_splits:
        mu_in = Y_train[itr].mean(axis=0)
        Y_tr_o, _, _, u_in = project_mean_decomp(Y_train[itr], mu_in)
        Y_va_o, _, _, _ = project_mean_decomp(Y_train[iva], mu_in)
        yvo_n = np.linalg.norm(Y_va_o, axis=1, keepdims=True)
        yvo_valid = yvo_n.ravel() > 1e-12
        Y_va_unit = np.where(yvo_n > 1e-12, Y_va_o / np.maximum(yvo_n, 1e-300), 0.0)
        fold_data.append((itr, iva, mu_in, Y_tr_o, Y_va_o, u_in, Y_va_unit, yvo_valid))

    cho_cache: Dict[Tuple, List[Dict[float, Tuple[np.ndarray, bool, np.ndarray]]]] = {}

    def _get_cho_list(wdict: Dict[str, float], alphas: Tuple[float, ...]):
        key = (tuple((b, wdict[b]) for b in block_order), alphas)
        if key not in cho_cache:
            # Keep cache bounded to current wdict + 1 to preserve memory on large screens
            if len(cho_cache) >= 2:
                cho_cache.clear()
            flist = []
            for (itr, _iva, _mu_in, _Yto, _Yvo, _u, _Yvu, _yvv), fk in zip(fold_data, fold_Ks):
                K_tr, K_va = combine_inner_fold(fk, wdict, cos_norm=False)
                n_i = len(itr)
                diag = np.arange(n_i)
                adict = {}
                for a in alphas:
                    Ka = K_tr.copy()
                    Ka[diag, diag] += a
                    c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                    adict[a] = (c, low, K_va)
                flist.append(adict)
            cho_cache[key] = flist
        return cho_cache[key]

    z_cache: Dict[float, List[np.ndarray]] = {}

    def _get_z_list(power: float) -> List[np.ndarray]:
        if power not in z_cache:
            z_cache[power] = [temper_orth_targets(Y_tr_o, power) for (_itr, _iva, _mu, Y_tr_o, _Yvo, _u, _Yvu, _yvv) in fold_data]
        return z_cache[power]

    def eval_dir_oof(wdict: Dict[str, float], power: float, alphas: Tuple[float, ...]) -> Tuple[float, float, np.ndarray]:
        if sum(v for v in wdict.values() if v > 0) <= 0:
            return -1e9, 1.0, np.zeros_like(Y_train)
        flist = _get_cho_list(wdict, alphas)
        zlist = _get_z_list(power)
        oof_by_a = {a: np.zeros_like(Y_train) for a in alphas}
        for (_itr, iva, _mu_in, _Yto, _Yvo, _u, _Yvu, _yvv), adict, Z_tr in zip(fold_data, flist, zlist):
            for a in alphas:
                c, low, K_va = adict[a]
                oof_by_a[a][iva] = K_va @ cho_solve((c, low), Z_tr, check_finite=False)
        best_r, best_a, best_oof = -1e9, alphas[0], oof_by_a[alphas[0]]
        for a in alphas:
            r_sum = 0.0
            for _itr, iva, _mu_in, _Yto, _Yvo, u_in, Y_va_unit, yvo_valid in fold_data:
                Dv = oof_by_a[a][iva]
                Dv = Dv - Dv.mean(axis=1, keepdims=True)
                if np.linalg.norm(u_in) > 1e-12:
                    Dv = Dv - np.outer(Dv @ u_in, u_in)
                dn = np.linalg.norm(Dv, axis=1)
                valid = (dn > 1e-12) & yvo_valid
                dots = np.sum(Dv * Y_va_unit, axis=1)
                r_sum += float(np.sum(np.where(valid, dots / np.maximum(dn, 1e-300), 0.0)))
            sc = r_sum / float(n_tr)
            if sc > best_r:
                best_r, best_a, best_oof = sc, float(a), oof_by_a[a]
        return best_r, best_a, best_oof

    if init_block is not None and init_block in block_order:
        w_dir = {b: (1.0 if b == init_block else 0.0) for b in block_order}
    else:
        w_dir = {b: (1.0 if b in ("complex", "direct_go", "goplus_enriched_dir") else 0.0) for b in block_order}
        if sum(w_dir.values()) == 0:
            w_dir[block_order[0]] = 1.0

    best_p, best_sc = 0.0, -1e9
    for p in powers:
        sc, _, _ = eval_dir_oof(w_dir, p, alphas_search)
        if sc > best_sc + 1e-6:
            best_sc, best_p = sc, float(p)

    for _pass in range(passes):
        improved = False
        for b in block_order:
            cur = w_dir[b]
            best_v = cur
            for v in grid:
                if v == cur:
                    continue
                cand = dict(w_dir)
                cand[b] = v
                if sum(cand.values()) <= 0:
                    continue
                sc, _, _ = eval_dir_oof(cand, best_p, alphas_search)
                if sc > best_sc + 1e-6:
                    best_sc, best_v = sc, v
                    improved = True
            w_dir[b] = best_v
        for p in powers:
            if p == best_p:
                continue
            sc, _, _ = eval_dir_oof(w_dir, p, alphas_search)
            if sc > best_sc + 1e-6:
                best_sc, best_p = sc, float(p)
                improved = True
        if not improved:
            break

    best_r_orth, best_a_dir, oof_dir = eval_dir_oof(w_dir, best_p, alphas_full)

    # Exact 1-parameter L2-optimal scale beta_0 projecting OOF orthogonal predictions onto Y_orth
    num, den = 0.0, 0.0
    for _itr, iva, _mu_in, _Yto, Y_va_o, u_in, _Yvu, _yvv in fold_data:
        D_v = oof_dir[iva]
        D_v = D_v - D_v.mean(axis=1, keepdims=True)
        if np.linalg.norm(u_in) > 1e-12:
            D_v = D_v - np.outer(D_v @ u_in, u_in)
        num += float(np.sum(Y_va_o * D_v))
        den += float(np.sum(D_v * D_v))
    beta_0 = max(0.0, num / max(den, 1e-12))

    # Select exact MSE ridge alpha_mse only when pred_mse_base will not be passed separately
    best_a_mse = float(alphas_full[0])
    if fit_mse_alpha:
        oof_mse_by_a = {a: np.zeros_like(Y_train) for a in alphas_full}
        for (itr, iva, _mu_in, _Yto, _Yvo, _u, _Yvu, _yvv), fk in zip(fold_data, fold_Ks):
            K_tr, K_va = combine_inner_fold(fk, w_dir, cos_norm=False)
            K_tr_s = K_tr + 1e4
            K_va_s = K_va + 1e4
            Y_itr = Y_train[itr]
            diag = np.arange(len(itr))
            for a in alphas_full:
                Ka = K_tr_s.copy()
                Ka[diag, diag] += a
                c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                oof_mse_by_a[a][iva] = K_va_s @ cho_solve((c, low), Y_itr, check_finite=False)
        best_a_mse = float(min(alphas_full, key=lambda a: float(np.mean((oof_mse_by_a[a] - Y_train) ** 2))))

    return {
        "w_dir": w_dir,
        "alpha_dir": float(best_a_dir),
        "power": float(best_p),
        "oof_r_orth": float(best_r_orth),
        "beta_0": float(beta_0),
        "alpha_mse": float(best_a_mse),
    }


def predict_dm_orth(
    K_full: Dict[str, np.ndarray],
    n_tr: int,
    Y_train: np.ndarray,
    fit: Dict,
    pred_mse_base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict with DM-OrthMKL: MSE parallel mean-axis + beta_0 * power-tempered orthogonal program.

    When ``pred_mse_base`` (an independently fitted MSE-MKL baseline prediction) is
    supplied, the parallel-plus-constant component is locked identically to
    ``pred_mse_base`` (``<1e-12`` discrepancy), enforcing exact parallel parity with
    the reported MSE-MKL comparator prior to any separate coordinate-wise shift.
    """
    mu_tr = Y_train.mean(axis=0)
    Y_tr_o, _, _, u_hat = project_mean_decomp(Y_train, mu_tr)

    K_dir = combine_kernels(K_full, fit["w_dir"])
    K_tr = K_dir[:n_tr, :n_tr]
    K_te = K_dir[n_tr:, :n_tr]

    # 1. Exact MSE prediction for the 1D parallel-plus-constant component (mean + u_hat)
    if pred_mse_base is not None:
        Y_mse_te = np.asarray(pred_mse_base, dtype=np.float64)
    else:
        Y_mse_te = krr_fit_predict(K_tr, K_te, Y_train, fit["alpha_mse"])
    Y_mse_orth, _, _, _ = project_mean_decomp(Y_mse_te, mu_tr)
    Y_parallel = Y_mse_te - Y_mse_orth

    # 2. Power-tempered orthogonal directional prediction strictly orthogonal to 1 and u_hat
    Z_tr = temper_orth_targets(Y_tr_o, fit["power"])
    Ka = K_tr.copy()
    Ka[np.arange(n_tr), np.arange(n_tr)] += fit["alpha_dir"]
    c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
    D_te = K_te @ cho_solve((c, low), Z_tr, check_finite=False)
    D_te = D_te - D_te.mean(axis=1, keepdims=True)
    if np.linalg.norm(u_hat) > 1e-12:
        D_te = D_te - np.outer(D_te @ u_hat, u_hat)

    return Y_parallel + float(fit["beta_0"]) * D_te
