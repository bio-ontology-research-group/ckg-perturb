"""Gate 1 Round 3 (dev/train ONLY, allow_test=False): Testing two clean mathematical refinements
motivated directly by Round 2 diagnostics:
  1. Per-gene cosine normalization of the typed multi-block kernel:
       K_cos(i, j) = K_comb(i, j) / sqrt(K_comb(i, i) * K_comb(j, j))
     Fixes the 8x kernel-mass starvation of non-Complex-Portal genes (74% of K562_gwps!),
     automatically falling back to GO-Plus definitions at full unit norm when a gene has no
     Complex Portal entry while remaining strictly PSD!
  2. Proper scoring rule (-MSE) for selecting both MKL block weights and KRR alpha on inner CV,
     eliminating scale-invariant alpha over-shrinkage (a=10..30) that hurt r_delta/L2/centroid_acc
     in Round 2.
  3. Separate unsigned regulatory/GO-Plus blocks (no hard-coded -1 flip in 7-day steady-state
     screens, matching Round 2 empirical evidence).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears, load_nadig_dev_fold, load_replogle_gwps
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    idf_cosine_kernel,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
)
from scripts.gate1_round2_goplus import extract_round2_blocks

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GAF = ROOT / "implementation/go_perturb/data/goa_human.gaf.gz"
CPX = ROOT / "data/complexes/complexportal_9606.tsv"
OMNI = ROOT / "data/omnipath_20261027/omnipath_interactions.tsv"
GO_PLUS_2025 = ROOT / "data/go/go-plus-2025-10-10-elk.json"
GO_PLUS_2023 = ROOT / "data/go/go-plus-2023-11-15-elk.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"


def combine_kernels(Ks: Dict[str, np.ndarray], weights: Dict[str, float], cos_norm: bool) -> np.ndarray:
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
    cos_norm: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """fk[b] = (K_tr, K_va, diag_tr, diag_va)."""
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


def optimize_mkl_mse(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_order: List[str],
    cos_norm: bool,
) -> Tuple[Dict[str, float], float]:
    """Select MKL block weights and alpha by minimizing exact inner-CV MSE (via SVD-64 during
    search, exact full-1000-gene MSE for final alpha). Note: in orthonormal SVD basis, MSE in
    top-64 PCs equals exact MSE up to a constant orthogonal residual!
    """
    mu_y = Y_train.mean(axis=0, keepdims=True)
    Yc = Y_train - mu_y
    _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    k = min(64, len(S))
    Z_train = Yc @ Vt[:k].T
    alphas_search = (0.3, 1.0, 3.0, 10.0)
    alphas_full = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0)

    def eval_w_mse(wdict: Dict[str, float]) -> Tuple[float, float]:
        if sum(v for v in wdict.values() if v > 0) <= 0:
            return -1e9, 1.0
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
    grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    for _pass in range(2):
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

    # Final exact alpha selection on FULL 1000-gene MSE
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


def run_ds(tag: str, fold, ckg: OntologyCKG, inner_cv_mode: bool) -> List[Dict]:
    t0 = time.time()
    if inner_cv_mode:
        all_genes = list(fold.train_genes)
        D_full_all = fold.D_train_full
        Y_all = fold.D_train_top
        rng = np.random.default_rng(20261208)
        perm = rng.permutation(len(all_genes))
        splits = [(np.concatenate([perm[j::5] for j in range(5) if j != f]), perm[f::5]) for f in range(5)]
    else:
        all_genes = list(fold.train_genes) + list(fold.eval_genes)
        n_tr = len(fold.train_genes)
        D_full_all = np.zeros((len(all_genes), fold.D_train_full.shape[1]), dtype=np.float64)
        D_full_all[:n_tr] = fold.D_train_full
        Y_all = np.vstack([fold.D_train_top, fold.D_eval_top])
        splits = [(np.arange(n_tr), np.arange(n_tr, len(all_genes)))]

    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]
    blks = extract_round2_blocks(ckg, all_genes)

    eval_indices_all = np.concatenate([va for _, va in splits])
    Y_eval_true = Y_all[eval_indices_all]
    train_mean_ref = np.zeros_like(Y_eval_true)
    no_cpx_mask = np.zeros(len(eval_indices_all), dtype=bool)
    pos = 0
    for tr_idx, va_idx in splits:
        mu = Y_all[tr_idx].mean(axis=0)
        train_mean_ref[pos : pos + len(va_idx)] = mu[None, :]
        tr_set = {all_genes[i] for i in tr_idx}
        for k_i, gi in enumerate(va_idx):
            g = all_genes[gi]
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_mask[pos + k_i] = not mates
        pos += len(va_idx)

    n_inner = 3
    outer_inner_splits = []
    for s_i, (tr_idx, _) in enumerate(splits):
        rng = np.random.default_rng(20261208 + s_i)
        perm = rng.permutation(len(tr_idx))
        outer_inner_splits.append([
            (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
            for f in range(n_inner)
        ])

    cache = {}
    def get_k(s_i: int, bname: str, use_vi: bool):
        key = (s_i, bname, use_vi)
        if key in cache:
            return cache[key]
        tr_idx, _ = splits[s_i]
        Xb, _ = build_feature_matrix(all_genes, blks[bname], tr_idx, min_train_df=2, max_train_df=250)
        if use_vi:
            _, w = version_invariant_kernel_loo(Xb[tr_idx], D_full_all[tr_idx], power=1.0, with_idf=True)
            K_full = apply_weighted_kernel(Xb, w)
        else:
            K_full = idf_cosine_kernel(Xb, tr_idx)
        X_tr = Xb[tr_idx]; D_tr = D_full_all[tr_idx]
        in_list = []
        for itr, iva in outer_inner_splits[s_i]:
            if use_vi:
                _, wi = version_invariant_kernel_loo(X_tr[itr], D_tr[itr], power=1.0, with_idf=True)
                Ki = apply_weighted_kernel(X_tr, wi)
            else:
                Ki = idf_cosine_kernel(X_tr, itr)
            dk = np.diag(Ki)
            in_list.append((Ki[np.ix_(itr, itr)], Ki[np.ix_(iva, itr)], dk[itr], dk[iva]))
        cache[key] = (K_full, in_list)
        return K_full, in_list

    def run_variant(vname: str, bnames: List[str], use_vi: bool = True, cos_norm: bool = True, self_do: bool = False):
        preds_all = np.zeros_like(Y_eval_true)
        w_first, a_first = {}, 1.0
        offset = 0
        for s_i, (tr_idx, va_idx) in enumerate(splits):
            Ks_full = {}
            fold_Ks = [{} for _ in range(n_inner)]
            for b in bnames:
                Kf, inl = get_k(s_i, b, use_vi)
                Ks_full[b] = Kf
                for f_i in range(n_inner):
                    fold_Ks[f_i][b] = inl[f_i]
            if len(bnames) == 1:
                w_sel = {bnames[0]: 1.0}
                alphas_full = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0)
                preds_f = {a: np.zeros_like(Y_all[tr_idx]) for a in alphas_full}
                for (itr, iva), fk in zip(outer_inner_splits[s_i], fold_Ks):
                    Ktr, Kva = combine_inner_fold(fk, w_sel, cos_norm)
                    Ktr_s = Ktr + 1e4; Kva_s = Kva + 1e4
                    diag = np.arange(len(itr))
                    for a in alphas_full:
                        Ka = Ktr_s.copy(); Ka[diag, diag] += a
                        c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                        preds_f[a][iva] = Kva_s @ cho_solve((c, low), Y_all[tr_idx][itr], check_finite=False)
                a_sel = float(min(alphas_full, key=lambda a: float(np.mean((preds_f[a] - Y_all[tr_idx]) ** 2))))
            else:
                w_sel, a_sel = optimize_mkl_mse(outer_inner_splits[s_i], fold_Ks, Y_all[tr_idx], bnames, cos_norm)
            if s_i == 0:
                w_first, a_first = w_sel, a_sel
            K_comb = combine_kernels(Ks_full, w_sel, cos_norm)
            pred_va = krr_fit_predict(K_comb[np.ix_(tr_idx, tr_idx)], K_comb[np.ix_(va_idx, tr_idx)], Y_all[tr_idx], a_sel)
            if self_do:
                pred_va = apply_self_knockdown_intervention(
                    pred_va, [all_genes[i] for i in va_idx], top_readouts, [all_genes[i] for i in tr_idx], Y_all[tr_idx]
                )
            preds_all[offset : offset + len(va_idx)] = pred_va
            offset += len(va_idx)

        m = evaluate_predictions(preds_all, Y_eval_true, train_mean_ref)
        a_s = summarize_metrics(m)
        nc_s = summarize_metrics(m, no_cpx_mask)
        print(
            f"  [{tag:15s}] {vname:30s} | r_d={a_s['r_delta']:.4f} r_sys={a_s['r_sys']:.4f} "
            f"r_s20={a_s['r_sys20']:.4f} cent={a_s['centroid_acc']:.4f} retr={a_s['retrieval']:.4f} "
            f"L2={a_s['l2']:.3f} | noCPX r_sys={nc_s['r_sys']:.4f} | a={a_first} w={w_first}",
            flush=True,
        )
        return {"dataset": tag, "variant": vname, "all": a_s, "no_cpx": nc_s, "alpha": a_first, "w": w_first}

    print(f"\n=== Round 3 (CosNorm + -MSE): {tag} ===", flush=True)
    rows = []
    # 1. Flat comparator with -MSE + VI
    rows.append(run_variant("R3_01_flat_goplus_VI_MSE", ["flat_all_goplus"], use_vi=True, cos_norm=False))
    # 2. go.obo ONLY MKL (without cos_norm vs WITH cos_norm!)
    obo_blks = ["complex", "direct_go", "part_of", "tax_go", "reg1_go_unsigned"]
    gp_blks = ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned", "goplus_ext"]
    rows.append(run_variant("R3_02_MKL_obo_noCosNorm", obo_blks, use_vi=True, cos_norm=False))
    rows.append(run_variant("R3_03_MKL_obo_CosNorm", obo_blks, use_vi=True, cos_norm=True))
    # 3. Full GO-Plus CKG MKL (without cos_norm vs WITH cos_norm vs no-VI IDF vs +selfDO!)
    rows.append(run_variant("R3_04_MKL_GP_noCosNorm", gp_blks, use_vi=True, cos_norm=False))
    rows.append(run_variant("R3_05_MKL_GP_CosNorm_VI", gp_blks, use_vi=True, cos_norm=True))
    rows.append(run_variant("R3_06_MKL_GP_CosNorm_noVI", gp_blks, use_vi=False, cos_norm=True))
    rows.append(run_variant("R3_07_MKL_GP_CosNorm_selfDO", gp_blks, use_vi=True, cos_norm=True, self_do=True))
    print(f"  Completed {tag} in {time.time() - t0:.1f}s", flush=True)
    return rows


def main():
    ckg_2025 = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    ckg_2023 = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")

    all_rows = []
    all_rows += run_ds("K562_ess_trCV", load_replogle_gears("replogle_k562_essential", 1, allow_test=False), ckg_2025, True)
    all_rows += run_ds("RPE1_ess_trCV", load_replogle_gears("replogle_rpe1_essential", 1, allow_test=False), ckg_2025, True)
    all_rows += run_ds("HepG2_valF1", load_nadig_dev_fold("hepg2", 0, allow_test=False), ckg_2023, False)
    all_rows += run_ds("Jurkat_valF1", load_nadig_dev_fold("jurkat", 0, allow_test=False), ckg_2023, False)
    all_rows += run_ds("K562_gwps_valF1", load_replogle_gwps(0, strong_only=True, allow_test=False), ckg_2025, False)

    (OUT_DIR / "gate1_round3_results.json").write_text(json.dumps(all_rows, indent=2))
    print(f"\nSaved Round 3 results to {OUT_DIR / 'gate1_round3_results.json'}")


if __name__ == "__main__":
    main()
