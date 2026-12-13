"""Prospective single-shot holdout evaluation on PIE X-Atlas/Orion HCT116.

Implements PROSPECTIVE_HCT116_CONTRACT.json strictly:
  - Screen: arcinstitute/PIE_x_atlas_orion preprocessed/ (HCT116, CVCL_0291, all 8,987 targets)
  - No further outcome filtering; top 1,000 control-expressed genes from ctrl_means[hct116]
  - Pre-2024 GO-Plus (2023-11-15) and GAF (<= 2023-12-31); pinned Complex Portal & PRESAGE cache
  - Deterministic 5-fold CV (seed=20261212) scored ONCE
  - Full-graph Complex Portal connected-component cluster inference loaded directly from
    PROSPECTIVE_HCT116_CONTRACT.json (8 primary contrasts H1-H8; 5 secondary contrasts S1-S5)
  - Supports --fold <0..4> for parallel per-fold execution on cluster CPU nodes followed by --merge,
    or full sequential execution when neither flag is given.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.metrics import (
    evaluate_predictions,
    holm_bonferroni,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    summarize_metrics,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    curveball_shuffle_features,
    idf_cosine_kernel,
    krr_fit_predict,
    make_random_feature_partition,
    optimize_mkl_mse,
    select_single_alpha_mse,
    svd_embedding_cosine_kernel,
    version_invariant_kernel_loo,
)
from ckg_perturb.ontology import CKG_V1_BLOCKS, GO_OBO_V1_BLOCKS, OntologyCKG
from scripts.run_fusion_controls import _eval_blended_krr, _load_presage_kernels
from scripts.run_orion_prospective import (
    CKG_PRESAGE_BLOCKS,
    CKG_PRESAGE_WEIGHTS,
    EXPERIMENTAL_5_FILES,
    fit_block_vi_fold,
    sha256_file,
)
from scripts.run_presage_reweight_controls import MSIGDB_GO_8, PRESAGE_TIERS, TIER_NAMES
from scripts.run_supplementary_controls import (
    KNOWLEDGE_35_FILES,
    cosine_kernel_dense,
    linear_ridge_kernel_dense,
    load_pickle_embedding,
)

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def load_hct116_contract() -> Dict:
    return json.loads((PKG_DIR / "PROSPECTIVE_HCT116_CONTRACT.json").read_text())


def load_orion_hct116(orion_dir: Path) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load and SHA256-verify X-Atlas/Orion HCT116 preprocessed arrays."""
    meta = json.loads((orion_dir / "meta.json").read_text())
    expected = meta.get("array_sha256", {})
    for fn in ("ctrl_means.npy", "ctx_ids.npy", "pert_ids.npy", "delta_p.npy"):
        fp = orion_dir / fn
        if not fp.exists():
            raise FileNotFoundError(f"Missing Orion file: {fp}")
        if fn in expected:
            got = sha256_file(fp)
            if got != expected[fn]:
                raise ValueError(f"SHA256 mismatch for {fn}: got {got}, expected {expected[fn]}")
            print(f"  [SHA256 OK] {fn}: {got[:16]}...", flush=True)

    ctx_id = int(meta["context_to_id"]["hct116"])
    genes = list(meta["genes"])
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}

    ctx_ids = np.load(orion_dir / "ctx_ids.npy")
    pert_ids = np.load(orion_dir / "pert_ids.npy")
    ctrl_means = np.load(orion_dir / "ctrl_means.npy")
    delta_p = np.load(orion_dir / "delta_p.npy", mmap_mode="r")

    row_idx = np.where(ctx_ids == ctx_id)[0]
    pert_genes = [id_to_pert[int(pert_ids[i])] for i in row_idx]
    ctrl_vec = np.asarray(ctrl_means[ctx_id], dtype=np.float32)
    top_idx = np.argsort(ctrl_vec)[::-1][:1000]
    readout_top = [genes[i] for i in top_idx]

    D_full = np.nan_to_num(np.asarray(delta_p[row_idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    D_top = D_full[:, top_idx].astype(np.float64)
    print(f"  Loaded Orion HCT116: n_perts={len(pert_genes)}, n_genes={D_full.shape[1]}, top_k={D_top.shape[1]}", flush=True)
    return pert_genes, readout_top, D_full, D_top, top_idx


def _fit_block_single(
    all_g: List[str],
    feat_dict: Dict[str, Dict[str, float]],
    fit_idx: np.ndarray,
    D_fit: np.ndarray,
    use_vi: bool = True,
) -> Tuple[np.ndarray, float]:
    X, _ = build_feature_matrix(all_g, feat_dict, fit_idx, min_train_df=2, max_train_df=250)
    if X.shape[1] == 0:
        return np.zeros((len(all_g), len(all_g)), dtype=np.float64), 0.0
    if use_vi:
        _, w = version_invariant_kernel_loo(X[fit_idx], D_fit, power=1.0, with_idf=True)
        pruned = float(np.mean(w <= 0.0))
        return apply_weighted_kernel(X, w), pruned
    return idf_cosine_kernel(X, fit_idx), 0.0


def run_single_fold(
    fi: int,
    fold_chunks: List[np.ndarray],
    pert_genes: List[str],
    readout_top: List[str],
    D_full: np.ndarray,
    D_top: np.ndarray,
    ckg_gp: OntologyCKG,
    ckg_edge: OntologyCKG,
    blks_gp_all: Dict,
    blks_edge_all: Dict,
    shuf_flat: Dict,
    rand7_all: Dict,
    M_genept: Optional[np.ndarray],
    K_k35_all: np.ndarray,
    K_f40_all: np.ndarray,
    K_msig8_all: np.ndarray,
    K_tiers_all: Dict[str, np.ndarray],
    fold_cache_dir: Path,
) -> Path:
    t_f = time.time()
    n_total = len(pert_genes)
    all_pos = np.arange(n_total)
    te_pos = fold_chunks[fi]
    tr_pos = np.setdiff1d(all_pos, te_pos)
    tr_genes = [pert_genes[i] for i in tr_pos]
    te_genes = [pert_genes[i] for i in te_pos]
    all_g = tr_genes + te_genes
    n_tr = len(tr_genes)
    tr_idx = np.arange(n_tr)
    va_idx = np.arange(n_tr, len(all_g))
    idx_order = np.concatenate([tr_pos, te_pos])

    D_tr_full = D_full[tr_pos]
    D_tr_top = D_top[tr_pos]
    D_te_top = D_top[te_pos]
    tr_mean = D_tr_top.mean(axis=0)

    tr_set = set(tr_genes)
    no_cpx_fold = np.array(
        [not any(len(ckg_gp.complex_members[c] & tr_set) >= 2 for c in ckg_gp.gene_complexes.get(g, ())) for g in te_genes],
        dtype=bool,
    )

    irng = np.random.default_rng(20261212 + fi)
    iperm = irng.permutation(n_tr)
    ichunks = np.array_split(iperm, 3)
    inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ichunks]

    def with_do(p: np.ndarray) -> np.ndarray:
        return apply_self_knockdown_intervention(p, te_genes, readout_top, tr_genes, D_tr_top)

    fold_metrics: Dict[str, Dict[str, np.ndarray]] = {}
    fold_preds: Dict[str, np.ndarray] = {}
    fold_meta: Dict[str, dict] = {}

    def add_v(name: str, pred: np.ndarray, meta: dict) -> None:
        m = evaluate_predictions(pred, D_te_top, tr_mean)
        fold_metrics[name] = {k: m[k] for k in METRIC_KEYS}
        fold_preds[name] = pred.astype(np.float16)
        fold_meta[name] = meta

    # 1. Constant train mean
    add_v("train_mean", np.tile(tr_mean, (len(te_genes), 1)), {"fold": fi})

    # 2. Curveball-shuffled CKG
    K_sh, _ = _fit_block_single(all_g, shuf_flat, tr_idx, D_tr_full, use_vi=True)
    p_sh = krr_fit_predict(K_sh[:n_tr, :n_tr], K_sh[n_tr:, :n_tr], D_tr_top, 3.0)
    add_v("shuffled_ckg", p_sh, {"fold": fi})

    # 3. Untyped GO KRR (IDF cosine)
    blks_g = {
        k: {g: blks_gp_all[k][g] for g in all_g}
        for k in list(CKG_V1_BLOCKS) + ["untyped_go", "direct_go", "flat_concat_goplus", "flat_non_cpx_goplus"]
    }
    K_ug, _ = _fit_block_single(all_g, blks_g["untyped_go"], tr_idx, D_tr_full, use_vi=False)
    ug_folds = []
    for itr, iva in inner_splits:
        Kin, _ = _fit_block_single(all_g[:n_tr], blks_g["untyped_go"], itr, D_tr_full[itr], use_vi=False)
        ug_folds.append({"u": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
    a_ug = select_single_alpha_mse(inner_splits, ug_folds, D_tr_top, "u")
    p_ug = krr_fit_predict(K_ug[:n_tr, :n_tr], K_ug[n_tr:, :n_tr], D_tr_top, a_ug)
    add_v("untyped_go_krr", p_ug, {"fold": fi, "alpha": a_ug})
    add_v("untyped_go_krr_selfDO", with_do(p_ug), {"fold": fi, "alpha": a_ug})
    del K_ug, ug_folds
    gc.collect()
    print(f"  [HCT116 f{fi}] step 3/10 (Untyped GO) done ({time.time() - t_f:.0f}s)", flush=True)

    # Measure residual-agreement feature pruning fraction across the 7 CKG blocks on HCT116
    pruned_num, pruned_den = 0, 0
    for b in CKG_V1_BLOCKS:
        Xb, _ = build_feature_matrix(all_g, blks_g[b], tr_idx, min_train_df=2, max_train_df=250)
        if Xb.shape[1] > 0:
            _, wb = version_invariant_kernel_loo(Xb[:n_tr], D_tr_full, power=1.0, with_idf=True)
            pruned_num += int(np.sum(wb <= 0.0))
            pruned_den += int(len(wb))
    pruning_frac = float(pruned_num / max(1, pruned_den))

    # 4. Residual-weighted blocks (7-block CKG, Complex-only, 2-block Complex | flat GO, Flat concat)
    needed_blocks = list(CKG_V1_BLOCKS) + ["flat_concat_goplus", "flat_non_cpx_goplus"]
    K_vi_full, K_vi_folds = fit_block_vi_fold(all_g, blks_g, needed_blocks, D_tr_full, inner_splits, use_vi=True)

    w7, a7 = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, list(CKG_V1_BLOCKS))
    K7 = combine_kernels(K_vi_full, w7)
    p7 = krr_fit_predict(K7[:n_tr, :n_tr], K7[n_tr:, :n_tr], D_tr_top, a7)
    add_v("ckg_pert_no_selfdo", p7, {"fold": fi, "w": w7, "alpha": a7, "pruning_frac": pruning_frac})
    add_v("ckg_pert", with_do(p7), {"fold": fi, "w": w7, "alpha": a7, "pruning_frac": pruning_frac})

    a_cpx = select_single_alpha_mse(inner_splits, K_vi_folds, D_tr_top, "complex")
    p_cpx = krr_fit_predict(K_vi_full["complex"][:n_tr, :n_tr], K_vi_full["complex"][n_tr:, :n_tr], D_tr_top, a_cpx)
    add_v("complex_only_vi", p_cpx, {"fold": fi, "alpha": a_cpx})
    add_v("complex_only_vi_selfDO", with_do(p_cpx), {"fold": fi, "alpha": a_cpx})

    w_2b, a_2b = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, ["complex", "flat_non_cpx_goplus"])
    K_2b = combine_kernels(K_vi_full, w_2b)
    p_2b = krr_fit_predict(K_2b[:n_tr, :n_tr], K_2b[n_tr:, :n_tr], D_tr_top, a_2b)
    add_v("cpx_vs_rest_2block_vi", p_2b, {"fold": fi, "w": w_2b, "alpha": a_2b})
    add_v("cpx_vs_rest_2block_vi_selfDO", with_do(p_2b), {"fold": fi, "w": w_2b, "alpha": a_2b})

    a_fl = select_single_alpha_mse(inner_splits, K_vi_folds, D_tr_top, "flat_concat_goplus")
    p_fl = krr_fit_predict(K_vi_full["flat_concat_goplus"][:n_tr, :n_tr], K_vi_full["flat_concat_goplus"][n_tr:, :n_tr], D_tr_top, a_fl)
    add_v("flat_concat_vi", p_fl, {"fold": fi, "alpha": a_fl})
    add_v("flat_concat_vi_selfDO", with_do(p_fl), {"fold": fi, "alpha": a_fl})
    # Retain only VI blocks needed for fusion / Tier-MKL
    keep_vi = set(CKG_PRESAGE_BLOCKS) | {"complex", "flat_non_cpx_goplus"}
    for bk in list(K_vi_full.keys()):
        if bk not in keep_vi:
            del K_vi_full[bk]
            for fk in K_vi_folds:
                fk.pop(bk, None)
    del K7, K_2b
    gc.collect()
    print(f"  [HCT116 f{fi}] step 4/10 (VI blocks) done ({time.time() - t_f:.0f}s)", flush=True)

    # 5. IDF-only blocks (primary 2-block Complex | flat GO IDF-only, Flat concat IDF-only, 7-block IDF-only)
    K_idf_full, K_idf_folds = fit_block_vi_fold(all_g, blks_g, needed_blocks, D_tr_full, inner_splits, use_vi=False)

    w_2b_idf, a_2b_idf = optimize_mkl_mse(inner_splits, K_idf_folds, D_tr_top, ["complex", "flat_non_cpx_goplus"])
    K_2b_idf = combine_kernels(K_idf_full, w_2b_idf)
    p_2b_idf = krr_fit_predict(K_2b_idf[:n_tr, :n_tr], K_2b_idf[n_tr:, :n_tr], D_tr_top, a_2b_idf)
    add_v("cpx_vs_rest_2block_idf", p_2b_idf, {"fold": fi, "w": w_2b_idf, "alpha": a_2b_idf})
    add_v("cpx_vs_rest_2block_idf_selfDO", with_do(p_2b_idf), {"fold": fi, "w": w_2b_idf, "alpha": a_2b_idf})

    a_fl_idf = select_single_alpha_mse(inner_splits, K_idf_folds, D_tr_top, "flat_concat_goplus")
    p_fl_idf = krr_fit_predict(K_idf_full["flat_concat_goplus"][:n_tr, :n_tr], K_idf_full["flat_concat_goplus"][n_tr:, :n_tr], D_tr_top, a_fl_idf)
    add_v("flat_concat_idf", p_fl_idf, {"fold": fi, "alpha": a_fl_idf})
    add_v("flat_concat_idf_selfDO", with_do(p_fl_idf), {"fold": fi, "alpha": a_fl_idf})

    wn, an = optimize_mkl_mse(inner_splits, K_idf_folds, D_tr_top, list(CKG_V1_BLOCKS))
    Kn = combine_kernels(K_idf_full, wn)
    pn = krr_fit_predict(Kn[:n_tr, :n_tr], Kn[n_tr:, :n_tr], D_tr_top, an)
    add_v("mkl_goplus_no_vi", pn, {"fold": fi, "w": wn, "alpha": an})
    add_v("mkl_goplus_no_vi_selfDO", with_do(pn), {"fold": fi, "w": wn, "alpha": an})
    # Retain only IDF complex block needed for S5 (Tier-MKL + IDF Complex Portal)
    K_idf_cpx_full = K_idf_full["complex"]
    K_idf_cpx_folds = [fk["complex"] for fk in K_idf_folds]
    del K_idf_full, K_idf_folds, K_2b_idf, Kn
    gc.collect()
    print(f"  [HCT116 f{fi}] step 5/10 (IDF blocks) done ({time.time() - t_f:.0f}s)", flush=True)

    # 6. Random 7-group MKL
    rand7_names = sorted(rand7_all.keys())
    r7_f = {b: {g: rand7_all[b][g] for g in all_g} for b in rand7_names}
    Kr7_full, Kr7_folds = fit_block_vi_fold(all_g, r7_f, rand7_names, D_tr_full, inner_splits, use_vi=True)
    wr7, ar7 = optimize_mkl_mse(inner_splits, Kr7_folds, D_tr_top, rand7_names)
    Kr7 = combine_kernels(Kr7_full, wr7)
    pr7 = krr_fit_predict(Kr7[:n_tr, :n_tr], Kr7[n_tr:, :n_tr], D_tr_top, ar7)
    add_v("random_7group_mkl_vi", pr7, {"fold": fi, "w": wr7, "alpha": ar7})
    add_v("random_7group_mkl_vi_selfDO", with_do(pr7), {"fold": fi, "w": wr7, "alpha": ar7})
    del Kr7_full, Kr7_folds, Kr7, r7_f
    gc.collect()
    print(f"  [HCT116 f{fi}] step 6/10 (Rand7) done ({time.time() - t_f:.0f}s)", flush=True)

    # 7. Edge-only GO-Plus (include_ldefs=False)
    blks_e = {b: {g: blks_edge_all[b][g] for g in all_g} for b in GO_OBO_V1_BLOCKS}
    Ke_full, Ke_folds = fit_block_vi_fold(all_g, blks_e, list(GO_OBO_V1_BLOCKS), D_tr_full, inner_splits, use_vi=True)
    we, ae = optimize_mkl_mse(inner_splits, Ke_folds, D_tr_top, list(GO_OBO_V1_BLOCKS))
    Ke = combine_kernels(Ke_full, we)
    pe = krr_fit_predict(Ke[:n_tr, :n_tr], Ke[n_tr:, :n_tr], D_tr_top, ae)
    add_v("mkl_go_edge_only_vi", pe, {"fold": fi, "w": we, "alpha": ae})
    add_v("mkl_go_edge_only_vi_selfDO", with_do(pe), {"fold": fi, "w": we, "alpha": ae})
    del Ke_full, Ke_folds, Ke, blks_e
    gc.collect()
    print(f"  [HCT116 f{fi}] step 7/10 (Edge-only) done ({time.time() - t_f:.0f}s)", flush=True)

    # 8. GO-Plus SVD-128 & GenePert
    X_svd, _ = build_feature_matrix(all_g, blks_g["flat_concat_goplus"], tr_idx, min_train_df=2, max_train_df=250)
    K_svd = svd_embedding_cosine_kernel(X_svd, tr_idx, n_components=128)
    svd_folds = []
    for itr, iva in inner_splits:
        Xin, _ = build_feature_matrix(all_g[:n_tr], blks_g["flat_concat_goplus"], itr, min_train_df=2, max_train_df=250)
        Kin = svd_embedding_cosine_kernel(Xin, itr, n_components=128)
        svd_folds.append({"s": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
    a_svd = select_single_alpha_mse(inner_splits, svd_folds, D_tr_top, "s")
    p_svd = krr_fit_predict(K_svd[:n_tr, :n_tr], K_svd[n_tr:, :n_tr], D_tr_top, a_svd)
    add_v("go_lsa_svd_krr", p_svd, {"fold": fi, "alpha": a_svd})
    add_v("go_lsa_svd_krr_selfDO", with_do(p_svd), {"fold": fi, "alpha": a_svd})
    del K_svd, svd_folds, X_svd
    gc.collect()

    if M_genept is not None:
        M_f = M_genept[idx_order]
        K_gp = linear_ridge_kernel_dense(M_f, tr_idx)
        gp_folds = []
        for itr, iva in inner_splits:
            Kin = linear_ridge_kernel_dense(M_f[:n_tr], itr)
            gp_folds.append({"g": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
        a_gp = select_single_alpha_mse(inner_splits, gp_folds, D_tr_top, "g", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0))
        p_gp = krr_fit_predict(K_gp[:n_tr, :n_tr], K_gp[n_tr:, :n_tr], D_tr_top, a_gp)
        add_v("genepert_ridge", p_gp, {"fold": fi, "alpha": a_gp})
        add_v("genepert_ridge_selfDO", with_do(p_gp), {"fold": fi, "alpha": a_gp})
        del K_gp, gp_folds
        gc.collect()
    print(f"  [HCT116 f{fi}] step 8/10 (SVD + GenePert) done ({time.time() - t_f:.0f}s)", flush=True)

    # 9. PRESAGE K35, F40, F40+CKG, F40+2blk, F40+MSigDBGO
    K_k35 = K_k35_all[np.ix_(idx_order, idx_order)]
    k35_folds = [{"k": (K_k35[np.ix_(itr, itr)], K_k35[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))} for itr, iva in inner_splits]
    a_k35 = select_single_alpha_mse(inner_splits, k35_folds, D_tr_top, "k")
    p_k35 = krr_fit_predict(K_k35[:n_tr, :n_tr], K_k35[n_tr:, :n_tr], D_tr_top, a_k35)
    add_v("KRR_PRESAGE_Knowledge_35", p_k35, {"fold": fi, "alpha": a_k35})
    add_v("KRR_PRESAGE_Knowledge_35_selfDO", with_do(p_k35), {"fold": fi, "alpha": a_k35})

    K_f40 = K_f40_all[np.ix_(idx_order, idx_order)]
    f40_folds = [{"k": (K_f40[np.ix_(itr, itr)], K_f40[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))} for itr, iva in inner_splits]
    a_f40 = select_single_alpha_mse(inner_splits, f40_folds, D_tr_top, "k")
    p_f40 = krr_fit_predict(K_f40[:n_tr, :n_tr], K_f40[n_tr:, :n_tr], D_tr_top, a_f40)
    add_v("KRR_PRESAGE_Full_40", p_f40, {"fold": fi, "alpha": a_f40})
    add_v("KRR_PRESAGE_Full_40_selfDO", with_do(p_f40), {"fold": fi, "alpha": a_f40})

    # F40 + 5-block CKG (0.5/0.5)
    w_map = dict(zip(CKG_PRESAGE_BLOCKS, CKG_PRESAGE_WEIGHTS))
    K_ckg5_full = combine_kernels({b: K_vi_full[b] for b in CKG_PRESAGE_BLOCKS}, w_map)
    K_blend5 = 0.5 * K_f40 + 0.5 * K_ckg5_full
    b5_folds = []
    for k_i, (itr, iva) in enumerate(inner_splits):
        Kc_tr = sum(w_map[b] * K_vi_folds[k_i][b][0] for b in CKG_PRESAGE_BLOCKS) / sum(CKG_PRESAGE_WEIGHTS)
        Kc_va = sum(w_map[b] * K_vi_folds[k_i][b][1] for b in CKG_PRESAGE_BLOCKS) / sum(CKG_PRESAGE_WEIGHTS)
        b5_folds.append({"k": (0.5 * K_f40[np.ix_(itr, itr)] + 0.5 * Kc_tr, 0.5 * K_f40[np.ix_(iva, itr)] + 0.5 * Kc_va, np.ones(len(itr)), np.ones(len(iva)))})
    a_b5 = select_single_alpha_mse(inner_splits, b5_folds, D_tr_top, "k")
    p_b5 = krr_fit_predict(K_blend5[:n_tr, :n_tr], K_blend5[n_tr:, :n_tr], D_tr_top, a_b5)
    add_v("KRR_PRESAGE_Full_40_plus_CKG", p_b5, {"fold": fi, "alpha": a_b5})
    add_v("KRR_PRESAGE_Full_40_plus_CKG_selfDO", with_do(p_b5), {"fold": fi, "alpha": a_b5})

    # F40 + 2-block Complex | flat GO (0.5/0.5, IDF-only inner-fitted weights 1.0/0.7 matching fusion controls)
    K_2b_blend_part = (1.0 * K_vi_full["complex"] + 0.7 * K_vi_full["flat_non_cpx_goplus"]) / 1.7
    K_blend2 = 0.5 * K_f40 + 0.5 * K_2b_blend_part
    b2_folds = []
    for k_i, (itr, iva) in enumerate(inner_splits):
        Kc_tr = (1.0 * K_vi_folds[k_i]["complex"][0] + 0.7 * K_vi_folds[k_i]["flat_non_cpx_goplus"][0]) / 1.7
        Kc_va = (1.0 * K_vi_folds[k_i]["complex"][1] + 0.7 * K_vi_folds[k_i]["flat_non_cpx_goplus"][1]) / 1.7
        b2_folds.append({"k": (0.5 * K_f40[np.ix_(itr, itr)] + 0.5 * Kc_tr, 0.5 * K_f40[np.ix_(iva, itr)] + 0.5 * Kc_va, np.ones(len(itr)), np.ones(len(iva)))})
    a_b2 = select_single_alpha_mse(inner_splits, b2_folds, D_tr_top, "k")
    p_b2 = krr_fit_predict(K_blend2[:n_tr, :n_tr], K_blend2[n_tr:, :n_tr], D_tr_top, a_b2)
    add_v("KRR_PRESAGE_Full_40_plus_2blk_selfDO", with_do(p_b2), {"fold": fi, "alpha": a_b2})

    # F40 + MSigDB GO (0.5/0.5, zero new sources)
    K_msig8 = K_msig8_all[np.ix_(idx_order, idx_order)]
    p_ms, a_ms = _eval_blended_krr(K_f40, all_g, tr_idx, va_idx, D_tr_top, D_tr_full, inner_splits, lambda _idx, _D: K_msig8)
    add_v("KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", with_do(p_ms), {"fold": fi, "alpha": a_ms})
    del K_k35, k35_folds, K_f40, f40_folds, K_ckg5_full, K_blend5, b5_folds, K_2b_blend_part, K_blend2, b2_folds, K_msig8
    gc.collect()
    print(f"  [HCT116 f{fi}] step 9/10 (PRESAGE blends) done ({time.time() - t_f:.0f}s)", flush=True)

    # 10. Source-weighted PRESAGE F40 Tier-MKL + Complex Portal (+ flat GO + IDF Complex Portal)
    Kt_full: Dict[str, np.ndarray] = {t: K_tiers_all[t][np.ix_(idx_order, idx_order)] for t in TIER_NAMES}
    Kt_full["complex"] = K_vi_full["complex"]
    Kt_full["flat_non_cpx"] = K_vi_full["flat_non_cpx_goplus"]
    Kt_full["complex_idf"] = K_idf_cpx_full

    tier_folds: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for k_i, (itr, iva) in enumerate(inner_splits):
        ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
        fk = {t: (Kt_full[t][np.ix_(itr, itr)], Kt_full[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
        fk["complex"] = K_vi_folds[k_i]["complex"]
        fk["flat_non_cpx"] = K_vi_folds[k_i]["flat_non_cpx_goplus"]
        fk["complex_idf"] = K_idf_cpx_folds[k_i]
        tier_folds.append(fk)
    del K_vi_full, K_vi_folds, K_idf_cpx_full, K_idf_cpx_folds
    gc.collect()

    w_t, a_t = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES)
    Kt_comb = combine_kernels(Kt_full, w_t)
    p_t = krr_fit_predict(Kt_comb[:n_tr, :n_tr], Kt_comb[n_tr:, :n_tr], D_tr_top, a_t)
    add_v("KRR_PRESAGE_F40_TierMKL_selfDO", with_do(p_t), {"fold": fi, "w": w_t, "alpha": a_t})

    w_tc, a_tc = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES + ["complex"])
    Ktc_comb = combine_kernels(Kt_full, w_tc)
    p_tc = krr_fit_predict(Ktc_comb[:n_tr, :n_tr], Ktc_comb[n_tr:, :n_tr], D_tr_top, a_tc)
    add_v("KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", with_do(p_tc), {"fold": fi, "w": w_tc, "alpha": a_tc})

    w_tcg, a_tcg = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES + ["complex", "flat_non_cpx"])
    Ktcg_comb = combine_kernels(Kt_full, w_tcg)
    p_tcg = krr_fit_predict(Ktcg_comb[:n_tr, :n_tr], Ktcg_comb[n_tr:, :n_tr], D_tr_top, a_tcg)
    add_v("KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO", with_do(p_tcg), {"fold": fi, "w": w_tcg, "alpha": a_tcg})

    w_tci, a_tci = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES + ["complex_idf"])
    Ktci_comb = combine_kernels(Kt_full, w_tci)
    p_tci = krr_fit_predict(Ktci_comb[:n_tr, :n_tr], Ktci_comb[n_tr:, :n_tr], D_tr_top, a_tci)
    add_v("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", with_do(p_tci), {"fold": fi, "w": w_tci, "alpha": a_tci})

    fold_cache_dir.mkdir(parents=True, exist_ok=True)
    out_fold = fold_cache_dir / f"hct116_fold{fi}.npz"
    payload = {
        "fold_id": np.int32(fi),
        "eval_genes": np.array(te_genes, dtype=object),
        "no_cpx_mask": no_cpx_fold,
        "obs_top": D_te_top.astype(np.float16),
        "tr_mean": tr_mean.astype(np.float16),
        "pruning_frac": np.float64(pruning_frac),
        "meta_json": np.array(json.dumps(fold_meta), dtype=object),
    }
    for vname, mdict in fold_metrics.items():
        for mk in METRIC_KEYS:
            payload[f"m__{vname}__{mk}"] = mdict[mk]
        payload[f"p__{vname}"] = fold_preds[vname]
    np.savez_compressed(out_fold, **payload)
    print(
        f"  [HCT116 fold {fi}] done in {time.time() - t_f:.1f}s | n_eval={len(te_genes)} has_cpx={int((~no_cpx_fold).sum())} "
        f"| pruned={100*pruning_frac:.1f}% | 2blk_idf={fold_metrics['cpx_vs_rest_2block_idf_selfDO']['r_sys'].mean():.4f} "
        f"| F40={fold_metrics['KRR_PRESAGE_Full_40_selfDO']['r_sys'].mean():.4f} "
        f"| TierMKL={fold_metrics['KRR_PRESAGE_F40_TierMKL_selfDO']['r_sys'].mean():.4f} "
        f"| TierMKL+Cpx={fold_metrics['KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO']['r_sys'].mean():.4f}",
        flush=True,
    )
    return out_fold


def merge_folds(fold_cache_dir: Path, pert_genes: List[str], readout_top: List[str], ckg_gp: OntologyCKG) -> None:
    contract = load_hct116_contract()
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[np.ndarray] = []
    obs_all: List[np.ndarray] = []
    tr_mean_all: List[np.ndarray] = []
    pruning_fracs: List[float] = []
    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    v_preds: Dict[str, List[np.ndarray]] = {}
    v_meta: Dict[str, List[dict]] = {}

    for fi in range(5):
        fp = fold_cache_dir / f"hct116_fold{fi}.npz"
        if not fp.exists():
            raise FileNotFoundError(f"Missing fold cache file: {fp}")
        z = np.load(fp, allow_pickle=True)
        eg = [str(g) for g in z["eval_genes"]]
        eval_genes_all.extend(eg)
        fold_ids_all.extend([fi] * len(eg))
        no_cpx_all.append(z["no_cpx_mask"].astype(bool))
        obs_all.append(z["obs_top"])
        tr_mean_all.append(z["tr_mean"])
        pruning_fracs.append(float(z["pruning_frac"]))
        meta_f = json.loads(str(z["meta_json"]))
        for vname, md in meta_f.items():
            v_meta.setdefault(vname, []).append(md)
            v_metrics.setdefault(vname, {mk: [] for mk in METRIC_KEYS})
            for mk in METRIC_KEYS:
                v_metrics[vname][mk].append(z[f"m__{vname}__{mk}"])
            v_preds.setdefault(vname, []).append(z[f"p__{vname}"])

    no_cpx_arr = np.concatenate(no_cpx_all)
    has_cpx_arr = ~no_cpx_arr
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg_gp.gene_complexes, ckg_gp.complex_members)
    n_comp_total = len(set(comp_ids))
    n_comp_has_cpx = len({comp_ids[i] for i in range(len(comp_ids)) if has_cpx_arr[i]})

    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "eval_genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
        "has_cpx_mask": has_cpx_arr,
        "component_ids": np.array(comp_ids, dtype=object),
    }
    pred_payload: Dict[str, np.ndarray] = {
        "eval_genes": np.array(eval_genes_all, dtype=object),
        "readout_top": np.array(readout_top, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "obs_top": np.concatenate(obs_all, axis=0),
        "train_mean_per_fold": np.stack(tr_mean_all, axis=0),
    }

    summary: Dict[str, Dict] = {}
    for vname, mdict in v_metrics.items():
        m_cat = {mk: np.concatenate(mdict[mk]) for mk in METRIC_KEYS}
        for mk in METRIC_KEYS:
            npz_payload[f"{vname}__{mk}"] = m_cat[mk]
        pred_payload[f"{vname}__pred"] = np.concatenate(v_preds[vname], axis=0)
        summary[vname] = {
            "all": summarize_metrics(m_cat),
            "has_cpx": summarize_metrics(m_cat, has_cpx_arr),
            "no_cpx": summarize_metrics(m_cat, no_cpx_arr),
            "per_split": v_meta[vname],
        }

    def eval_family(specs: List[dict], seed_base: int) -> Dict[str, dict]:
        out = {}
        raw_ps = []
        ids = []
        for idx, sp in enumerate(specs):
            cid = sp["id"]
            ma, mb = sp["model_a"], sp["model_b"]
            mk = sp["metric"]
            st = sp.get("stratum", "all")
            va = npz_payload[f"{ma}__{mk}"]
            vb = npz_payload[f"{mb}__{mk}"]
            mask = has_cpx_arr if st == "has_cpx" else (no_cpx_arr if st == "no_cpx" else np.ones(len(va), dtype=bool))
            a_s, b_s = va[mask], vb[mask]
            c_s = [comp_ids[i] for i in range(len(comp_ids)) if mask[i]]
            b_res = paired_gene_bootstrap(a_s, b_s, c_s, n_boot=5000, seed=seed_base + idx)
            p_raw = paired_gene_signflip_p(a_s, b_s, c_s, n_perm=10000, seed=seed_base + 100 + idx)
            out[cid] = {
                "id": cid,
                "model_a": ma,
                "model_b": mb,
                "stratum": st,
                "metric": mk,
                "n_obs": int(mask.sum()),
                "n_clusters": len(set(c_s)),
                "delta": float(b_res["delta"]),
                "ci_lo": float(b_res["ci_lo"]),
                "ci_hi": float(b_res["ci_hi"]),
                "p_raw": float(p_raw),
                "description": sp.get("description", ""),
            }
            raw_ps.append(p_raw)
            ids.append(cid)
        adj = holm_bonferroni(raw_ps)
        for cid, ph in zip(ids, adj):
            out[cid]["p_holm"] = float(ph)
        return out

    primary_results = eval_family(contract["primary_contrasts"], seed_base=20261213)
    secondary_results = eval_family(contract["secondary_contrasts"], seed_base=20261313)

    out_npz = OUT_DIR / "orion_prospective_hct116_per_pert.npz"
    out_pred = OUT_DIR / "orion_prospective_hct116_predictions.npz"
    out_json = OUT_DIR / "orion_prospective_hct116.json"
    np.savez_compressed(out_npz, **npz_payload)
    np.savez_compressed(out_pred, **pred_payload)

    import subprocess as _sp
    try:
        git_sha = _sp.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(PKG_DIR), text=True).strip()
    except Exception:
        git_sha = "unknown"
    report = {
        "contract_version": contract["contract_version"],
        "provenance": {
            "contract_tag": "v1.3.0-pre-hct116",
            "executed_commit": git_sha,
            "post_tag_bugfix_commits": ["3363822", "b2731d6"],
            "archived_logs_dir": "docs/hct116_run_logs",
        },
        "dataset": "orion_hct116",
        "n_obs": len(eval_genes_all),
        "n_has_cpx": int(has_cpx_arr.sum()),
        "n_no_cpx": int(no_cpx_arr.sum()),
        "n_clusters": n_comp_total,
        "n_has_cpx_clusters": n_comp_has_cpx,
        "mean_vi_pruning_frac": float(np.mean(pruning_fracs)),
        "per_fold_vi_pruning_frac": pruning_fracs,
        "summary": summary,
        "primary_contrasts": primary_results,
        "secondary_contrasts": secondary_results,
    }
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n=== MERGED HCT116 PROSPECTIVE RESULTS ({out_json}) ===", flush=True)
    print(f"  n={len(eval_genes_all)} | has_cpx={int(has_cpx_arr.sum())} ({n_comp_has_cpx} clusters) | total_clusters={n_comp_total} | VI pruned={100*np.mean(pruning_fracs):.1f}%", flush=True)
    for cid, r in primary_results.items():
        print(f"  PRIMARY   {cid}: {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p_raw={r['p_raw']:.4f} p_holm={r['p_holm']:.4f} | {r['description']}", flush=True)
    for cid, r in secondary_results.items():
        print(f"  SECONDARY {cid}: {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p_raw={r['p_raw']:.4f} p_holm={r['p_holm']:.4f} | {r['description']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orion-dir", type=Path, default=Path(os.environ.get("CKG_ORION_DIR", "data/orion/preprocessed")))
    ap.add_argument("--fold", type=int, default=None, help="Run a single outer fold (0..4) and cache to --fold-cache-dir")
    ap.add_argument("--merge", action="store_true", help="Merge cached folds 0..4 and compute registered inference")
    ap.add_argument("--fold-cache-dir", type=Path, default=OUT_DIR / "hct116_fold_cache")
    args = ap.parse_args()

    contract = load_hct116_contract()
    pert_genes, readout_top, D_full, D_top, _ = load_orion_hct116(args.orion_dir)
    n_total = len(pert_genes)

    rng = np.random.default_rng(int(contract["dataset"]["cv_seed"]))
    perm = rng.permutation(n_total)
    fold_chunks = [np.sort(c) for c in np.array_split(perm, 5)]

    # Save deterministic split manifest (only from fold 0 or sequential run to avoid parallel write race)
    if args.fold in (None, 0):
        split_dir = PKG_DIR / "manifests" / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)
        split_path = split_dir / "orion_hct116_5fold.json"
        tmp_path = split_dir / f".orion_hct116_5fold.{os.getpid()}.tmp"
        tmp_path.write_text(json.dumps({
            "dataset": "orion_hct116",
            "seed": int(contract["dataset"]["cv_seed"]),
            "n_perturbations": n_total,
            "folds": {f"fold_{i}": [pert_genes[j] for j in ch] for i, ch in enumerate(fold_chunks)},
        }, indent=2))
        os.replace(tmp_path, split_path)

    omni_p = PATHS.omnipath if PATHS.omnipath.exists() else None
    ckg_gp = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff="20231231", include_ldefs=True)

    if args.merge:
        merge_folds(args.fold_cache_dir, pert_genes, readout_top, ckg_gp)
        return

    ckg_edge = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff="20231231", include_ldefs=False)
    blks_gp_all = ckg_gp.extract_ckg_v1_blocks(pert_genes)
    blks_edge_all = ckg_edge.extract_ckg_v1_blocks(pert_genes)
    shuf_flat = curveball_shuffle_features(pert_genes, blks_gp_all["flat_concat_goplus"], seed=20261212, n_trades=50)
    rand7_all = make_random_feature_partition(pert_genes, blks_gp_all["flat_concat_goplus"], n_groups=7, seed=20261212)

    M_genept = load_pickle_embedding("other_embeddings/GenePT_ada.pkl", pert_genes)
    K_k35_all = _load_presage_kernels(pert_genes, KNOWLEDGE_35_FILES)
    K_f40_all = _load_presage_kernels(pert_genes, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)
    K_msig8_all = _load_presage_kernels(pert_genes, MSIGDB_GO_8)
    K_tiers_all = {t: _load_presage_kernels(pert_genes, fl) for t, fl in PRESAGE_TIERS.items()}

    folds_to_run = [args.fold] if args.fold is not None else list(range(5))
    for fi in folds_to_run:
        run_single_fold(
            fi, fold_chunks, pert_genes, readout_top, D_full, D_top,
            ckg_gp, ckg_edge, blks_gp_all, blks_edge_all, shuf_flat, rand7_all,
            M_genept, K_k35_all, K_f40_all, K_msig8_all, K_tiers_all, args.fold_cache_dir,
        )
    if args.fold is None:
        merge_folds(args.fold_cache_dir, pert_genes, readout_top, ckg_gp)


if __name__ == "__main__":
    main()
