"""Prospective single-shot holdout evaluation on 2025 X-Atlas/Orion HEK293T.

Implements PROSPECTIVE_ORION_CONTRACT.json strictly:
  - Screen: arcinstitute/PIE_x_atlas_orion preprocessed/ (HEK293T, CVCL_0063, all 4,297 perturbations)
  - Zero outcome-based filtering; top 1,000 control-expressed genes from ctrl_means[hek293t]
  - Pre-2024 GO-Plus (2023-11-15) and GAF (<= 2023-12-31); pinned Complex Portal & PRESAGE cache
  - Deterministic 5-fold CV (seed=20261212) scored ONCE
  - Complex Portal connected-component cluster inference + Holm-Bonferroni across P1-P8
  - Stratified reporting: >=2 Complex Portal training partners (has_cpx) vs <2 (no_cpx)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.ontology import CKG_V1_BLOCKS, GO_OBO_V1_BLOCKS, OntologyCKG
from ckg_perturb.metrics import (
    evaluate_predictions,
    holm_bonferroni,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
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
from scripts.run_supplementary_controls import (
    KNOWLEDGE_35_FILES,
    WIDE_GRID,
    cosine_kernel_dense,
    linear_ridge_kernel_dense,
    load_pickle_embedding,
)

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")

EXPERIMENTAL_5_FILES = [
    "other_embeddings/HeLa_DMEM.pkl",
    "other_embeddings/A549_CP186.pkl",
    "other_embeddings/HeLa_HPLM.pkl",
    "other_embeddings/CRISPRGeneEffectDepMap.pkl",
    "other_embeddings/funk.cellprofiler.embeddings.pkl",
]
CKG_PRESAGE_BLOCKS = ("complex", "goplus_enriched_dir", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned")
CKG_PRESAGE_WEIGHTS = (1.0, 0.7, 0.35, 0.25, 0.20)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_orion_hek293t(orion_dir: Path) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load and SHA256-verify X-Atlas/Orion HEK293T preprocessed arrays."""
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

    ctx_id = int(meta["context_to_id"]["hek293t"])
    genes = list(meta["genes"])
    id_to_pert = {int(v): str(k) for k, v in meta["pert_to_id"].items()}

    ctx_ids = np.load(orion_dir / "ctx_ids.npy")
    pert_ids = np.load(orion_dir / "pert_ids.npy")
    ctrl_means = np.load(orion_dir / "ctrl_means.npy")
    delta_p = np.load(orion_dir / "delta_p.npy", mmap_mode="r")

    mask = ctx_ids == ctx_id
    row_idx = np.where(mask)[0]
    pert_genes = [id_to_pert[int(pert_ids[i])] for i in row_idx]
    ctrl_vec = np.asarray(ctrl_means[ctx_id], dtype=np.float32)
    top_idx = np.argsort(ctrl_vec)[::-1][:1000]
    readout_top = [genes[i] for i in top_idx]

    # Materialize HEK293T rows cleanly (4,297 x 22,182 float32 ~ 381 MB)
    D_full = np.nan_to_num(np.asarray(delta_p[row_idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    D_top = D_full[:, top_idx].astype(np.float64)
    print(f"  Loaded Orion HEK293T: n_perts={len(pert_genes)}, n_genes={D_full.shape[1]}, top_k={D_top.shape[1]}", flush=True)
    return pert_genes, readout_top, D_full, D_top, top_idx


def fit_block_vi_fold(
    all_g: List[str],
    blks: Dict[str, Dict[str, Dict[str, float]]],
    block_list: List[str],
    D_tr_vi: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    use_vi: bool = True,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    n_tr = D_tr_vi.shape[0]
    tr_idx = np.arange(n_tr)
    K_full: Dict[str, np.ndarray] = {}
    for b in block_list:
        Xb, _ = build_feature_matrix(all_g, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        if use_vi:
            _, wb = version_invariant_kernel_loo(Xb[:n_tr], D_tr_vi, power=1.0, with_idf=True)
            K_full[b] = apply_weighted_kernel(Xb, wb)
        else:
            K_full[b] = idf_cosine_kernel(Xb, tr_idx)

    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for itr, iva in inner_splits:
        fk = {}
        for b in block_list:
            Xb, _ = build_feature_matrix(all_g[:n_tr], blks[b], itr, min_train_df=2, max_train_df=250)
            if use_vi:
                _, wb = version_invariant_kernel_loo(Xb[itr], D_tr_vi[itr], power=1.0, with_idf=True)
                Kb = apply_weighted_kernel(Xb, wb)
            else:
                Kb = idf_cosine_kernel(Xb, itr)
            fk[b] = (Kb[np.ix_(itr, itr)], Kb[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))
        fold_Ks.append(fk)
    return K_full, fold_Ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orion-dir", type=Path, default=Path(os.environ.get("CKG_ORION_DIR", "data/orion/preprocessed")))
    args = ap.parse_args()

    t0 = time.time()
    print("=== PROSPECTIVE SINGLE-SHOT HOLDOUT: X-Atlas/Orion HEK293T ===", flush=True)
    contract_path = PKG_DIR / "PROSPECTIVE_ORION_CONTRACT.json"
    contract = json.loads(contract_path.read_text())

    pert_genes, readout_top, D_full, D_top, top_idx = load_orion_hek293t(args.orion_dir)
    n_total = len(pert_genes)

    # Deterministic 5-fold CV (seed=20261212)
    rng = np.random.default_rng(int(contract["dataset"]["cv_seed"]))
    perm = rng.permutation(n_total)
    fold_chunks = [np.sort(c) for c in np.array_split(perm, 5)]

    # Save exact split manifest
    split_manifest = {
        "dataset": "orion_hek293t",
        "seed": int(contract["dataset"]["cv_seed"]),
        "n_perturbations": n_total,
        "folds": {f"fold_{i}": [pert_genes[j] for j in ch] for i, ch in enumerate(fold_chunks)},
    }
    split_dir = PKG_DIR / "manifests" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "orion_hek293t_5fold.json").write_text(json.dumps(split_manifest, indent=2))

    # Pre-2024 GO-Plus (2023-11-15) & GAF (<= 2023-12-31)
    omni_p = PATHS.omnipath if PATHS.omnipath.exists() else None
    ckg_gp = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff="20231231", include_ldefs=True)
    ckg_edge = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff="20231231", include_ldefs=False)

    blks_gp_all = ckg_gp.extract_ckg_v1_blocks(pert_genes)
    blks_edge_all = ckg_edge.extract_ckg_v1_blocks(pert_genes)
    gene_to_idx = {g: i for i, g in enumerate(pert_genes)}

    # Precompute PRESAGE / GenePT embeddings across all 4,297 HEK293T genes once
    M_genept = load_pickle_embedding("other_embeddings/GenePT_ada.pkl", pert_genes)
    k35_list = [cosine_kernel_dense(M) for rp in KNOWLEDGE_35_FILES if (M := load_pickle_embedding(rp, pert_genes)) is not None]
    e5_list = [cosine_kernel_dense(M) for rp in EXPERIMENTAL_5_FILES if (M := load_pickle_embedding(rp, pert_genes)) is not None]
    K_k35_all = sum(k35_list) / float(len(k35_list)) if k35_list else None
    K_f40_all = sum(k35_list + e5_list) / float(len(k35_list + e5_list)) if (k35_list or e5_list) else None
    print(f"  Loaded PRESAGE kernels: K35={len(k35_list)}/35, Exp5={len(e5_list)}/5, GenePT={M_genept is not None}", flush=True)

    # Shuffled CKG & membership-preserving random 7-group partition (precomputed on full gene set without touching labels)
    shuf_flat = curveball_shuffle_features(pert_genes, blks_gp_all["flat_concat_goplus"], seed=20261212, n_trades=50)
    rand7_all = make_random_feature_partition(pert_genes, blks_gp_all["flat_concat_goplus"], n_groups=7, seed=20261212)
    rand7_names = sorted(rand7_all.keys())

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    v_preds: Dict[str, List[np.ndarray]] = {}
    v_meta: Dict[str, List[dict]] = {}
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    obs_all: List[np.ndarray] = []
    tr_mean_all: List[np.ndarray] = []

    def add_v(name: str, pred: np.ndarray, obs: np.ndarray, tr_mean: np.ndarray, meta: dict) -> None:
        m = evaluate_predictions(pred, obs, tr_mean)
        v_metrics.setdefault(name, {k: [] for k in METRIC_KEYS})
        for k in METRIC_KEYS:
            v_metrics[name][k].append(m[k])
        v_preds.setdefault(name, []).append(pred.astype(np.float16))
        v_meta.setdefault(name, []).append(meta)

    all_pos = np.arange(n_total)
    for fi, te_pos in enumerate(fold_chunks):
        t_f = time.time()
        tr_pos = np.setdiff1d(all_pos, te_pos)
        tr_genes = [pert_genes[i] for i in tr_pos]
        te_genes = [pert_genes[i] for i in te_pos]
        all_g = tr_genes + te_genes
        n_tr = len(tr_genes)
        idx_order = np.concatenate([tr_pos, te_pos])

        D_tr_full = D_full[tr_pos]
        D_tr_top = D_top[tr_pos]
        D_te_top = D_top[te_pos]
        tr_mean = D_tr_top.mean(axis=0)

        eval_genes_all.extend(te_genes)
        fold_ids_all.extend([fi] * len(te_genes))
        obs_all.append(D_te_top.astype(np.float16))
        tr_mean_all.append(tr_mean.astype(np.float16))

        tr_set = set(tr_genes)
        for g in te_genes:
            has_2 = any(len(ckg_gp.complex_members[c] & tr_set) >= 2 for c in ckg_gp.gene_complexes.get(g, ()))
            no_cpx_all.append(not has_2)

        # Deterministic 3-fold inner CV
        irng = np.random.default_rng(20261212 + fi)
        iperm = irng.permutation(n_tr)
        ichunks = np.array_split(iperm, 3)
        inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ichunks]

        def with_do(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, te_genes, readout_top, tr_genes, D_tr_top)

        # 1. Constant training mean
        add_v("train_mean", np.tile(tr_mean, (len(te_genes), 1)), D_te_top, tr_mean, {"fold": fi})

        # 2. Curveball-shuffled CKG
        X_sh, _ = build_feature_matrix(all_g, shuf_flat, np.arange(n_tr), min_train_df=2, max_train_df=250)
        _, w_sh = version_invariant_kernel_loo(X_sh[:n_tr], D_tr_full, power=1.0, with_idf=True)
        K_sh = apply_weighted_kernel(X_sh, w_sh)
        p_sh = krr_fit_predict(K_sh[:n_tr, :n_tr], K_sh[n_tr:, :n_tr], D_tr_top, 3.0)
        add_v("shuffled_ckg", p_sh, D_te_top, tr_mean, {"fold": fi})

        # 3. Untyped GO KRR
        blks_g = {k: {g: blks_gp_all[k][g] for g in all_g} for k in list(CKG_V1_BLOCKS) + ["untyped_go", "direct_go", "flat_concat_goplus", "flat_non_cpx_goplus"]}
        X_ug, _ = build_feature_matrix(all_g, blks_g["untyped_go"], np.arange(n_tr), min_train_df=2, max_train_df=250)
        K_ug = idf_cosine_kernel(X_ug, np.arange(n_tr))
        ug_folds = []
        for itr, iva in inner_splits:
            X_in, _ = build_feature_matrix(all_g[:n_tr], blks_g["untyped_go"], itr, min_train_df=2, max_train_df=250)
            Kin = idf_cosine_kernel(X_in, itr)
            ug_folds.append({"u": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
        a_ug = select_single_alpha_mse(inner_splits, ug_folds, D_tr_top, "u")
        p_ug = krr_fit_predict(K_ug[:n_tr, :n_tr], K_ug[n_tr:, :n_tr], D_tr_top, a_ug)
        add_v("untyped_go_krr", p_ug, D_te_top, tr_mean, {"fold": fi, "alpha": a_ug})
        add_v("untyped_go_krr_selfDO", with_do(p_ug), D_te_top, tr_mean, {"fold": fi, "alpha": a_ug})

        # 4. 7-block CKG-Pert (+ wide grid + Complex-only + Cpx+directGO + 2-block Cpx|Rest + Flat concat)
        needed_blocks = list(CKG_V1_BLOCKS) + ["direct_go", "flat_concat_goplus", "flat_non_cpx_goplus"]
        K_vi_full, K_vi_folds = fit_block_vi_fold(all_g, blks_g, needed_blocks, D_tr_full, inner_splits, use_vi=True)

        # CKG-Pert (standard grid <= 2.0)
        w7, a7 = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, list(CKG_V1_BLOCKS))
        K7 = combine_kernels(K_vi_full, w7)
        p7 = krr_fit_predict(K7[:n_tr, :n_tr], K7[n_tr:, :n_tr], D_tr_top, a7)
        add_v("ckg_pert_no_selfdo", p7, D_te_top, tr_mean, {"fold": fi, "w": w7, "alpha": a7})
        add_v("ckg_pert", with_do(p7), D_te_top, tr_mean, {"fold": fi, "w": w7, "alpha": a7})

        # CKG-Pert wide grid (<= 8.0)
        w7w, a7w = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, list(CKG_V1_BLOCKS), grid=WIDE_GRID)
        K7w = combine_kernels(K_vi_full, w7w)
        p7w = krr_fit_predict(K7w[:n_tr, :n_tr], K7w[n_tr:, :n_tr], D_tr_top, a7w)
        add_v("ckg_pert_widegrid_no_selfdo", p7w, D_te_top, tr_mean, {"fold": fi, "w": w7w, "alpha": a7w})
        add_v("ckg_pert_widegrid", with_do(p7w), D_te_top, tr_mean, {"fold": fi, "w": w7w, "alpha": a7w})

        # Complex-only
        a_cpx = select_single_alpha_mse(inner_splits, K_vi_folds, D_tr_top, "complex")
        p_cpx = krr_fit_predict(K_vi_full["complex"][:n_tr, :n_tr], K_vi_full["complex"][n_tr:, :n_tr], D_tr_top, a_cpx)
        add_v("complex_only_vi", p_cpx, D_te_top, tr_mean, {"fold": fi, "alpha": a_cpx})
        add_v("complex_only_vi_selfDO", with_do(p_cpx), D_te_top, tr_mean, {"fold": fi, "alpha": a_cpx})

        # Complex + direct GO (2-block)
        w_cd, a_cd = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, ["complex", "direct_go"])
        K_cd = combine_kernels(K_vi_full, w_cd)
        p_cd = krr_fit_predict(K_cd[:n_tr, :n_tr], K_cd[n_tr:, :n_tr], D_tr_top, a_cd)
        add_v("cpx_plus_direct_go_vi", p_cd, D_te_top, tr_mean, {"fold": fi, "w": w_cd, "alpha": a_cd})
        add_v("cpx_plus_direct_go_vi_selfDO", with_do(p_cd), D_te_top, tr_mean, {"fold": fi, "w": w_cd, "alpha": a_cd})

        # Complex | flat non-complex GO-Plus (2-block)
        w_2b, a_2b = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, ["complex", "flat_non_cpx_goplus"])
        K_2b = combine_kernels(K_vi_full, w_2b)
        p_2b = krr_fit_predict(K_2b[:n_tr, :n_tr], K_2b[n_tr:, :n_tr], D_tr_top, a_2b)
        add_v("cpx_vs_rest_2block_vi", p_2b, D_te_top, tr_mean, {"fold": fi, "w": w_2b, "alpha": a_2b})
        add_v("cpx_vs_rest_2block_vi_selfDO", with_do(p_2b), D_te_top, tr_mean, {"fold": fi, "w": w_2b, "alpha": a_2b})

        # Zero-overwrite flat concatenation
        a_fl = select_single_alpha_mse(inner_splits, K_vi_folds, D_tr_top, "flat_concat_goplus")
        p_fl = krr_fit_predict(K_vi_full["flat_concat_goplus"][:n_tr, :n_tr], K_vi_full["flat_concat_goplus"][n_tr:, :n_tr], D_tr_top, a_fl)
        add_v("flat_concat_vi", p_fl, D_te_top, tr_mean, {"fold": fi, "alpha": a_fl})
        add_v("flat_concat_vi_selfDO", with_do(p_fl), D_te_top, tr_mean, {"fold": fi, "alpha": a_fl})

        # 5. Membership-preserving random 7-group MKL
        r7_f = {b: {g: rand7_all[b][g] for g in all_g} for b in rand7_names}
        Kr7_full, Kr7_folds = fit_block_vi_fold(all_g, r7_f, rand7_names, D_tr_full, inner_splits, use_vi=True)
        wr7, ar7 = optimize_mkl_mse(inner_splits, Kr7_folds, D_tr_top, rand7_names)
        Kr7 = combine_kernels(Kr7_full, wr7)
        pr7 = krr_fit_predict(Kr7[:n_tr, :n_tr], Kr7[n_tr:, :n_tr], D_tr_top, ar7)
        add_v("random_7group_mkl_vi", pr7, D_te_top, tr_mean, {"fold": fi, "w": wr7, "alpha": ar7})
        add_v("random_7group_mkl_vi_selfDO", with_do(pr7), D_te_top, tr_mean, {"fold": fi, "w": wr7, "alpha": ar7})

        # 6. GO-Plus without logical definitions (edge-only MKL, include_ldefs=False)
        blks_e = {b: {g: blks_edge_all[b][g] for g in all_g} for b in GO_OBO_V1_BLOCKS}
        Ke_full, Ke_folds = fit_block_vi_fold(all_g, blks_e, list(GO_OBO_V1_BLOCKS), D_tr_full, inner_splits, use_vi=True)
        we, ae = optimize_mkl_mse(inner_splits, Ke_folds, D_tr_top, list(GO_OBO_V1_BLOCKS))
        Ke = combine_kernels(Ke_full, we)
        pe = krr_fit_predict(Ke[:n_tr, :n_tr], Ke[n_tr:, :n_tr], D_tr_top, ae)
        add_v("mkl_go_edge_only_vi", pe, D_te_top, tr_mean, {"fold": fi, "w": we, "alpha": ae})
        add_v("mkl_go_edge_only_vi_selfDO", with_do(pe), D_te_top, tr_mean, {"fold": fi, "w": we, "alpha": ae})

        # 7. IDF-only MKL (no VI)
        Kn_full, Kn_folds = fit_block_vi_fold(all_g, blks_g, list(CKG_V1_BLOCKS), D_tr_full, inner_splits, use_vi=False)
        wn, an = optimize_mkl_mse(inner_splits, Kn_folds, D_tr_top, list(CKG_V1_BLOCKS))
        Kn = combine_kernels(Kn_full, wn)
        pn = krr_fit_predict(Kn[:n_tr, :n_tr], Kn[n_tr:, :n_tr], D_tr_top, an)
        add_v("mkl_goplus_no_vi", pn, D_te_top, tr_mean, {"fold": fi, "w": wn, "alpha": an})

        # 8. Dense 128-d ontology-embedding SVD/LSA cosine KRR
        X_flat, _ = build_feature_matrix(all_g, blks_g["flat_concat_goplus"], np.arange(n_tr), min_train_df=2, max_train_df=250)
        K_lsa = svd_embedding_cosine_kernel(X_flat, np.arange(n_tr), n_components=128)
        lsa_folds = []
        for itr, iva in inner_splits:
            X_in, _ = build_feature_matrix(all_g[:n_tr], blks_g["flat_concat_goplus"], itr, min_train_df=2, max_train_df=250)
            Kin = svd_embedding_cosine_kernel(X_in, itr, n_components=128)
            lsa_folds.append({"lsa": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
        a_lsa = select_single_alpha_mse(inner_splits, lsa_folds, D_tr_top, "lsa")
        p_lsa = krr_fit_predict(K_lsa[:n_tr, :n_tr], K_lsa[n_tr:, :n_tr], D_tr_top, a_lsa)
        add_v("go_lsa_svd_krr", p_lsa, D_te_top, tr_mean, {"fold": fi, "alpha": a_lsa})
        add_v("go_lsa_svd_krr_selfDO", with_do(p_lsa), D_te_top, tr_mean, {"fold": fi, "alpha": a_lsa})

        # 9. GenePert (GenePT_ada ridge)
        if M_genept is not None:
            M_f = M_genept[idx_order]
            K_gp = linear_ridge_kernel_dense(M_f, np.arange(n_tr))
            gp_folds = []
            for itr, iva in inner_splits:
                Kin = linear_ridge_kernel_dense(M_f[:n_tr], itr)
                gp_folds.append({"gp": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
            a_gp = select_single_alpha_mse(inner_splits, gp_folds, D_tr_top, "gp", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0))
            p_gp = krr_fit_predict(K_gp[:n_tr, :n_tr], K_gp[n_tr:, :n_tr], D_tr_top, a_gp)
            add_v("genepert_ridge", p_gp, D_te_top, tr_mean, {"fold": fi, "alpha": a_gp})
            add_v("genepert_ridge_selfDO", with_do(p_gp), D_te_top, tr_mean, {"fold": fi, "alpha": a_gp})

        # 10. PRESAGE KRR Knowledge 35, Full 40, and Full 40 + CKG (leak-free 3-fold inner CV)
        if K_k35_all is not None:
            K35 = K_k35_all[np.ix_(idx_order, idx_order)]
            k35_f = [{"k": (K35[np.ix_(itr, itr)], K35[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))} for itr, iva in inner_splits]
            a35 = select_single_alpha_mse(inner_splits, k35_f, D_tr_top, "k", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0))
            p35 = krr_fit_predict(K35[:n_tr, :n_tr], K35[n_tr:, :n_tr], D_tr_top, a35)
            add_v("KRR_PRESAGE_Knowledge_35", p35, D_te_top, tr_mean, {"fold": fi, "alpha": a35})
            add_v("KRR_PRESAGE_Knowledge_35_selfDO", with_do(p35), D_te_top, tr_mean, {"fold": fi, "alpha": a35})

        if K_f40_all is not None:
            K40 = K_f40_all[np.ix_(idx_order, idx_order)]
            k40_f = [{"k": (K40[np.ix_(itr, itr)], K40[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))} for itr, iva in inner_splits]
            a40 = select_single_alpha_mse(inner_splits, k40_f, D_tr_top, "k", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0))
            p40 = krr_fit_predict(K40[:n_tr, :n_tr], K40[n_tr:, :n_tr], D_tr_top, a40)
            add_v("KRR_PRESAGE_Full_40", p40, D_te_top, tr_mean, {"fold": fi, "alpha": a40})
            add_v("KRR_PRESAGE_Full_40_selfDO", with_do(p40), D_te_top, tr_mean, {"fold": fi, "alpha": a40})

            # Fixed 5-block CKG + 0.5/0.5 blend with Full 40 (matching confirmatory_presage.py)
            w_fix = dict(zip(CKG_PRESAGE_BLOCKS, CKG_PRESAGE_WEIGHTS))
            K_ckg_fix = combine_kernels(K_vi_full, w_fix)
            K_40c = 0.5 * K40 + 0.5 * K_ckg_fix
            k40c_f = []
            for (itr, iva), fk in zip(inner_splits, K_vi_folds):
                K_in_ckg_tr = sum(w_fix[b] * fk[b][0] for b in CKG_PRESAGE_BLOCKS) / sum(CKG_PRESAGE_WEIGHTS)
                K_in_ckg_va = sum(w_fix[b] * fk[b][1] for b in CKG_PRESAGE_BLOCKS) / sum(CKG_PRESAGE_WEIGHTS)
                k40c_f.append({"k": (0.5 * K40[np.ix_(itr, itr)] + 0.5 * K_in_ckg_tr, 0.5 * K40[np.ix_(iva, itr)] + 0.5 * K_in_ckg_va, np.ones(len(itr)), np.ones(len(iva)))})
            a40c = select_single_alpha_mse(inner_splits, k40c_f, D_tr_top, "k", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0))
            p40c = krr_fit_predict(K_40c[:n_tr, :n_tr], K_40c[n_tr:, :n_tr], D_tr_top, a40c)
            add_v("KRR_PRESAGE_Full_40_plus_CKG", p40c, D_te_top, tr_mean, {"fold": fi, "alpha": a40c})
            add_v("KRR_PRESAGE_Full_40_plus_CKG_selfDO", with_do(p40c), D_te_top, tr_mean, {"fold": fi, "alpha": a40c})

        print(f"  Fold {fi}/4 done in {time.time() - t_f:.1f}s | w7_cpx={w7['complex']} | w7w_cpx={w7w['complex']}", flush=True)

    # Compile summary and component-cluster inference
    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    has_cpx_arr = ~no_cpx_arr
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg_gp.gene_complexes, ckg_gp.complex_members)

    models_cat = {name: {k: np.concatenate(md[k]) for k in METRIC_KEYS} for name, md in v_metrics.items()}
    summary = {}
    for name, md in models_cat.items():
        summary[name] = {
            "all": {k: float(np.mean(md[k])) for k in METRIC_KEYS},
            "no_cpx": {k: float(np.mean(md[k][no_cpx_arr])) for k in METRIC_KEYS},
            "has_cpx": {k: float(np.mean(md[k][has_cpx_arr])) for k in METRIC_KEYS},
            "per_split": v_meta[name],
        }
        print(
            f"  {name:38s}: all={summary[name]['all']['r_sys']:.4f} "
            f"| has_cpx={summary[name]['has_cpx']['r_sys']:.4f} "
            f"| no_cpx={summary[name]['no_cpx']['r_sys']:.4f} "
            f"| top20={summary[name]['all']['top20_mse']:.4f}",
            flush=True,
        )

    def eval_contrast_list(specs: List[dict], apply_holm: bool = True) -> List[dict]:
        out = []
        raw_ps = []
        for sp in specs:
            ma, mb, mk = sp["model_a"], sp["model_b"], sp["metric"]
            if ma not in models_cat or mb not in models_cat:
                continue
            row = dict(sp)
            for sl_name, mask in (("all", np.ones(len(eval_genes_all), dtype=bool)), ("has_cpx", has_cpx_arr), ("no_cpx", no_cpx_arr)):
                va = models_cat[ma][mk][mask]
                vb = models_cat[mb][mk][mask]
                cl = [c for c, keep in zip(comp_ids, mask) if keep]
                b = paired_gene_bootstrap(va, vb, cl, n_boot=5000, seed=20261212)
                p = paired_gene_signflip_p(va, vb, cl, n_perm=10000, seed=20261212)
                row[sl_name] = {
                    "n": int(mask.sum()),
                    "n_clusters": len(set(cl)),
                    "delta": float(b["delta"]),
                    "ci_lo": float(b["ci_lo"]),
                    "ci_hi": float(b["ci_hi"]),
                    "p_signflip": float(p),
                }
            raw_ps.append(row["all"]["p_signflip"])
            out.append(row)
        if apply_holm and raw_ps:
            p_h = holm_bonferroni(raw_ps)
            for row, ph in zip(out, p_h):
                row["all"]["p_holm"] = float(ph)
        return out

    primary_results = eval_contrast_list(contract["primary_contrasts"], apply_holm=True)
    secondary_results = eval_contrast_list(contract["secondary_contrasts"], apply_holm=False)

    print("\n=== PRIMARY PROSPECTIVE CONTRASTS (P1-P8, component-cluster Holm across 8 tests) ===", flush=True)
    for r in primary_results:
        a = r["all"]
        hc = r["has_cpx"]
        nc = r["no_cpx"]
        print(
            f"  {r['id']}: {r['model_a']} vs {r['model_b']} -> "
            f"all={a['delta']:+.4f} [{a['ci_lo']:+.4f},{a['ci_hi']:+.4f}] (p_holm={a['p_holm']:.4f}) | "
            f"has_cpx={hc['delta']:+.4f} | no_cpx={nc['delta']:+.4f}",
            flush=True,
        )

    out_payload = {
        "contract_version": contract["contract_version"],
        "dataset": "orion_hek293t",
        "counts": {
            "n_obs": len(eval_genes_all),
            "n_unique_genes": len(set(eval_genes_all)),
            "n_clusters": len(set(comp_ids)),
            "n_has_cpx": int(has_cpx_arr.sum()),
            "n_no_cpx": int(no_cpx_arr.sum()),
        },
        "summary": summary,
        "primary_contrasts": primary_results,
        "secondary_contrasts": secondary_results,
        "elapsed_sec": time.time() - t0,
    }
    (OUT_DIR / "orion_prospective_hek293t.json").write_text(json.dumps(out_payload, indent=2))

    npz_out = {
        "eval_genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
        "component_ids": np.array(comp_ids, dtype=object),
    }
    for name, md in models_cat.items():
        for k in METRIC_KEYS:
            npz_out[f"{name}__{k}"] = md[k]
    np.savez_compressed(OUT_DIR / "orion_prospective_hek293t_per_pert.npz", **npz_out)

    pred_out = {
        "eval_genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "readout_genes_top": np.array(readout_top, dtype=object),
        "obs_delta": np.vstack(obs_all),
        "train_mean_delta": np.vstack(tr_mean_all),
    }
    for name, plist in v_preds.items():
        pred_out[f"pred__{name}"] = np.vstack(plist)
    np.savez_compressed(OUT_DIR / "orion_prospective_hek293t_predictions.npz", **pred_out)
    print(f"Done in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
