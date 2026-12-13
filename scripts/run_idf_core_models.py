"""Unified IDF-only core kernel models and saved predictions across all non-HCT116 screens.

Evaluates the single unified core model family (IDF-weighted ontology blocks without
residual-agreement pruning) alongside matched residual-weighted extensions on the exact
same outer folds, readouts, and nested 3-fold inner-CV hyperparameter selection used in
the confirmatory and Orion HEK293T benchmarks:

  Standalone ontology models (matching run_confirmatory_ckg.py / run_orion_prospective.py):
    - no_change (p = 0; target-independent baseline)
    - untyped_go_krr[_selfDO]
    - flat_concat_idf[_selfDO]
    - complex_only_idf[_selfDO]
    - cpx_vs_rest_2block_idf[_selfDO]         [unified core standalone two-block model]
    - ckg_pert_idf[_selfDO]                   [IDF-only seven-block model]

  PRESAGE Tier-MKL models (matching run_presage_reweight_controls.py):
    - KRR_PRESAGE_F40_plus_MSigDBGO_selfDO
    - KRR_PRESAGE_F40_TierMKL[_selfDO]
    - KRR_PRESAGE_F40_TierMKL_plus_Cpx[_selfDO]     [residual-weighted Complex Portal]
    - KRR_PRESAGE_F40_TierMKL_plus_CpxIDF[_selfDO]  [unified core IDF Complex Portal]
    - KRR_PRESAGE_F40_TierMKL_plus_CpxGOIDF[_selfDO]
    - KRR_PRESAGE_F40_plus_2blkIDF_selfDO           [0.5 F40 + 0.5 IDF two-block]

Writes separate output files `ckg_idf_core_<dataset>.{json,_per_pert.npz,_predictions.npz}`
without modifying any prior confirmatory or registered prospective result files.
"""
from __future__ import annotations

import argparse
import gc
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
from ckg_perturb.datasets import load_replogle_gwps_cpx_ood_folds
from ckg_perturb.metrics import (
    evaluate_predictions,
    mean_orth_pearson_rows,
    summarize_metrics,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    idf_cosine_kernel,
    krr_fit_predict,
    make_component_grouped_inner_splits,
    optimize_mkl_mse,
    select_single_alpha_mse,
    version_invariant_kernel_loo,
)
from ckg_perturb.ontology import CKG_V1_BLOCKS, OntologyCKG
from scripts.run_fusion_controls import _eval_blended_krr, _load_presage_kernels, load_dataset_and_ckg
from scripts.run_orion_prospective import EXPERIMENTAL_5_FILES, load_orion_hek293t
from scripts.run_presage_reweight_controls import MSIGDB_GO_8, PRESAGE_TIERS, TIER_NAMES
from scripts.run_supplementary_controls import KNOWLEDGE_35_FILES

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys_orth", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def _fit_block(
    all_g: List[str],
    feat_dict: Dict[str, Dict[str, float]],
    fit_idx: np.ndarray,
    D_fit: Optional[np.ndarray],
    use_vi: bool,
) -> np.ndarray:
    X, _ = build_feature_matrix(all_g, feat_dict, fit_idx, min_train_df=2, max_train_df=250)
    if X.shape[1] == 0:
        return np.zeros((len(all_g), len(all_g)), dtype=np.float64)
    if use_vi:
        assert D_fit is not None
        _, w = version_invariant_kernel_loo(X[fit_idx], D_fit, power=1.0, with_idf=True)
        return apply_weighted_kernel(X, w)
    return idf_cosine_kernel(X, fit_idx)


def _build_block_family(
    all_g: List[str],
    n_tr: int,
    blks: Dict[str, Dict[str, Dict[str, float]]],
    block_names: List[str],
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    D_tr_vi: Optional[np.ndarray],
    use_vi: bool,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    tr_idx = np.arange(n_tr)
    K_full = {b: _fit_block(all_g, blks[b], tr_idx, D_tr_vi, use_vi=use_vi) for b in block_names}
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for itr, iva in inner_splits:
        ones_tr = np.ones(len(itr), dtype=np.float64)
        ones_va = np.ones(len(iva), dtype=np.float64)
        fk: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        D_in = D_tr_vi[itr] if (use_vi and D_tr_vi is not None) else None
        for b in block_names:
            Kb = _fit_block(all_g[:n_tr], blks[b], itr, D_in, use_vi=use_vi)
            fk[b] = (Kb[np.ix_(itr, itr)], Kb[np.ix_(iva, itr)], ones_tr, ones_va)
        fold_Ks.append(fk)
    return K_full, fold_Ks


def run_screen(
    dataset: str,
    orion_dir: Optional[Path] = None,
    only_fold: Optional[int] = None,
    merge_only: bool = False,
) -> Dict:
    t0 = time.time()
    print(f"\n=== IDF CORE MODELS + PREDICTIONS on {dataset} (fold={only_fold}, merge={merge_only}) ===", flush=True)
    is_orion = dataset == "orion_hek293t"
    is_ood = dataset == "replogle_k562_gwps_cpx_ood"
    cache_dir = OUT_DIR / f"idf_core_cache_{dataset}"

    if is_orion:
        assert orion_dir is not None
        pert_genes, readout_top, D_full, D_top, _ = load_orion_hek293t(orion_dir)
        omni = PATHS.omnipath if PATHS.omnipath.exists() else None
        ckg = OntologyCKG.load(
            PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True
        )
        rng = np.random.default_rng(20261212)
        perm = rng.permutation(len(pert_genes))
        fold_bins = [np.sort(c) for c in np.array_split(perm, 5)]
        all_u_genes = list(pert_genes)
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        blks_u = ckg.extract_ckg_v1_blocks(all_u_genes) if not merge_only else {}
        fold_specs = []
        for fi in range(5):
            te_i = fold_bins[fi]
            tr_i = np.setdiff1d(np.arange(len(pert_genes)), te_i)
            fold_specs.append({
                "fold_i": fi,
                "train_genes": [pert_genes[i] for i in tr_i],
                "eval_genes": [pert_genes[i] for i in te_i],
                "top_readouts": readout_top,
                "D_train_top": D_top[tr_i],
                "D_eval_top": D_top[te_i],
                "D_train_vi": D_full[tr_i],
                "untouched": True,
                "inner_seed": 20261212 + fi,
            })
    elif is_ood:
        omni = PATHS.omnipath if PATHS.omnipath.exists() else None
        ckg = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True)
        folds = load_replogle_gwps_cpx_ood_folds(ckg, strong_only=True, allow_test=True, seed=20261208)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        blks_u = ckg.extract_ckg_v1_blocks(all_u_genes) if not merge_only else {}
        fold_specs = []
        for fi, fl in enumerate(folds):
            fold_specs.append({
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "D_train_vi": fl.D_train_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            })
    else:
        folds, ckg = load_dataset_and_ckg(dataset)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        blks_u = ckg.extract_ckg_v1_blocks(all_u_genes) if not merge_only else {}
        fold_specs = []
        for fi, fl in enumerate(folds):
            fold_specs.append({
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "D_train_vi": fl.D_train_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            })

    has_presage = (not is_ood) and (not merge_only)
    K_f40_u = _load_presage_kernels(all_u_genes, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if has_presage else None
    K_msig8_u = _load_presage_kernels(all_u_genes, MSIGDB_GO_8) if has_presage else None
    K_tiers_u = {t: _load_presage_kernels(all_u_genes, fl) for t, fl in PRESAGE_TIERS.items()} if has_presage else {}

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    v_preds: Dict[str, List[np.ndarray]] = {}
    v_meta: Dict[str, List[dict]] = {}
    obs_all: List[np.ndarray] = []
    mu_all: List[np.ndarray] = []
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    in_cp_all: List[bool] = []
    no_cpx_all: List[bool] = []
    untouched_all: List[bool] = []

    if merge_only:
        for fs in fold_specs:
            fi = fs["fold_i"]
            zf = np.load(cache_dir / f"fold_{fi}.npz", allow_pickle=True)
            jm = json.loads((cache_dir / f"fold_{fi}_meta.json").read_text())
            eval_genes_all.extend([str(g) for g in zf["genes"]])
            fold_ids_all.extend(zf["fold_ids"].astype(int).tolist())
            in_cp_all.extend(zf["in_cp_mask"].astype(bool).tolist())
            no_cpx_all.extend(zf["no_cpx_mask"].astype(bool).tolist())
            untouched_all.extend(zf["untouched_mask"].astype(bool).tolist())
            obs_all.append(zf["obs_delta"])
            mu_all.append(zf["train_mean_delta"])
            for v, mlist in jm.items():
                v_metrics.setdefault(v, {mk: [] for mk in METRIC_KEYS})
                for mk in METRIC_KEYS:
                    v_metrics[v][mk].append(zf[f"{v}__{mk}"])
                v_preds.setdefault(v, []).append(zf[f"pred__{v}"])
                v_meta.setdefault(v, []).extend(mlist)
        run_specs = []
    else:
        run_specs = [fs for fs in fold_specs if only_fold is None or fs["fold_i"] == only_fold]

    for fs in run_specs:
        t_f = time.time()
        fi = fs["fold_i"]
        tr_g = fs["train_genes"]
        ev_g = fs["eval_genes"]
        all_g = tr_g + ev_g
        idx_u = np.array([u2i[g] for g in all_g], dtype=np.int64)
        n_tr = len(tr_g)
        tr_idx = np.arange(n_tr)
        va_idx = np.arange(n_tr, len(all_g))
        Y_tr_top = fs["D_train_top"]
        Y_ev_top = fs["D_eval_top"]
        D_tr_vi = fs["D_train_vi"]
        tr_mean = Y_tr_top.mean(axis=0)
        top_readouts = fs["top_readouts"]

        obs_all.append(Y_ev_top.astype(np.float16))
        mu_all.append(np.broadcast_to(tr_mean[None, :], Y_ev_top.shape).astype(np.float32))

        tr_set = set(tr_g)
        for g in ev_g:
            in_cp_all.append(bool(ckg.gene_complexes.get(g)))
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            untouched_all.append(fs["untouched"])
        eval_genes_all.extend(ev_g)
        fold_ids_all.extend([fi] * len(ev_g))

        # Exact inner splits matching run_confirmatory_ckg / run_orion_prospective (standalone)
        if is_ood:
            inner_standalone, _ = make_component_grouped_inner_splits(
                tr_g, ckg.gene_complexes, ckg.complex_members, n_splits=3, seed=fs["inner_seed"]
            )
            inner_tier = inner_standalone
        elif is_orion:
            irng = np.random.default_rng(fs["inner_seed"])
            iperm = irng.permutation(n_tr)
            ibins = np.array_split(iperm, 3)
            inner_standalone = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ibins]
            inner_tier = [(np.concatenate([ibins[j] for j in range(3) if j != k]), ibins[k]) for k in range(3)]
        else:
            irng_s = np.random.default_rng(fs["inner_seed"])
            iperm_s = irng_s.permutation(n_tr)
            inner_standalone = [
                (np.concatenate([iperm_s[j::3] for j in range(3) if j != k]), iperm_s[k::3])
                for k in range(3)
            ]
            irng_t = np.random.default_rng(fs["inner_seed"])
            iperm_t = irng_t.permutation(n_tr)
            ibins_t = np.array_split(iperm_t, 3)
            inner_tier = [(np.concatenate([ibins_t[j] for j in range(3) if j != k]), ibins_t[k]) for k in range(3)]

        def with_do(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, ev_g, top_readouts, tr_g, Y_tr_top)

        def record(name: str, pred: np.ndarray, meta: dict) -> None:
            m = evaluate_predictions(pred, Y_ev_top, tr_mean)
            m["r_sys_orth"] = mean_orth_pearson_rows(pred, Y_ev_top, tr_mean)
            v_metrics.setdefault(name, {mk: [] for mk in METRIC_KEYS})
            for mk in METRIC_KEYS:
                v_metrics[name][mk].append(m[mk])
            v_preds.setdefault(name, []).append(pred.astype(np.float16))
            v_meta.setdefault(name, []).append(meta)

        # 0. Target-independent baselines: train_mean and no_change (p = 0)
        record("train_mean", np.tile(tr_mean, (len(ev_g), 1)), {"fold": fi})
        record("no_change", np.zeros_like(Y_ev_top), {"fold": fi})

        # 1. Standalone IDF-only ontology block family
        needed_idf = list(CKG_V1_BLOCKS) + ["untyped_go", "flat_concat_goplus", "flat_non_cpx_goplus"]
        blks_g = {b: {g: blks_u[b][g] for g in all_g} for b in needed_idf}
        K_idf_full, K_idf_folds = _build_block_family(
            all_g, n_tr, blks_g, needed_idf, inner_standalone, D_tr_vi=None, use_vi=False
        )

        # Untyped GO KRR
        a_ug = select_single_alpha_mse(inner_standalone, K_idf_folds, Y_tr_top, "untyped_go")
        p_ug = krr_fit_predict(K_idf_full["untyped_go"][:n_tr, :n_tr], K_idf_full["untyped_go"][n_tr:, :n_tr], Y_tr_top, a_ug)
        record("untyped_go_krr", p_ug, {"fold": fi, "alpha": a_ug})
        record("untyped_go_krr_selfDO", with_do(p_ug), {"fold": fi, "alpha": a_ug})

        # Flat concat (IDF-only)
        a_fl = select_single_alpha_mse(inner_standalone, K_idf_folds, Y_tr_top, "flat_concat_goplus")
        p_fl = krr_fit_predict(
            K_idf_full["flat_concat_goplus"][:n_tr, :n_tr],
            K_idf_full["flat_concat_goplus"][n_tr:, :n_tr],
            Y_tr_top,
            a_fl,
        )
        record("flat_concat_idf", p_fl, {"fold": fi, "alpha": a_fl})
        record("flat_concat_idf_selfDO", with_do(p_fl), {"fold": fi, "alpha": a_fl})

        # Complex-only (IDF-only)
        a_cpx = select_single_alpha_mse(inner_standalone, K_idf_folds, Y_tr_top, "complex")
        p_cpx = krr_fit_predict(K_idf_full["complex"][:n_tr, :n_tr], K_idf_full["complex"][n_tr:, :n_tr], Y_tr_top, a_cpx)
        record("complex_only_idf", p_cpx, {"fold": fi, "alpha": a_cpx})
        record("complex_only_idf_selfDO", with_do(p_cpx), {"fold": fi, "alpha": a_cpx})

        # Unified core two-block Complex | flat GO (IDF-only)
        w_2b, a_2b = optimize_mkl_mse(inner_standalone, K_idf_folds, Y_tr_top, ["complex", "flat_non_cpx_goplus"])
        K_2b = combine_kernels(K_idf_full, w_2b)
        p_2b = krr_fit_predict(K_2b[:n_tr, :n_tr], K_2b[n_tr:, :n_tr], Y_tr_top, a_2b)
        record("cpx_vs_rest_2block_idf", p_2b, {"fold": fi, "w": w_2b, "alpha": a_2b})
        record("cpx_vs_rest_2block_idf_selfDO", with_do(p_2b), {"fold": fi, "w": w_2b, "alpha": a_2b})

        # Seven-block ontology kernel (IDF-only)
        w_7b, a_7b = optimize_mkl_mse(inner_standalone, K_idf_folds, Y_tr_top, list(CKG_V1_BLOCKS))
        K_7b = combine_kernels(K_idf_full, w_7b)
        p_7b = krr_fit_predict(K_7b[:n_tr, :n_tr], K_7b[n_tr:, :n_tr], Y_tr_top, a_7b)
        record("ckg_pert_idf", p_7b, {"fold": fi, "w": w_7b, "alpha": a_7b})
        record("ckg_pert_idf_selfDO", with_do(p_7b), {"fold": fi, "w": w_7b, "alpha": a_7b})

        del K_2b, K_7b

        # 2. PRESAGE Tier-MKL & IDF Complex Portal fusion (matching run_presage_reweight_controls.py)
        if has_presage:
            assert K_f40_u is not None and K_msig8_u is not None
            K_f40 = K_f40_u[np.ix_(idx_u, idx_u)]
            K_msig8 = K_msig8_u[np.ix_(idx_u, idx_u)]

            # 0.5 F40 + 0.5 MSigDB GO (zero new sources)
            p_mg, a_mg = _eval_blended_krr(
                K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_tier, lambda _idx, _D: K_msig8
            )
            record("KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", with_do(p_mg), {"fold": fi, "alpha": a_mg})

            # 0.5 F40 + 0.5 * 0.5*(K_cpx_idf + K_go_idf) (H6 analogue on all screens)
            def _fit_2blk_idf(fit_idx: np.ndarray, _D: np.ndarray) -> np.ndarray:
                kc = _fit_block(all_g, blks_g["complex"], fit_idx, None, use_vi=False)
                kg = _fit_block(all_g, blks_g["flat_non_cpx_goplus"], fit_idx, None, use_vi=False)
                return 0.5 * (kc + kg)

            p_f2i, a_f2i = _eval_blended_krr(K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_tier, _fit_2blk_idf)
            record("KRR_PRESAGE_F40_plus_2blkIDF_selfDO", with_do(p_f2i), {"fold": fi, "alpha": a_f2i})

            # Tier-MKL blocks (6 PRESAGE tiers + VI complex + IDF complex + IDF flat non-cpx)
            K_full_t: Dict[str, np.ndarray] = {t: K_tiers_u[t][np.ix_(idx_u, idx_u)] for t in TIER_NAMES}
            K_full_t["complex_vi"] = _fit_block(all_g, blks_g["complex"], tr_idx, D_tr_vi, use_vi=True)
            K_full_t["complex_idf"] = K_idf_full["complex"]
            K_full_t["flat_non_cpx_idf"] = K_idf_full["flat_non_cpx_goplus"]

            tier_folds: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
            for itr, iva in inner_tier:
                ones_tr = np.ones(len(itr), dtype=np.float64)
                ones_va = np.ones(len(iva), dtype=np.float64)
                fk: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
                for t in TIER_NAMES:
                    Kt = K_full_t[t]
                    fk[t] = (Kt[np.ix_(itr, itr)], Kt[np.ix_(iva, itr)], ones_tr, ones_va)
                Kc_vi = _fit_block(all_g[:n_tr], blks_g["complex"], itr, D_tr_vi[itr], use_vi=True)
                Kc_idf = _fit_block(all_g[:n_tr], blks_g["complex"], itr, None, use_vi=False)
                Kg_idf = _fit_block(all_g[:n_tr], blks_g["flat_non_cpx_goplus"], itr, None, use_vi=False)
                fk["complex_vi"] = (Kc_vi[np.ix_(itr, itr)], Kc_vi[np.ix_(iva, itr)], ones_tr, ones_va)
                fk["complex_idf"] = (Kc_idf[np.ix_(itr, itr)], Kc_idf[np.ix_(iva, itr)], ones_tr, ones_va)
                fk["flat_non_cpx_idf"] = (Kg_idf[np.ix_(itr, itr)], Kg_idf[np.ix_(iva, itr)], ones_tr, ones_va)
                tier_folds.append(fk)

            # Tier-MKL (6 PRESAGE tiers only)
            wt, at = optimize_mkl_mse(inner_tier, tier_folds, Y_tr_top, TIER_NAMES)
            Kt = combine_kernels(K_full_t, wt)
            pt = krr_fit_predict(Kt[:n_tr, :n_tr], Kt[n_tr:, :n_tr], Y_tr_top, at)
            record("KRR_PRESAGE_F40_TierMKL", pt, {"fold": fi, "w": wt, "alpha": at})
            record("KRR_PRESAGE_F40_TierMKL_selfDO", with_do(pt), {"fold": fi, "w": wt, "alpha": at})

            # Tier-MKL + VI Complex Portal (reproduces run_presage_reweight_controls.py + saves preds)
            wtc_vi, atc_vi = optimize_mkl_mse(inner_tier, tier_folds, Y_tr_top, TIER_NAMES + ["complex_vi"])
            Ktc_vi = combine_kernels(K_full_t, wtc_vi)
            ptc_vi = krr_fit_predict(Ktc_vi[:n_tr, :n_tr], Ktc_vi[n_tr:, :n_tr], Y_tr_top, atc_vi)
            record("KRR_PRESAGE_F40_TierMKL_plus_Cpx", ptc_vi, {"fold": fi, "w": wtc_vi, "alpha": atc_vi})
            record("KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", with_do(ptc_vi), {"fold": fi, "w": wtc_vi, "alpha": atc_vi})

            # Tier-MKL + IDF Complex Portal (UNIFIED CORE FUSION MODEL!)
            wtc_idf, atc_idf = optimize_mkl_mse(inner_tier, tier_folds, Y_tr_top, TIER_NAMES + ["complex_idf"])
            Ktc_idf = combine_kernels(K_full_t, wtc_idf)
            ptc_idf = krr_fit_predict(Ktc_idf[:n_tr, :n_tr], Ktc_idf[n_tr:, :n_tr], Y_tr_top, atc_idf)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF", ptc_idf, {"fold": fi, "w": wtc_idf, "alpha": atc_idf})
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", with_do(ptc_idf), {"fold": fi, "w": wtc_idf, "alpha": atc_idf})

            # Tier-MKL + IDF Complex | flat GO
            wtcg_idf, atcg_idf = optimize_mkl_mse(
                inner_tier, tier_folds, Y_tr_top, TIER_NAMES + ["complex_idf", "flat_non_cpx_idf"]
            )
            Ktcg_idf = combine_kernels(K_full_t, wtcg_idf)
            ptcg_idf = krr_fit_predict(Ktcg_idf[:n_tr, :n_tr], Ktcg_idf[n_tr:, :n_tr], Y_tr_top, atcg_idf)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxGOIDF", ptcg_idf, {"fold": fi, "w": wtcg_idf, "alpha": atcg_idf})
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxGOIDF_selfDO", with_do(ptcg_idf), {"fold": fi, "w": wtcg_idf, "alpha": atcg_idf})

            del K_full_t, tier_folds, Kt, Ktc_vi, Ktc_idf, Ktcg_idf

        del K_idf_full, K_idf_folds
        gc.collect()
        print(
            f"  [{dataset} f{fi}] done ({time.time() - t_f:.1f}s) | "
            f"no_change={v_metrics['no_change']['r_sys'][-1].mean():.4f} | "
            f"2blk_idf={v_metrics['cpx_vs_rest_2block_idf_selfDO']['r_sys'][-1].mean():.4f} "
            f"(orth={v_metrics['cpx_vs_rest_2block_idf_selfDO']['r_sys_orth'][-1].mean():.4f})",
            flush=True,
        )

    if only_fold is not None and not merge_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fold_payload: Dict[str, np.ndarray] = {
            "genes": np.array(eval_genes_all, dtype=object),
            "fold_ids": np.array(fold_ids_all, dtype=np.int32),
            "in_cp_mask": np.array(in_cp_all, dtype=bool),
            "no_cpx_mask": np.array(no_cpx_all, dtype=bool),
            "untouched_mask": np.array(untouched_all, dtype=bool),
            "obs_delta": np.vstack(obs_all),
            "train_mean_delta": np.vstack(mu_all),
        }
        for v, md in v_metrics.items():
            for mk in METRIC_KEYS:
                fold_payload[f"{v}__{mk}"] = np.concatenate(md[mk])
            fold_payload[f"pred__{v}"] = np.vstack(v_preds[v])
        np.savez_compressed(cache_dir / f"fold_{only_fold}.npz", **fold_payload)
        (cache_dir / f"fold_{only_fold}_meta.json").write_text(json.dumps(v_meta, indent=2))
        print(f"Cached fold {only_fold} to {cache_dir} ({time.time() - t0:.1f}s)", flush=True)
        return {"dataset": dataset, "fold": only_fold, "cached": True}

    in_cp_arr = np.array(in_cp_all, dtype=bool)
    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    has_cpx_arr = ~no_cpx_arr
    untouched_arr = np.array(untouched_all, dtype=bool)
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg.gene_complexes, ckg.complex_members)

    summary: Dict[str, Dict] = {}
    npz_metrics: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "in_cp_mask": in_cp_arr,
        "no_cpx_mask": no_cpx_arr,
        "untouched_mask": untouched_arr,
        "comp_ids": np.array(comp_ids, dtype=object),
    }
    npz_preds: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "in_cp_mask": in_cp_arr,
        "no_cpx_mask": no_cpx_arr,
        "untouched_mask": untouched_arr,
        "obs_delta": np.vstack(obs_all),
        "train_mean_delta": np.vstack(mu_all),
    }
    for v, md in v_metrics.items():
        cat = {mk: np.concatenate(md[mk]) for mk in METRIC_KEYS}
        for mk, arr in cat.items():
            npz_metrics[f"{v}__{mk}"] = arr
        npz_preds[f"pred__{v}"] = np.vstack(v_preds[v])
        summary[v] = {
            "all": summarize_metrics(cat),
            "untouched_all": summarize_metrics(cat, untouched_arr),
            "in_cp": summarize_metrics(cat, in_cp_arr) if in_cp_arr.any() else {},
            "out_cp": summarize_metrics(cat, ~in_cp_arr) if (~in_cp_arr).any() else {},
            "has_cpx": summarize_metrics(cat, has_cpx_arr) if has_cpx_arr.any() else {},
            "no_cpx": summarize_metrics(cat, no_cpx_arr) if no_cpx_arr.any() else {},
            "untouched_in_cp": summarize_metrics(cat, untouched_arr & in_cp_arr) if (untouched_arr & in_cp_arr).any() else {},
            "untouched_out_cp": summarize_metrics(cat, untouched_arr & (~in_cp_arr)) if (untouched_arr & (~in_cp_arr)).any() else {},
            "fold_meta": v_meta[v],
        }

    out_npz = OUT_DIR / f"ckg_idf_core_{dataset}_per_pert.npz"
    out_pred = OUT_DIR / f"ckg_idf_core_{dataset}_predictions.npz"
    out_json = OUT_DIR / f"ckg_idf_core_{dataset}.json"
    np.savez_compressed(out_npz, **npz_metrics)
    np.savez_compressed(out_pred, **npz_preds)
    rep = {
        "dataset": dataset,
        "n_obs": len(eval_genes_all),
        "n_untouched": int(untouched_arr.sum()),
        "n_in_cp": int(in_cp_arr.sum()),
        "n_has_cpx": int(has_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
    }
    out_json.write_text(json.dumps(rep, indent=2))
    print(f"Saved {out_json}, {out_npz}, and {out_pred} ({time.time() - t0:.1f}s)", flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "replogle_k562_essential",
            "replogle_rpe1_essential",
            "nadig_hepg2",
            "nadig_jurkat",
            "replogle_k562_gwps",
            "replogle_k562_gwps_cpx_ood",
            "orion_hek293t",
        ],
    )
    ap.add_argument(
        "--orion-dir",
        type=Path,
        default=Path(os.environ.get("CKG_ORION_DIR", "/mnt/data/u/hohndor/ckg_perturb/data/orion/preprocessed")),
    )
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    for ds in args.datasets:
        run_screen(
            ds,
            orion_dir=args.orion_dir if ds == "orion_hek293t" else None,
            only_fold=args.fold,
            merge_only=args.merge,
        )


if __name__ == "__main__":
    main()
