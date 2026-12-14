"""Evaluate official ArcInstitute/PIE retrained from scratch on matched single-screen splits.

Compares official PIE (Verma et al., 2026; trained from scratch strictly on each screen's
single-cell-line training perturbations with zero cross-cell-line or Orion exposure) against
matched kernel models trained on the IDENTICAL PIE preprocessed ``delta_p`` rows, identical
train/test genes, identical top-1,000 control-expressed genes, and matched training-median
on-target shift (+shift):
  - Constant train mean
  - Untyped GO KRR (+shift)
  - Complex | flat GO 2-block (+shift)
  - 7-block CKG-Pert (+shift)
  - PRESAGE KRR F40 (+shift)
  - PRESAGE F40 Tier-MKL (+shift)
  - PRESAGE F40 Tier-MKL + Complex Portal (+shift)
  - Official retrained PIE (raw and +shift)

Saves full-graph Complex Portal connected-component cluster inference to
``results/confirmatory/pie_matched_comparison.json`` and
``results/confirmatory/pie_matched_comparison_per_pert.npz``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.metrics import (
    evaluate_predictions,
    holm_bonferroni,
    mean_orth_pearson_rows,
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
    idf_cosine_kernel,
    krr_fit_predict,
    optimize_mkl_dm_orth,
    optimize_mkl_mse,
    predict_dm_orth,
    select_single_alpha_mse,
    version_invariant_kernel_loo,
)
from ckg_perturb.ontology import CKG_V1_BLOCKS, OWL_RO_5BLOCKS, OntologyCKG
from scripts.run_fusion_controls import _load_presage_kernels
from scripts.run_orion_prospective import EXPERIMENTAL_5_FILES, fit_block_vi_fold
from scripts.run_presage_reweight_controls import PRESAGE_TIERS, TIER_NAMES
from scripts.run_supplementary_controls import KNOWLEDGE_35_FILES

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys_orth", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")

CTX_META = {
    "k562": ("replogle_k562_essential", "2022", "20220531"),
    "rpe1": ("replogle_rpe1_essential", "2022", "20220531"),
    "hepg2": ("nadig_hepg2", "2023", "20231231"),
    "jurkat": ("nadig_jurkat", "2023", "20231231"),
}


def load_pie_predictions(parquet_path: Path, test_genes: List[str], readout_top: List[str]) -> np.ndarray:
    tbl = pq.read_table(parquet_path)
    meta_raw = json.loads(tbl.schema.metadata[b"pie"].decode("utf-8"))
    ds_name = next(iter(meta_raw["genes"].keys()))
    pred_genes = list(meta_raw["genes"][ds_name])
    g2j = {g: j for j, g in enumerate(pred_genes)}
    col_idx = [g2j[g] for g in readout_top]

    perts = tbl.column("perturbation").to_pylist()
    dp_col = tbl.column("delta_p_pred").to_pylist()
    p_map = {str(p): np.asarray(v, dtype=np.float64)[col_idx] for p, v in zip(perts, dp_col)}
    out = np.zeros((len(test_genes), len(readout_top)), dtype=np.float64)
    for i, g in enumerate(test_genes):
        if g not in p_map:
            raise KeyError(f"Missing PIE prediction for test perturbation {g}")
        out[i] = p_map[g]
    return out


def eval_context(
    ctx: str,
    prep_dir: Path,
    splits_root: Path,
    runs_root: Path,
    ckg_cache: Dict[str, OntologyCKG],
    split_mode: str = "train_plus_val",
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    t0 = time.time()
    ds_name, go_ver, gaf_cut = CTX_META[ctx]
    cache_key = f"{go_ver}_{gaf_cut}"
    if cache_key not in ckg_cache:
        omni_p = PATHS.omnipath if PATHS.omnipath.exists() else None
        if go_ver == "2022":
            go_p = PATHS.go_plus_2022
        elif go_ver == "2023":
            go_p = PATHS.go_plus_2023
        else:
            go_p = PATHS.go_plus_2025
        ckg_cache[cache_key] = OntologyCKG.load(go_p, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff=gaf_cut)
    ckg = ckg_cache[cache_key]

    meta = json.loads((prep_dir / "meta.json").read_text())
    ctx_id = int(meta["context_to_id"][ctx])
    genes_all = list(meta["genes"])
    id2p = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    ctx_ids = np.load(prep_dir / "ctx_ids.npy")
    pert_ids = np.load(prep_dir / "pert_ids.npy")
    ctrl_means = np.load(prep_dir / "ctrl_means.npy")
    delta_p = np.load(prep_dir / "delta_p.npy", mmap_mode="r")

    row_map = {id2p[int(pert_ids[r])]: r for r in np.where(ctx_ids == ctx_id)[0]}
    ctrl_vec = np.asarray(ctrl_means[ctx_id], dtype=np.float32)
    top_idx = np.argsort(ctrl_vec)[::-1][:1000]
    readout_top = [genes_all[i] for i in top_idx]

    # Exact splits used by official PIE training (train+val vs train-only kernel parity control)
    sp_dir = splits_root / ctx
    key = f"replogle.{ctx}"
    trn_g = json.loads((sp_dir / "train.json").read_text())[key]
    val_g = json.loads((sp_dir / "val.json").read_text())[key]
    te_g = json.loads((sp_dir / "test.json").read_text())[key]
    if split_mode == "train_only":
        tr_genes = sorted(set(trn_g))
    elif split_mode == "train_plus_val":
        tr_genes = sorted(set(trn_g) | set(val_g))
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")
    te_genes = list(te_g)
    assert not (set(tr_genes) & set(te_genes))

    tr_rows = [row_map[g] for g in tr_genes]
    te_rows = [row_map[g] for g in te_genes]
    D_tr_full = np.nan_to_num(np.asarray(delta_p[tr_rows], dtype=np.float32), nan=0.0)
    D_te_full = np.nan_to_num(np.asarray(delta_p[te_rows], dtype=np.float32), nan=0.0)
    D_tr_top = D_tr_full[:, top_idx].astype(np.float64)
    D_te_top = D_te_full[:, top_idx].astype(np.float64)
    tr_mean = D_tr_top.mean(axis=0)

    all_g = tr_genes + te_genes
    n_tr = len(tr_genes)
    tr_idx = np.arange(n_tr)

    irng = np.random.default_rng(20261212)
    iperm = irng.permutation(n_tr)
    ichunks = np.array_split(iperm, 3)
    inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ichunks]

    def with_do(p: np.ndarray) -> np.ndarray:
        return apply_self_knockdown_intervention(p, te_genes, readout_top, tr_genes, D_tr_top)

    tr_set = set(tr_genes)
    no_cpx = np.array(
        [not any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ())) for g in te_genes],
        dtype=bool,
    )
    has_cpx = ~no_cpx
    comp_ids = compute_complex_component_ids(te_genes, ckg.gene_complexes, ckg.complex_members)

    metrics_by_model: Dict[str, Dict[str, np.ndarray]] = {}
    summary: Dict[str, Dict] = {}

    def record(name: str, pred: np.ndarray) -> None:
        m = evaluate_predictions(pred, D_te_top, tr_mean)
        m["r_sys_orth"] = mean_orth_pearson_rows(pred, D_te_top, tr_mean)
        metrics_by_model[name] = m
        summary[name] = {
            "all": summarize_metrics(m),
            "has_cpx": summarize_metrics(m, has_cpx),
            "no_cpx": summarize_metrics(m, no_cpx),
        }

    # 1. Target-independent baselines: constant train mean and no-change (p = 0)
    record("train_mean", np.tile(tr_mean, (len(te_genes), 1)))
    record("no_change", np.zeros_like(D_te_top))

    # 2. Official retrained PIE (best_auprc checkpoint)
    pq_path = runs_root / f"matched_{ctx}" / "eval" / "test" / "predictions_best_auprc.parquet"
    p_pie = load_pie_predictions(pq_path, te_genes, readout_top)
    record("PIE_official_retrained", p_pie)
    record("PIE_official_retrained_selfDO", with_do(p_pie))

    # 3. Matched single-screen ontology kernels trained on IDENTICAL PIE train rows
    blks = ckg.extract_ckg_v1_blocks(all_g)
    X_ug, _ = build_feature_matrix(all_g, blks["untyped_go"], tr_idx, min_train_df=2, max_train_df=250)
    K_ug = idf_cosine_kernel(X_ug, tr_idx)
    ug_folds = []
    for itr, iva in inner_splits:
        Xin, _ = build_feature_matrix(all_g[:n_tr], blks["untyped_go"], itr, min_train_df=2, max_train_df=250)
        Kin = idf_cosine_kernel(Xin, itr)
        ug_folds.append({"u": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
    a_ug = select_single_alpha_mse(inner_splits, ug_folds, D_tr_top, "u")
    record("untyped_go_krr_selfDO", with_do(krr_fit_predict(K_ug[:n_tr, :n_tr], K_ug[n_tr:, :n_tr], D_tr_top, a_ug)))

    needed = list(CKG_V1_BLOCKS) + ["flat_non_cpx_goplus"]
    K_vi_full, K_vi_folds = fit_block_vi_fold(all_g, blks, needed, D_tr_full, inner_splits, use_vi=True)
    K_idf_full, K_idf_folds = fit_block_vi_fold(all_g, blks, ["complex", "flat_non_cpx_goplus"], D_tr_full, inner_splits, use_vi=False)

    w2_idf, a2_idf = optimize_mkl_mse(inner_splits, K_idf_folds, D_tr_top, ["complex", "flat_non_cpx_goplus"])
    K2_idf = combine_kernels(K_idf_full, w2_idf)
    record("cpx_vs_rest_2block_idf_selfDO", with_do(krr_fit_predict(K2_idf[:n_tr, :n_tr], K2_idf[n_tr:, :n_tr], D_tr_top, a2_idf)))

    w2, a2 = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, ["complex", "flat_non_cpx_goplus"])
    K2 = combine_kernels(K_vi_full, w2)
    record("cpx_vs_rest_2block_vi_selfDO", with_do(krr_fit_predict(K2[:n_tr, :n_tr], K2[n_tr:, :n_tr], D_tr_top, a2)))

    w7, a7 = optimize_mkl_mse(inner_splits, K_vi_folds, D_tr_top, list(CKG_V1_BLOCKS))
    K7 = combine_kernels(K_vi_full, w7)
    record("ckg_pert", with_do(krr_fit_predict(K7[:n_tr, :n_tr], K7[n_tr:, :n_tr], D_tr_top, a7)))

    # 4. Matched PRESAGE F40, F40 Tier-MKL, and F40 Tier-MKL + Complex Portal (IDF core + VI extension)
    K_f40 = _load_presage_kernels(all_g, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)
    f40_folds = [{"k": (K_f40[np.ix_(itr, itr)], K_f40[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))} for itr, iva in inner_splits]
    a_f40 = select_single_alpha_mse(inner_splits, f40_folds, D_tr_top, "k")
    record("KRR_PRESAGE_Full_40_selfDO", with_do(krr_fit_predict(K_f40[:n_tr, :n_tr], K_f40[n_tr:, :n_tr], D_tr_top, a_f40)))

    Kt_full = {t: _load_presage_kernels(all_g, fl) for t, fl in PRESAGE_TIERS.items()}
    Kt_full["complex"] = K_vi_full["complex"]
    Kt_full["complex_idf"] = K_idf_full["complex"]
    Kt_full["flat_non_cpx"] = K_vi_full["flat_non_cpx_goplus"]
    tier_folds = []
    for k_i, (itr, iva) in enumerate(inner_splits):
        ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
        fk = {t: (Kt_full[t][np.ix_(itr, itr)], Kt_full[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
        fk["complex"] = K_vi_folds[k_i]["complex"]
        fk["complex_idf"] = K_idf_folds[k_i]["complex"]
        fk["flat_non_cpx"] = K_vi_folds[k_i]["flat_non_cpx_goplus"]
        tier_folds.append(fk)

    wt, at = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES)
    Kt = combine_kernels(Kt_full, wt)
    record("KRR_PRESAGE_F40_TierMKL_selfDO", with_do(krr_fit_predict(Kt[:n_tr, :n_tr], Kt[n_tr:, :n_tr], D_tr_top, at)))

    wtc, atc = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES + ["complex"])
    Ktc = combine_kernels(Kt_full, wtc)
    record("KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", with_do(krr_fit_predict(Ktc[:n_tr, :n_tr], Ktc[n_tr:, :n_tr], D_tr_top, atc)))

    wtci, atci = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, TIER_NAMES + ["complex_idf"])
    Ktci = combine_kernels(Kt_full, wtci)
    record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", with_do(krr_fit_predict(Ktci[:n_tr, :n_tr], Ktci[n_tr:, :n_tr], D_tr_top, atci)))

    # 5. OWL-RO 5-block + DM-OrthMKL (standalone OWL-Orth & multi-source Tier-MKL + OWL-Orth, parallel-locked to MSE baselines)
    owl_blks = ckg.extract_owl_ro_blocks(all_g)
    K_owl_full, K_owl_folds = fit_block_vi_fold(all_g, owl_blks, list(OWL_RO_5BLOCKS), D_tr_full, inner_splits, use_vi=False)
    w_om, a_om = optimize_mkl_mse(inner_splits, K_owl_folds, D_tr_top, list(OWL_RO_5BLOCKS))
    K_om = combine_kernels(K_owl_full, w_om)
    p_om = krr_fit_predict(K_om[:n_tr, :n_tr], K_om[n_tr:, :n_tr], D_tr_top, a_om)
    record("owl_ro_5blk_mse_selfDO", with_do(p_om))
    fit_od = optimize_mkl_dm_orth(inner_splits, K_owl_folds, D_tr_top, list(OWL_RO_5BLOCKS))
    record("owl_ro_5blk_dmorth_selfDO", with_do(predict_dm_orth(K_owl_full, n_tr, D_tr_top, fit_od, pred_mse_base=p_om)))

    Kt_full["owl_cpx_br"] = K_owl_full["owl_go_cpx_bridged"]
    for k_i in range(len(inner_splits)):
        tier_folds[k_i]["owl_cpx_br"] = K_owl_folds[k_i]["owl_go_cpx_bridged"]
    w_tco, a_tco = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"])
    K_tco = combine_kernels(Kt_full, w_tco)
    p_tco = krr_fit_predict(K_tco[:n_tr, :n_tr], K_tco[n_tr:, :n_tr], D_tr_top, a_tco)
    record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", with_do(p_tco))
    fit_tmco = optimize_mkl_dm_orth(
        inner_splits, tier_folds, D_tr_top, list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"], init_block=TIER_NAMES[0]
    )
    record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", with_do(predict_dm_orth(Kt_full, n_tr, D_tr_top, fit_tmco, pred_mse_base=p_tco)))

    # Paired contrasts against official retrained PIE (+shift) under BOTH r_sys and r_sys_orth
    contrast_defs = [
        ("2blk_vs_PIE", "cpx_vs_rest_2block_vi_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys"),
        ("2blk_vs_PIE_hasCPX", "cpx_vs_rest_2block_vi_selfDO", "PIE_official_retrained_selfDO", "has_cpx", "r_sys"),
        ("2blk_vs_PIE_noCPX", "cpx_vs_rest_2block_vi_selfDO", "PIE_official_retrained_selfDO", "no_cpx", "r_sys"),
        ("TierMKLCpx_vs_PIE", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys"),
        ("TierMKLCpx_vs_PIE_raw", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "PIE_official_retrained", "all", "r_sys"),
        ("TierMKLCpx_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "all", "r_sys"),
        ("2blkIDF_vs_PIE", "cpx_vs_rest_2block_idf_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys"),
        ("TierMKLCpxIDF_vs_PIE", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys"),
        ("TierMKLCpxIDF_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "all", "r_sys"),
        ("2blkIDF_vs_PIE_orth", "cpx_vs_rest_2block_idf_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys_orth"),
        ("TierMKLCpxIDF_vs_PIE_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys_orth"),
        ("TierMKLCpxIDF_vs_TierMKL_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "all", "r_sys_orth"),
        ("CKGOrth_vs_PIE_orth", "owl_ro_5blk_dmorth_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys_orth"),
        ("CKGOrth_vs_2blkIDF_orth", "owl_ro_5blk_dmorth_selfDO", "cpx_vs_rest_2block_idf_selfDO", "all", "r_sys_orth"),
        ("TierMKL_CKGOrth_vs_PIE_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_retrained_selfDO", "all", "r_sys_orth"),
        ("TierMKL_CKGOrth_vs_TierMKL_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "all", "r_sys_orth"),
        ("TierMKL_CKGOrth_vs_TierMKLCpxIDF_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "all", "r_sys_orth"),
    ]
    contrasts = {}
    for idx, (cid, ma, mb, st, mkey) in enumerate(contrast_defs):
        va = metrics_by_model[ma][mkey]
        vb = metrics_by_model[mb][mkey]
        mask = has_cpx if st == "has_cpx" else (no_cpx if st == "no_cpx" else np.ones(len(va), dtype=bool))
        a_s, b_s = va[mask], vb[mask]
        c_s = [comp_ids[i] for i in range(len(comp_ids)) if mask[i]]
        b_res = paired_gene_bootstrap(a_s, b_s, c_s, n_boot=5000, seed=20261400 + idx)
        p_raw = paired_gene_signflip_p(a_s, b_s, c_s, n_perm=10000, seed=20261500 + idx)
        contrasts[cid] = {
            "model_a": ma,
            "model_b": mb,
            "stratum": st,
            "metric": mkey,
            "n_obs": int(mask.sum()),
            "n_clusters": len(set(c_s)),
            "delta": float(b_res["delta"]),
            "ci_lo": float(b_res["ci_lo"]),
            "ci_hi": float(b_res["ci_hi"]),
            "p_raw": float(p_raw),
        }

    npz_out: Dict[str, np.ndarray] = {
        f"{ctx}__genes": np.array(te_genes, dtype=object),
        f"{ctx}__no_cpx_mask": no_cpx,
        f"{ctx}__has_cpx_mask": has_cpx,
        f"{ctx}__component_ids": np.array(comp_ids, dtype=object),
    }
    for mname, mdict in metrics_by_model.items():
        for mk in METRIC_KEYS:
            npz_out[f"{ctx}__{mname}__{mk}"] = mdict[mk]

    print(
        f"  [{ctx:6s}] n_tr={n_tr} n_te={len(te_genes)} (has_cpx={int(has_cpx.sum())}) | "
        f"PIE={summary['PIE_official_retrained']['all']['r_sys']:.4f} (+shift {summary['PIE_official_retrained_selfDO']['all']['r_sys']:.4f}) | "
        f"2blk={summary['cpx_vs_rest_2block_vi_selfDO']['all']['r_sys']:.4f} | "
        f"TierMKL={summary['KRR_PRESAGE_F40_TierMKL_selfDO']['all']['r_sys']:.4f} | "
        f"TierMKL+Cpx={summary['KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO']['all']['r_sys']:.4f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "dataset": ds_name,
        "pie_context": ctx,
        "n_train_val": n_tr,
        "n_test": len(te_genes),
        "n_has_cpx": int(has_cpx.sum()),
        "n_no_cpx": int(no_cpx.sum()),
        "n_clusters": len(set(comp_ids)),
        "summary": summary,
        "contrasts": contrasts,
    }, npz_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prep-dir",
        type=Path,
        default=Path(os.environ.get("PIE_PREP_DIR", str(PATHS.data_root / "pie_replogle_nadig_essential" / "preprocessed"))),
    )
    ap.add_argument("--splits-root", type=Path, default=PKG_DIR / "manifests" / "splits" / "pie_single_screen")
    ap.add_argument("--runs-root", type=Path, default=PATHS.results_dir / "pie_runs_matched")
    ap.add_argument("--contexts", nargs="+", default=["k562", "rpe1", "hepg2", "jurkat"])
    ap.add_argument("--split-mode", choices=("train_plus_val", "train_only"), default="train_plus_val")
    args = ap.parse_args()

    ckg_cache: Dict[str, OntologyCKG] = {}
    all_res: Dict[str, Dict] = {}
    all_npz: Dict[str, np.ndarray] = {}
    for ctx in args.contexts:
        res, npz = eval_context(ctx, args.prep_dir, args.splits_root, args.runs_root, ckg_cache, split_mode=args.split_mode)
        all_res[ctx] = res
        all_npz.update(npz)

    # Across-screen Holm-Bonferroni per contrast key
    all_cids = list(next(iter(all_res.values()))["contrasts"].keys())
    for cid in all_cids:
        ctxs = [c for c in args.contexts if cid in all_res[c]["contrasts"]]
        adj = holm_bonferroni([all_res[c]["contrasts"][cid]["p_raw"] for c in ctxs])
        for c, ph in zip(ctxs, adj):
            all_res[c]["contrasts"][cid]["p_holm"] = float(ph)

    suffix = "_trainonly" if args.split_mode == "train_only" else ""
    out_json = OUT_DIR / f"pie_matched_comparison{suffix}.json"
    out_npz = OUT_DIR / f"pie_matched_comparison{suffix}_per_pert.npz"
    out_json.write_text(
        json.dumps(
            {"pie_package": "arc-pie (Verma et al., 2026)", "split_mode": args.split_mode, "contexts": all_res},
            indent=2,
        )
    )
    np.savez_compressed(out_npz, **all_npz)
    print(f"Saved {out_json} and {out_npz}", flush=True)


if __name__ == "__main__":
    main()
