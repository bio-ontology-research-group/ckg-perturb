"""Comprehensive ArcInstitute/PIE evaluation: 3-seed stability, 4,000-step convergence,
and official released multi-context (PIE_replogle_wdataset) & cross-dataset (PIE_replogle_xdataset)
checkpoints vs matched single-screen ontology/multi-source kernels.

Covers three evaluation protocols on identical PIE preprocessed delta_p top-1,000 readouts:
  1. Single-screen 85% train-only splits (k562, rpe1, hepg2, jurkat):
     - Single-screen retrained PIE across 3 seeds (42, 43, 44; 2,000 steps, best_auprc + last)
     - 4,000-step convergence check (seed 42, best_auprc + last)
     - Matched single-screen kernels (pre-June-2022 Replogle / pre-2024 Nadig GO/GAF):
       Train mean + shift, No-change, OWL-RO, OWL-Orth, STRING v12 KRR, PRESAGE F40,
       Tier-MKL, Tier-MKL+CpxIDF, Tier-MKL+OWL-RO, Tier-MKL+OWL-Orth
  2. Official released PIE_replogle_wdataset checkpoints (4 multi-context models trained by Arc
     Institute on the other 3 cell lines) evaluated on canonical unseen_ctx_pert splits
     (430 K562, 470 RPE1, 386 HepG2, 461 Jurkat; zero test-gene overlap with training),
     compared against single-screen kernels trained strictly on the disjoint remaining
     perturbations of each target cell line.
  3. Official released PIE_replogle_xdataset checkpoint (1 cross-dataset model trained by Arc
     Institute on Tahoe+Jiang+ARC VCC 25+Orion with zero Replogle labels) evaluated on
     canonical replogle_xdataset/test_unseen.json (741 K562, 856 RPE1, 763 HepG2, 813 Jurkat)
     and on the zero-leakage intersection with our single-screen test splits, compared against
     single-screen kernels trained strictly on the disjoint target-cell-line perturbations.

Saves:
  - results/confirmatory/pie_comprehensive_comparison.json
  - results/confirmatory/pie_comprehensive_comparison_per_pert.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    combine_kernels,
    compute_complex_component_ids,
    krr_fit_predict,
    optimize_mkl_dm_orth,
    optimize_mkl_mse,
    predict_dm_orth,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import OWL_RO_5BLOCKS, OntologyCKG
from scripts.eval_pie_matched import CTX_META, load_pie_predictions
from scripts.run_endpoint_audit import top_k_de_sign_acc
from scripts.run_fusion_controls import _load_presage_kernels
from scripts.run_orion_prospective import EXPERIMENTAL_5_FILES
from scripts.run_owl_dmorth_confirmatory import _build_idf_family
from scripts.run_presage_reweight_controls import PRESAGE_TIERS, TIER_NAMES
from scripts.run_r7_audits import mean_orth_pearson_rows_masked
from scripts.run_supplementary_controls import KNOWLEDGE_35_FILES
from scripts.run_zo1_single_screen import build_string_v12_cosine_kernel, load_string_v12_expdb

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = (
    "r_delta",
    "r_sys",
    "r_sys_orth",
    "r_sys_orth_offtarget",
    "r_sys20",
    "l2",
    "centroid_acc",
    "retrieval",
    "top20_mse",
    "top20_sign_acc",
)
CONTEXTS = ("k562", "rpe1", "hepg2", "jurkat")


def _load_ckg(ctx: str, ckg_cache: Dict[str, OntologyCKG]) -> OntologyCKG:
    _, go_ver, gaf_cut = CTX_META[ctx]
    key = f"{go_ver}_{gaf_cut}"
    if key not in ckg_cache:
        omni_p = PATHS.omnipath if PATHS.omnipath.exists() else None
        go_p = PATHS.go_plus_2022 if go_ver == "2022" else PATHS.go_plus_2023
        ckg_cache[key] = OntologyCKG.load(
            go_p, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff=gaf_cut, include_ldefs=True
        )
    return ckg_cache[key]


def _read_pie_csv_metrics(csv_path: Path, ctx: Optional[str] = None) -> Dict[str, float]:
    if not csv_path.exists():
        return {}
    out: Dict[str, float] = {}
    with open(csv_path, "r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    target_row = None
    if ctx is not None:
        for r in rows:
            if r.get("context") == ctx:
                target_row = r
                break
    if target_row is None and rows:
        target_row = rows[-1]
    if target_row:
        for k, v in target_row.items():
            if k in ("context", "n_rows"):
                continue
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def load_pie_predictions_ctx(
    parquet_path: Path, ctx: str, test_genes: List[str], readout_top: List[str]
) -> np.ndarray:
    """Load PIE predictions filtered to a specific context (for multi-context parquets)."""
    tbl = pq.read_table(parquet_path)
    meta_raw = json.loads(tbl.schema.metadata[b"pie"].decode("utf-8"))
    ds_name = next(iter(meta_raw["genes"].keys()))
    pred_genes = list(meta_raw["genes"][ds_name])
    g2j = {g: j for j, g in enumerate(pred_genes)}
    col_idx = [g2j[g] for g in readout_top]

    ctxs = tbl.column("context").to_pylist() if "context" in tbl.column_names else [ctx] * tbl.num_rows
    perts = tbl.column("perturbation").to_pylist()
    dp_col = tbl.column("delta_p_pred").to_pylist()
    p_map: Dict[str, np.ndarray] = {}
    for c, p, v in zip(ctxs, perts, dp_col):
        if str(c) == ctx:
            p_map[str(p)] = np.asarray(v, dtype=np.float64)[col_idx]
    out = np.zeros((len(test_genes), len(readout_top)), dtype=np.float64)
    for i, g in enumerate(test_genes):
        if g not in p_map:
            raise KeyError(f"Missing PIE prediction for ctx={ctx}, gene={g} in {parquet_path}")
        out[i] = p_map[g]
    return out


def _fit_single_screen_kernels(
    tr_genes: List[str],
    te_genes: List[str],
    readout_top: List[str],
    D_tr_top: np.ndarray,
    ckg: OntologyCKG,
    adj_str: Optional[Dict[str, Dict[str, float]]],
    inner_seed: int = 20261212,
    apply_shift: bool = True,
) -> Dict[str, np.ndarray]:
    """Fit our ontology, STRING v12, and multi-source Tier-MKL kernels."""
    all_g = tr_genes + te_genes
    n_tr = len(tr_genes)
    irng = np.random.default_rng(inner_seed)
    iperm = irng.permutation(n_tr)
    ichunks = np.array_split(iperm, 3)
    inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ichunks]
    tr_mean = D_tr_top.mean(axis=0)

    def with_do(p: np.ndarray) -> np.ndarray:
        if not apply_shift:
            return p.copy()
        return apply_self_knockdown_intervention(p, te_genes, readout_top, tr_genes, D_tr_top)

    preds: Dict[str, np.ndarray] = {}
    mu_mat = np.tile(tr_mean, (len(te_genes), 1))
    preds["train_mean"] = mu_mat.copy()
    preds["train_mean_selfDO"] = with_do(mu_mat.copy())
    preds["no_change"] = np.zeros_like(mu_mat)

    owl_blks = ckg.extract_owl_ro_blocks(all_g)
    K_owl_full, K_owl_folds = _build_idf_family(all_g, n_tr, owl_blks, list(OWL_RO_5BLOCKS), inner_splits)

    w_om, a_om = optimize_mkl_mse(inner_splits, K_owl_folds, D_tr_top, list(OWL_RO_5BLOCKS))
    K_om = combine_kernels(K_owl_full, w_om)
    p_om = krr_fit_predict(K_om[:n_tr, :n_tr], K_om[n_tr:, :n_tr], D_tr_top, a_om)
    preds["owl_ro_5blk_mse_selfDO"] = with_do(p_om)

    fit_od = optimize_mkl_dm_orth(inner_splits, K_owl_folds, D_tr_top, list(OWL_RO_5BLOCKS), fit_mse_alpha=False)
    preds["owl_ro_5blk_dmorth_selfDO"] = with_do(predict_dm_orth(K_owl_full, n_tr, D_tr_top, fit_od, pred_mse_base=p_om))

    if adj_str is not None:
        K_str = build_string_v12_cosine_kernel(all_g, adj_str, top_m=32)
        fk_s = [
            {"s": (K_str[np.ix_(itr, itr)], K_str[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
            for itr, iva in inner_splits
        ]
        a_s = select_single_alpha_mse(inner_splits, fk_s, D_tr_top, "s")
        preds["string_v12_expdb_krr_selfDO"] = with_do(
            krr_fit_predict(K_str[:n_tr, :n_tr], K_str[n_tr:, :n_tr], D_tr_top, a_s)
        )

    K_f40 = _load_presage_kernels(all_g, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)
    fk_f40 = [
        {"k": (K_f40[np.ix_(itr, itr)], K_f40[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
        for itr, iva in inner_splits
    ]
    a_f40 = select_single_alpha_mse(inner_splits, fk_f40, D_tr_top, "k")
    preds["KRR_PRESAGE_Full_40_selfDO"] = with_do(
        krr_fit_predict(K_f40[:n_tr, :n_tr], K_f40[n_tr:, :n_tr], D_tr_top, a_f40)
    )

    Kt_full = {t: _load_presage_kernels(all_g, fl) for t, fl in PRESAGE_TIERS.items()}
    Kt_full["complex_idf"] = K_owl_full["complex"]
    Kt_full["owl_cpx_br"] = K_owl_full["owl_go_cpx_bridged"]
    tier_folds = []
    for k_i, (itr, iva) in enumerate(inner_splits):
        ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
        fk = {t: (Kt_full[t][np.ix_(itr, itr)], Kt_full[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
        fk["complex_idf"] = K_owl_folds[k_i]["complex"]
        fk["owl_cpx_br"] = K_owl_folds[k_i]["owl_go_cpx_bridged"]
        tier_folds.append(fk)

    w_tm, a_tm = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, list(TIER_NAMES))
    K_tm = combine_kernels(Kt_full, w_tm)
    preds["KRR_PRESAGE_F40_TierMKL_selfDO"] = with_do(
        krr_fit_predict(K_tm[:n_tr, :n_tr], K_tm[n_tr:, :n_tr], D_tr_top, a_tm)
    )

    w_tc, a_tc = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, list(TIER_NAMES) + ["complex_idf"])
    K_tc = combine_kernels(Kt_full, w_tc)
    preds["KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"] = with_do(
        krr_fit_predict(K_tc[:n_tr, :n_tr], K_tc[n_tr:, :n_tr], D_tr_top, a_tc)
    )

    w_tco, a_tco = optimize_mkl_mse(inner_splits, tier_folds, D_tr_top, list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"])
    K_tco = combine_kernels(Kt_full, w_tco)
    p_tco = krr_fit_predict(K_tco[:n_tr, :n_tr], K_tco[n_tr:, :n_tr], D_tr_top, a_tco)
    preds["KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO"] = with_do(p_tco)

    fit_to = optimize_mkl_dm_orth(
        inner_splits,
        tier_folds,
        D_tr_top,
        list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"],
        init_block=TIER_NAMES[0],
        fit_mse_alpha=False,
    )
    preds["KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"] = with_do(
        predict_dm_orth(Kt_full, n_tr, D_tr_top, fit_to, pred_mse_base=p_tco)
    )
    return preds


def _score_suite(
    preds: Dict[str, np.ndarray],
    D_te_top: np.ndarray,
    tr_mean: np.ndarray,
    te_genes: List[str],
    readout_top: List[str],
    ckg: OntologyCKG,
    tr_genes: List[str],
    contrasts: List[Tuple[str, str, str, str]],
    seed_base: int = 20261215,
) -> Tuple[Dict, Dict[str, Dict[str, np.ndarray]], List[str]]:
    r2i = {g: i for i, g in enumerate(readout_top)}
    self_col = np.array([r2i.get(g, -1) for g in te_genes], dtype=np.int32)
    mu_mat = np.tile(tr_mean, (len(te_genes), 1))
    tr_set = set(tr_genes)
    no_cpx = np.array(
        [not any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ())) for g in te_genes],
        dtype=bool,
    )
    comp_ids = compute_complex_component_ids(te_genes, ckg.gene_complexes, ckg.complex_members)

    metrics_by_model: Dict[str, Dict[str, np.ndarray]] = {}
    summary: Dict[str, Dict] = {}
    for name, pred in preds.items():
        m = evaluate_predictions(pred, D_te_top, tr_mean)
        m["r_sys_orth"] = mean_orth_pearson_rows(pred, D_te_top, tr_mean)
        m["r_sys_orth_offtarget"] = mean_orth_pearson_rows_masked(pred, D_te_top, mu_mat, self_col)
        m["top20_sign_acc"] = top_k_de_sign_acc(pred, D_te_top, k=20)
        metrics_by_model[name] = m
        summary[name] = {
            "all": summarize_metrics(m),
            "has_cpx": summarize_metrics(m, ~no_cpx) if (~no_cpx).any() else {},
            "no_cpx": summarize_metrics(m, no_cpx) if no_cpx.any() else {},
        }

    contrast_out: Dict[str, Dict] = {}
    raw_ps = []
    c_names = []
    for idx, (cid, ma, mb, mk) in enumerate(contrasts):
        if ma not in metrics_by_model or mb not in metrics_by_model:
            continue
        va, vb = metrics_by_model[ma][mk], metrics_by_model[mb][mk]
        b = paired_gene_bootstrap(va, vb, comp_ids, n_boot=5000, seed=seed_base + idx)
        p = paired_gene_signflip_p(va, vb, comp_ids, n_perm=10000, seed=seed_base + 1000 + idx)
        extra = {}
        if mk == "r_sys_orth":
            va_o, vb_o = metrics_by_model[ma]["r_sys_orth_offtarget"], metrics_by_model[mb]["r_sys_orth_offtarget"]
            bo = paired_gene_bootstrap(va_o, vb_o, comp_ids, n_boot=5000, seed=seed_base + 2000 + idx)
            po = paired_gene_signflip_p(va_o, vb_o, comp_ids, n_perm=10000, seed=seed_base + 3000 + idx)
            extra = {
                "offtarget_delta": float(bo["delta"]),
                "offtarget_ci_lo": float(bo["ci_lo"]),
                "offtarget_ci_hi": float(bo["ci_hi"]),
                "offtarget_p_raw": float(po),
            }
        contrast_out[cid] = {
            "model_a": ma,
            "model_b": mb,
            "metric": mk,
            "n_obs": len(va),
            "n_clusters": len(set(comp_ids)),
            "delta": float(b["delta"]),
            "ci_lo": float(b["ci_lo"]),
            "ci_hi": float(b["ci_hi"]),
            "p_raw": float(p),
            **extra,
        }
        raw_ps.append(float(p))
        c_names.append(cid)
    if raw_ps:
        for cid, ph in zip(c_names, holm_bonferroni(raw_ps)):
            contrast_out[cid]["p_holm"] = float(ph)

    return {"summary": summary, "contrasts": contrast_out, "n_test": len(te_genes), "n_train_kernel": len(tr_genes), "n_clusters": len(set(comp_ids)), "n_in_readout": int((self_col >= 0).sum())}, metrics_by_model, comp_ids


def main() -> None:
    pie_work = Path(os.environ.get("PIE_WORK_DIR", str(PATHS.external_dir / "pie_work")))
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prep-dir",
        type=Path,
        default=pie_work
        / "data/hf/datasets/arcinstitute/PIE_replogle_nadig_essential/d4b7b6bbe7ea4fb0ad38cbdec9c4fe7dd223437f/preprocessed",
    )
    ap.add_argument("--splits-root", type=Path, default=pie_work / "splits")
    ap.add_argument("--runs-root", type=Path, default=pie_work / "runs_matched")
    ap.add_argument("--official-root", type=Path, default=pie_work / "official_ckpts")
    ap.add_argument("--ckpt-steps-json", type=Path, default=pie_work / "pie_ckpt_steps.json")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    t0 = time.time()
    meta = json.loads((args.prep_dir / "meta.json").read_text())
    genes_all = list(meta["genes"])
    id2p = {int(v): str(k) for k, v in meta["pert_to_id"].items()}
    ctx_ids = np.load(args.prep_dir / "ctx_ids.npy")
    pert_ids = np.load(args.prep_dir / "pert_ids.npy")
    ctrl_means = np.load(args.prep_dir / "ctrl_means.npy")
    delta_p = np.load(args.prep_dir / "delta_p.npy", mmap_mode="r")

    all_pert_universe = set(id2p.values())
    s_info = PATHS.data_root / "string_v12" / "9606.protein.info.v12.0.txt.gz"
    s_links = PATHS.data_root / "string_v12" / "9606.protein.links.detailed.v12.0.txt.gz"
    adj_str = load_string_v12_expdb(s_info, s_links, all_pert_universe, min_score=0.7) if (s_info.exists() and s_links.exists()) else None

    ckpt_steps = json.loads(args.ckpt_steps_json.read_text()) if args.ckpt_steps_json.exists() else {}
    ckg_cache: Dict[str, OntologyCKG] = {}
    npz_out: Dict[str, np.ndarray] = {}

    single_screen_3seed: Dict[str, Dict] = {}
    official_wdataset: Dict[str, Dict] = {}
    official_xdataset: Dict[str, Dict] = {}
    official_xdataset_matched_overlap: Dict[str, Dict] = {}

    for ctx in CONTEXTS:
        print(f"\n=== Comprehensive PIE evaluation: {ctx} ===", flush=True)
        ckg = _load_ckg(ctx, ckg_cache)
        ctx_id = int(meta["context_to_id"][ctx])
        row_map = {id2p[int(pert_ids[r])]: r for r in np.where(ctx_ids == ctx_id)[0]}
        ctrl_vec = np.asarray(ctrl_means[ctx_id], dtype=np.float32)
        top_idx = np.argsort(ctrl_vec)[::-1][:1000]
        readout_top = [genes_all[i] for i in top_idx]

        def get_D_top(glist: List[str]) -> np.ndarray:
            rows = [row_map[g] for g in glist]
            return np.nan_to_num(np.asarray(delta_p[rows], dtype=np.float32)[:, top_idx], nan=0.0).astype(np.float64)

        # ------------------------------------------------------------------
        # 1. Single-screen 85% train-only splits: 3 seeds (42, 43, 44) + 4,000 steps
        # ------------------------------------------------------------------
        sp_dir = args.splits_root / ctx
        key = f"replogle.{ctx}"
        tr_genes = sorted(set(json.loads((sp_dir / "train.json").read_text())[key]))
        te_genes = list(json.loads((sp_dir / "test.json").read_text())[key])
        assert not (set(tr_genes) & set(te_genes))
        D_tr_top = get_D_top(tr_genes)
        D_te_top = get_D_top(te_genes)
        tr_mean = D_tr_top.mean(axis=0)

        def with_do_ss(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, te_genes, readout_top, tr_genes, D_tr_top)

        preds_ss = _fit_single_screen_kernels(tr_genes, te_genes, readout_top, D_tr_top, ckg, adj_str)

        seed_tags = [
            ("s42", f"matched_{ctx}", "best_auprc"),
            ("s43", f"matched_{ctx}_s43", "best_auprc"),
            ("s44", f"matched_{ctx}_s44", "best_auprc"),
            ("4k_best", f"matched_{ctx}_4k", "best_auprc"),
            ("4k_last", f"matched_{ctx}_4k", "last"),
        ]
        seed3_preds_raw: List[np.ndarray] = []
        seed3_preds_do: List[np.ndarray] = []
        native_pie_csv: Dict[str, Dict] = {}
        for label, run_name, ck_name in seed_tags:
            pq_p = args.runs_root / run_name / "eval" / "test" / f"predictions_{ck_name}.parquet"
            csv_p = args.runs_root / run_name / "eval" / "test" / f"metrics_{ck_name}.csv"
            if not pq_p.exists():
                print(f"  [WARN] Missing {pq_p}", flush=True)
                continue
            p_raw = load_pie_predictions(pq_p, te_genes, readout_top)
            p_do = with_do_ss(p_raw)
            preds_ss[f"PIE_{label}"] = p_raw
            preds_ss[f"PIE_{label}_selfDO"] = p_do
            native_pie_csv[label] = _read_pie_csv_metrics(csv_p, ctx)
            if label in ("s42", "s43", "s44"):
                seed3_preds_raw.append(p_raw)
                seed3_preds_do.append(p_do)
        if len(seed3_preds_raw) == 3:
            preds_ss["PIE_3seed_ens"] = sum(seed3_preds_raw) / 3.0
            preds_ss["PIE_3seed_ens_selfDO"] = with_do_ss(preds_ss["PIE_3seed_ens"])

        ss_contrasts = [
            ("TierOWLOrth_vs_PIE_s42", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_s42_selfDO", "r_sys_orth"),
            ("TierOWLOrth_vs_PIE_s43", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_s43_selfDO", "r_sys_orth"),
            ("TierOWLOrth_vs_PIE_s44", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_s44_selfDO", "r_sys_orth"),
            ("TierOWLOrth_vs_PIE_3seed_ens", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_3seed_ens_selfDO", "r_sys_orth"),
            ("TierOWLOrth_vs_PIE_4k_best", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_4k_best_selfDO", "r_sys_orth"),
            ("TierOWLOrth_vs_PIE_4k_last", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_4k_last_selfDO", "r_sys_orth"),
            ("OWLRO_vs_PIE_3seed_ens", "owl_ro_5blk_mse_selfDO", "PIE_3seed_ens_selfDO", "r_sys_orth"),
            ("PIE_4k_best_vs_s42", "PIE_4k_best_selfDO", "PIE_s42_selfDO", "r_sys_orth"),
        ]
        ss_res, ss_m, ss_cids = _score_suite(preds_ss, D_te_top, tr_mean, te_genes, readout_top, ckg, tr_genes, ss_contrasts)

        # Compute exact 3-seed mean +/- SD across seeds 42, 43, 44
        seed3_agg: Dict[str, Dict[str, Dict[str, float]]] = {}
        for suffix in ("", "_selfDO"):
            lbls = [f"PIE_{s}{suffix}" for s in ("s42", "s43", "s44") if f"PIE_{s}{suffix}" in ss_res["summary"]]
            if len(lbls) == 3:
                agg_m = {}
                for mk in ("r_sys_orth", "r_sys_orth_offtarget", "r_sys", "top20_mse", "retrieval"):
                    vals = [float(ss_res["summary"][lb]["all"][mk]) for lb in lbls]
                    agg_m[mk] = {
                        "mean": float(np.mean(vals)),
                        "sd": float(np.std(vals, ddof=1)),
                        "min": float(np.min(vals)),
                        "max": float(np.max(vals)),
                        "per_seed": vals,
                    }
                seed3_agg[f"PIE_3seed{suffix}"] = agg_m

        ss_res["seed3_mean_sd"] = seed3_agg
        ss_res["native_pie_metrics"] = native_pie_csv
        ss_res["ckpt_steps"] = {k: v for k, v in ckpt_steps.items() if ctx in k}
        single_screen_3seed[ctx] = ss_res
        npz_out[f"ss_{ctx}__genes"] = np.array(te_genes, dtype=object)
        npz_out[f"ss_{ctx}__comp_ids"] = np.array(ss_cids, dtype=object)
        for mname, md in ss_m.items():
            for mk in ("r_sys_orth", "r_sys_orth_offtarget", "r_sys", "top20_mse", "retrieval"):
                npz_out[f"ss_{ctx}__{mname}__{mk}"] = md[mk].astype(np.float32)

        # ------------------------------------------------------------------
        # 2. Official released PIE_replogle_wdataset (unseen_ctx_pert)
        # ------------------------------------------------------------------
        wds_split = args.official_root / "PIE_splits" / "replogle_wdataset" / "unseen_ctx_pert" / ctx / "test.json"
        wds_tr_split = args.official_root / "PIE_splits" / "replogle_wdataset" / "unseen_ctx_pert" / ctx / "train.json"
        wds_pq = args.official_root / "PIE_replogle_wdataset" / ctx / "eval" / "unseen_ctx_pert" / "predictions_best_auprc.parquet"
        wds_csv = args.official_root / "PIE_replogle_wdataset" / ctx / "eval" / "unseen_ctx_pert" / "metrics_best_auprc.csv"
        if wds_split.exists() and wds_pq.exists():
            te_w = [g for g in json.loads(wds_split.read_text())[key] if g in row_map]
            tr_w = sorted(g for g in row_map.keys() if g not in set(te_w))
            D_tr_w = get_D_top(tr_w)
            D_te_w = get_D_top(te_w)
            tr_mean_w = D_tr_w.mean(axis=0)
            preds_w = _fit_single_screen_kernels(tr_w, te_w, readout_top, D_tr_w, ckg, adj_str)
            p_w_raw = load_pie_predictions_ctx(wds_pq, ctx, te_w, readout_top)
            preds_w["PIE_official_wdataset_raw"] = p_w_raw
            preds_w["PIE_official_wdataset_selfDO"] = apply_self_knockdown_intervention(
                p_w_raw, te_w, readout_top, tr_w, D_tr_w
            )

            # Like-for-like cross-screen kernels trained STRICTLY on the other 3 cell lines' train.json
            # (zero target-cell-line perturbations and zero test-gene exposure in any cell line)
            n_xctx_tr = 0
            if wds_tr_split.exists():
                wds_tr_dict = json.loads(wds_tr_split.read_text())
                other_row_maps: Dict[str, Dict[str, int]] = {}
                for octx in CONTEXTS:
                    if octx == ctx:
                        continue
                    ocid = int(meta["context_to_id"][octx])
                    other_row_maps[octx] = {id2p[int(pert_ids[r])]: r for r in np.where(ctx_ids == ocid)[0]}
                gene_vecs: Dict[str, List[np.ndarray]] = {}
                for okey, oglist in wds_tr_dict.items():
                    octx = okey.split(".")[-1]
                    if octx == ctx or octx not in other_row_maps:
                        continue
                    omap = other_row_maps[octx]
                    for g in oglist:
                        if g in omap:
                            v = np.nan_to_num(
                                np.asarray(delta_p[omap[g]], dtype=np.float32)[top_idx], nan=0.0
                            ).astype(np.float64)
                            gene_vecs.setdefault(g, []).append(v)
                xctx_tr_genes = sorted(gene_vecs.keys())
                assert not (set(xctx_tr_genes) & set(te_w)), "Leakage between wdataset train and test!"
                n_xctx_tr = len(xctx_tr_genes)
                D_xctx_tr = np.vstack([np.mean(gene_vecs[g], axis=0) for g in xctx_tr_genes])
                preds_xctx_raw = _fit_single_screen_kernels(
                    xctx_tr_genes, te_w, readout_top, D_xctx_tr, ckg, adj_str, apply_shift=False
                )
                for src_k, dst_k in (
                    ("train_mean", "xctx_train_mean_raw"),
                    ("string_v12_expdb_krr_selfDO", "xctx_string_v12_krr_raw"),
                    ("owl_ro_5blk_mse_selfDO", "xctx_owl_ro_mse_raw"),
                    ("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "xctx_tier_cpxidf_raw"),
                    ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "xctx_tier_cpxowl_dmorth_raw"),
                ):
                    if src_k in preds_xctx_raw:
                        preds_w[dst_k] = preds_xctx_raw[src_k]
                        preds_w[dst_k.replace("_raw", "_xshift")] = apply_self_knockdown_intervention(
                            preds_xctx_raw[src_k], te_w, readout_top, xctx_tr_genes, D_xctx_tr
                        )

            w_contrasts = [
                ("TierOWLOrth_vs_PIE_wds_raw", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("TierOWLOrth_vs_PIE_wds_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_wdataset_selfDO", "r_sys_orth"),
                ("OWLRO_vs_PIE_wds_raw", "owl_ro_5blk_mse_selfDO", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("OWLRO_vs_PIE_wds_selfDO", "owl_ro_5blk_mse_selfDO", "PIE_official_wdataset_selfDO", "r_sys_orth"),
                ("STRING_vs_PIE_wds_raw", "string_v12_expdb_krr_selfDO", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("xctx_TierOWLOrth_raw_vs_PIE_wds_raw", "xctx_tier_cpxowl_dmorth_raw", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("xctx_TierCpxIDF_raw_vs_PIE_wds_raw", "xctx_tier_cpxidf_raw", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("xctx_OWLRO_raw_vs_PIE_wds_raw", "xctx_owl_ro_mse_raw", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("xctx_STRING_raw_vs_PIE_wds_raw", "xctx_string_v12_krr_raw", "PIE_official_wdataset_raw", "r_sys_orth"),
                ("xctx_TierOWLOrth_xshift_vs_PIE_wds_raw", "xctx_tier_cpxowl_dmorth_xshift", "PIE_official_wdataset_raw", "r_sys_orth"),
            ]
            w_res, w_m, w_cids = _score_suite(preds_w, D_te_w, tr_mean_w, te_w, readout_top, ckg, tr_w, w_contrasts, seed_base=20262000)
            w_res["n_xctx_train_genes"] = n_xctx_tr
            w_res["native_pie_metrics"] = _read_pie_csv_metrics(wds_csv, ctx)
            w_res["protocol_note"] = (
                "Official ArcInstitute/PIE_replogle_wdataset checkpoint trained on the OTHER 3 cell lines "
                "(zero target-cell-line labels, zero test-gene overlap); compared BOTH against strictly like-for-like "
                "zero-target-line cross-screen kernels (xctx_*, fitted solely on the same other-3-lines train.json) "
                "and against in-context single-screen kernels trained on disjoint remaining target-line perturbations."
            )
            official_wdataset[ctx] = w_res
            npz_out[f"wds_{ctx}__genes"] = np.array(te_w, dtype=object)
            npz_out[f"wds_{ctx}__comp_ids"] = np.array(w_cids, dtype=object)
            for mname, md in w_m.items():
                for mk in ("r_sys_orth", "r_sys_orth_offtarget", "r_sys", "top20_mse", "retrieval"):
                    npz_out[f"wds_{ctx}__{mname}__{mk}"] = md[mk].astype(np.float32)

        # ------------------------------------------------------------------
        # 3. Official released PIE_replogle_xdataset (test_unseen)
        # ------------------------------------------------------------------
        xds_split = args.official_root / "PIE_splits" / "replogle_xdataset" / "test_unseen.json"
        xds_pq = args.official_root / "PIE_replogle_xdataset" / "eval" / "test_unseen" / "predictions_best_auprc.parquet"
        xds_csv = args.official_root / "PIE_replogle_xdataset" / "eval" / "test_unseen" / "metrics_best_auprc.csv"
        if xds_split.exists() and xds_pq.exists():
            te_x = [g for g in json.loads(xds_split.read_text())[key] if g in row_map]
            tr_x = sorted(g for g in row_map.keys() if g not in set(te_x))
            D_tr_x = get_D_top(tr_x)
            D_te_x = get_D_top(te_x)
            tr_mean_x = D_tr_x.mean(axis=0)
            preds_x = _fit_single_screen_kernels(tr_x, te_x, readout_top, D_tr_x, ckg, adj_str)
            p_x_raw = load_pie_predictions_ctx(xds_pq, ctx, te_x, readout_top)
            preds_x["PIE_official_xdataset_raw"] = p_x_raw
            preds_x["PIE_official_xdataset_selfDO"] = apply_self_knockdown_intervention(
                p_x_raw, te_x, readout_top, tr_x, D_tr_x
            )
            x_contrasts = [
                ("TierOWLOrth_vs_PIE_xds_raw", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_xdataset_raw", "r_sys_orth"),
                ("TierOWLOrth_vs_PIE_xds_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_xdataset_selfDO", "r_sys_orth"),
                ("OWLRO_vs_PIE_xds_raw", "owl_ro_5blk_mse_selfDO", "PIE_official_xdataset_raw", "r_sys_orth"),
                ("OWLRO_vs_PIE_xds_selfDO", "owl_ro_5blk_mse_selfDO", "PIE_official_xdataset_selfDO", "r_sys_orth"),
                ("STRING_vs_PIE_xds_raw", "string_v12_expdb_krr_selfDO", "PIE_official_xdataset_raw", "r_sys_orth"),
            ]
            x_res, x_m, x_cids = _score_suite(preds_x, D_te_x, tr_mean_x, te_x, readout_top, ckg, tr_x, x_contrasts, seed_base=20263000)
            x_res["native_pie_metrics"] = _read_pie_csv_metrics(xds_csv, ctx)
            x_res["protocol_note"] = (
                "Official ArcInstitute/PIE_replogle_xdataset checkpoint trained on Tahoe-100M + Jiang + ARC VCC 25 + Orion "
                "(zero Replogle/Nadig labels, zero test-gene overlap); kernels trained on disjoint target-line test_seen genes."
            )
            official_xdataset[ctx] = x_res
            npz_out[f"xds_{ctx}__genes"] = np.array(te_x, dtype=object)
            npz_out[f"xds_{ctx}__comp_ids"] = np.array(x_cids, dtype=object)
            for mname, md in x_m.items():
                for mk in ("r_sys_orth", "r_sys_orth_offtarget", "r_sys", "top20_mse", "retrieval"):
                    npz_out[f"xds_{ctx}__{mname}__{mk}"] = md[mk].astype(np.float32)

            # Exact overlap between our single-screen test split and xdataset test_unseen (zero leakage for both!)
            te_x_set = set(te_x)
            ov_idx_ss = [i for i, g in enumerate(te_genes) if g in te_x_set]
            if len(ov_idx_ss) >= 20:
                ov_genes = [te_genes[i] for i in ov_idx_ss]
                x_g2i = {g: i for i, g in enumerate(te_x)}
                ov_idx_x = [x_g2i[g] for g in ov_genes]
                preds_ov = {k: v[ov_idx_ss] for k, v in preds_ss.items()}
                preds_ov["PIE_official_xdataset_raw"] = p_x_raw[ov_idx_x]
                preds_ov["PIE_official_xdataset_selfDO"] = apply_self_knockdown_intervention(
                    p_x_raw[ov_idx_x], ov_genes, readout_top, tr_genes, D_tr_top
                )
                ov_contrasts = [
                    ("TierOWLOrth_vs_PIE_xds_raw", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_xdataset_raw", "r_sys_orth"),
                    ("TierOWLOrth_vs_PIE_xds_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "PIE_official_xdataset_selfDO", "r_sys_orth"),
                    ("PIE_xds_raw_vs_PIE_3seed_raw", "PIE_official_xdataset_raw", "PIE_3seed_ens", "r_sys_orth"),
                ]
                ov_res, _, _ = _score_suite(
                    preds_ov, D_te_top[ov_idx_ss], tr_mean, ov_genes, readout_top, ckg, tr_genes, ov_contrasts, seed_base=20264000
                )
                official_xdataset_matched_overlap[ctx] = ov_res

        print(
            f"  [{ctx}] single-screen 3-seed PIE+shift="
            f"{single_screen_3seed[ctx]['seed3_mean_sd'].get('PIE_3seed_selfDO', {}).get('r_sys_orth', {}).get('mean', float('nan')):.4f} "
            f"+/- {single_screen_3seed[ctx]['seed3_mean_sd'].get('PIE_3seed_selfDO', {}).get('r_sys_orth', {}).get('sd', float('nan')):.4f} | "
            f"4k={single_screen_3seed[ctx]['summary'].get('PIE_4k_best_selfDO', {}).get('all', {}).get('r_sys_orth', float('nan')):.4f} | "
            f"Tier+OWL-Orth={single_screen_3seed[ctx]['summary']['KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO']['all']['r_sys_orth']:.4f} | "
            f"wds_raw={official_wdataset.get(ctx, {}).get('summary', {}).get('PIE_official_wdataset_raw', {}).get('all', {}).get('r_sys_orth', float('nan')):.4f} | "
            f"xds_raw={official_xdataset.get(ctx, {}).get('summary', {}).get('PIE_official_xdataset_raw', {}).get('all', {}).get('r_sys_orth', float('nan')):.4f}",
            flush=True,
        )

    out = {
        "single_screen_3seed_and_4k": single_screen_3seed,
        "official_wdataset_unseen_ctx_pert": official_wdataset,
        "official_xdataset_test_unseen": official_xdataset,
        "official_xdataset_single_screen_overlap": official_xdataset_matched_overlap,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = args.out_dir / "pie_comprehensive_comparison.json"
    out_npz = args.out_dir / "pie_comprehensive_comparison_per_pert.npz"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(out_npz, **npz_out)
    print(f"\nSaved {out_json} and {out_npz} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
