"""Exact 85% train-only parity benchmark comparing unmodified official Genentech/PRESAGE
against ontology and multi-source kernels fitted on IDENTICAL training observations.

Resolves the training-row imbalance (623 vs 733 on K562; 880 vs 1,035 on RPE1) where
official PRESAGE reserved 15% of outer training genes for early-stopping validation while
full-fold kernels trained on 100% of outer training genes.

Both official PRESAGE (3-seed predictions loaded from saved CSVs) and every kernel model
are:
  1. Trained strictly on the identical 85% `trn_g` split (excluding PRESAGE's 15% `val_g`).
  2. Evaluated with identical `mu_trn = Y_trn.mean(0)` reference vector.
  3. Shifted with identical `trn_g`-only training-median on-target knockdown shift.

Writes:
  - results/confirmatory/presage_official_parity_trainonly.json
  - results/confirmatory/presage_official_parity_trainonly_per_pert.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import load_replogle_gears
from ckg_perturb.metrics import (
    evaluate_predictions,
    mean_orth_pearson_rows,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    summarize_metrics,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    idf_cosine_kernel,
    krr_fit_predict,
    optimize_mkl_dm_orth,
    optimize_mkl_mse,
    predict_dm_orth,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import OWL_RO_5BLOCKS, OntologyCKG
from scripts.run_presage_reweight_controls import PRESAGE_TIERS, TIER_NAMES, _load_presage_kernels

PATHS = get_paths()
CONF_DIR = PATHS.results_dir / "confirmatory"
METRIC_KEYS = ("r_sys_orth", "r_sys", "r_delta", "top20_mse", "retrieval")


def _build_idf_family(
    all_genes: List[str],
    n_tr: int,
    blks: Dict[str, Dict[str, Dict[str, float]]],
    block_names: List[str],
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    tr_idx = np.arange(n_tr)
    K_full: Dict[str, np.ndarray] = {}
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [{} for _ in inner_splits]
    for b in block_names:
        X_all, _ = build_feature_matrix(all_genes, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        K_full[b] = idf_cosine_kernel(X_all, tr_idx)
        for k_i, (itr, iva) in enumerate(inner_splits):
            X_in, _ = build_feature_matrix(all_genes[:n_tr], blks[b], itr, min_train_df=2, max_train_df=250)
            K_in = idf_cosine_kernel(X_in, itr)
            fold_Ks[k_i][b] = (
                K_in[np.ix_(itr, itr)],
                K_in[np.ix_(iva, itr)],
                np.ones(len(itr), dtype=np.float64),
                np.ones(len(iva), dtype=np.float64),
            )
    return K_full, fold_Ks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=PATHS.results_dir / "presage_official_work",
        help="Directory holding official PRESAGE prediction CSVs (preds/) and splits/",
    )
    ap.add_argument("--datasets", nargs="+", default=["replogle_k562_essential", "replogle_rpe1_essential"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    t0 = time.time()

    omni_p = PATHS.omnipath if PATHS.omnipath.exists() else None
    ckg = OntologyCKG.load(PATHS.go_plus_2022, PATHS.gaf, PATHS.complex_portal, omni_p, gaf_date_cutoff="20220531")

    out_report: Dict = {
        "protocol": "exact_85pct_train_only_presage_parity",
        "go_release": str(PATHS.go_plus_2022.name),
        "gaf_date_cutoff": "20220531",
        "datasets": {},
    }
    npz_payload: Dict[str, np.ndarray] = {}

    for ds in args.datasets:
        fl = load_replogle_gears(ds, 1, allow_test=True)
        assert fl.D_eval_top is not None
        top_readouts = [fl.readout_genes[i] for i in fl.top_idx]

        # Reproduce exact deterministic 85% train / 15% val split from run_official_presage_parity.py
        rng = np.random.default_rng(20261212)
        tr_genes_all = list(fl.train_genes)
        perm = rng.permutation(len(tr_genes_all))
        n_val = max(1, int(round(0.15 * len(tr_genes_all))))
        val_g = sorted(tr_genes_all[i] for i in perm[:n_val])
        trn_g = sorted(tr_genes_all[i] for i in perm[n_val:])

        split_json = args.work_dir / "splits" / f"{ds}_our_seed1.json"
        if split_json.exists():
            sp = json.loads(split_json.read_text())
            sp_trn = sorted(g for g in sp["train"] if g != "control")
            sp_val = sorted(g for g in sp["val"] if g != "control")
            assert sp_trn == trn_g and sp_val == val_g, f"Split mismatch vs {split_json}"

        g2idx = {g: i for i, g in enumerate(tr_genes_all)}
        trn_idx = np.array([g2idx[g] for g in trn_g], dtype=np.int64)
        Y_trn = fl.D_train_top[trn_idx]
        Y_ev = fl.D_eval_top
        ev_g = list(fl.eval_genes)
        mu_trn = Y_trn.mean(axis=0)
        n_tr = len(trn_g)
        all_g = trn_g + ev_g

        comp_ids = compute_complex_component_ids(ev_g, ckg.gene_complexes, ckg.complex_members)
        npz_payload[f"{ds}__genes"] = np.array(ev_g, dtype=object)
        npz_payload[f"{ds}__comp_ids"] = np.array(comp_ids, dtype=object)

        def with_do(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, ev_g, top_readouts, trn_g, Y_trn)

        metrics_by_model: Dict[str, Dict[str, np.ndarray]] = {}

        def record(name: str, pred: np.ndarray) -> None:
            m = evaluate_predictions(pred, Y_ev, mu_trn)
            m["r_sys_orth"] = mean_orth_pearson_rows(pred, Y_ev, mu_trn)
            metrics_by_model[name] = {mk: m[mk] for mk in METRIC_KEYS}
            for mk in METRIC_KEYS:
                npz_payload[f"{ds}__{name}__{mk}"] = m[mk].astype(np.float32)

        # 0. Zero-information no-change baseline
        record("no_change", np.zeros_like(Y_ev))

        # 1. Official unmodified Genentech/PRESAGE predictions (3-seed mean & per-seed metrics, exact mu_trn & trn_g shift)
        for vtag in ("Official_PRESAGE_K35", "Official_PRESAGE_F40", "Official_PRESAGE_F40_plus_Cpx"):
            seed_ms: List[Dict[str, np.ndarray]] = []
            for sd in args.seeds:
                csv_p = args.work_dir / "preds" / f"{ds}_{vtag}_s{sd}.csv.gz"
                if not csv_p.exists():
                    csv_p = args.work_dir / "preds" / f"{ds}_{vtag}_s{sd}.csv"
                df = pd.read_csv(csv_p, index_col=0)
                df_top = df[top_readouts]
                P = np.vstack([df_top.loc[g].to_numpy(dtype=np.float64) for g in ev_g])
                P_do = with_do(P)
                m_sd = evaluate_predictions(P_do, Y_ev, mu_trn)
                m_sd["r_sys_orth"] = mean_orth_pearson_rows(P_do, Y_ev, mu_trn)
                seed_ms.append(m_sd)
            # 3-seed average of per-perturbation metric vectors (matches run_official_presage_parity.py)
            avg_m = {mk: np.mean([sm[mk] for sm in seed_ms], axis=0) for mk in METRIC_KEYS}
            metrics_by_model[vtag] = avg_m
            for mk in METRIC_KEYS:
                npz_payload[f"{ds}__{vtag}__{mk}"] = avg_m[mk].astype(np.float32)

        # 2. Inner 3-fold CV strictly inside the 85% trn_g rows
        irng = np.random.default_rng(20261208)
        iperm = irng.permutation(n_tr)
        inner_splits = [
            (np.concatenate([iperm[j::3] for j in range(3) if j != k]), iperm[k::3])
            for k in range(3)
        ]

        blks_owl = ckg.extract_owl_ro_blocks(all_g)
        blks_v1 = ckg.extract_ckg_v1_blocks(all_g)
        blks_all = {
            **blks_owl,
            "untyped_go": blks_v1["untyped_go"],
            "flat_non_cpx_goplus": blks_v1["flat_non_cpx_goplus"],
        }
        bnames = list(OWL_RO_5BLOCKS) + ["untyped_go", "flat_non_cpx_goplus", "flat_owl_ro_concat"]
        K_full, fold_Ks = _build_idf_family(all_g, n_tr, blks_all, bnames, inner_splits)

        # Standalone ontology kernels (strictly 85% train-only)
        a_ug = select_single_alpha_mse(inner_splits, fold_Ks, Y_trn, "untyped_go")
        p_ug = krr_fit_predict(K_full["untyped_go"][:n_tr, :n_tr], K_full["untyped_go"][n_tr:, :n_tr], Y_trn, a_ug)
        record("untyped_go_krr_selfDO", with_do(p_ug))

        w_2b, a_2b = optimize_mkl_mse(inner_splits, fold_Ks, Y_trn, ["complex", "flat_non_cpx_goplus"])
        K_2b = combine_kernels(K_full, w_2b)
        p_2b = krr_fit_predict(K_2b[:n_tr, :n_tr], K_2b[n_tr:, :n_tr], Y_trn, a_2b)
        record("cpx_vs_rest_2block_idf_selfDO", with_do(p_2b))

        w_om, a_om = optimize_mkl_mse(inner_splits, fold_Ks, Y_trn, list(OWL_RO_5BLOCKS))
        K_om = combine_kernels(K_full, w_om)
        p_om = krr_fit_predict(K_om[:n_tr, :n_tr], K_om[n_tr:, :n_tr], Y_trn, a_om)
        record("owl_ro_5blk_mse_selfDO", with_do(p_om))

        fit_od = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_trn, list(OWL_RO_5BLOCKS))
        p_od = predict_dm_orth(K_full, n_tr, Y_trn, fit_od, pred_mse_base=p_om)
        record("owl_ro_5blk_dmorth_selfDO", with_do(p_od))

        # Multi-source PRESAGE Tier-MKL kernels (strictly 85% train-only)
        K_tiers = {t: _load_presage_kernels(all_g, fl_list) for t, fl_list in PRESAGE_TIERS.items()}
        K_tiers["complex_idf"] = K_full["complex"]
        K_tiers["owl_cpx_br"] = K_full["owl_go_cpx_bridged"]
        tier_folds = []
        for k_i, (itr, iva) in enumerate(inner_splits):
            ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
            fk = {t: (K_tiers[t][np.ix_(itr, itr)], K_tiers[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
            fk["complex_idf"] = fold_Ks[k_i]["complex"]
            fk["owl_cpx_br"] = fold_Ks[k_i]["owl_go_cpx_bridged"]
            tier_folds.append(fk)

        w_tm, a_tm = optimize_mkl_mse(inner_splits, tier_folds, Y_trn, list(TIER_NAMES))
        K_tm = combine_kernels(K_tiers, w_tm)
        p_tm = krr_fit_predict(K_tm[:n_tr, :n_tr], K_tm[n_tr:, :n_tr], Y_trn, a_tm)
        record("KRR_PRESAGE_F40_TierMKL_selfDO", with_do(p_tm))

        w_tmc, a_tmc = optimize_mkl_mse(inner_splits, tier_folds, Y_trn, list(TIER_NAMES) + ["complex_idf"])
        K_tmc = combine_kernels(K_tiers, w_tmc)
        p_tmc = krr_fit_predict(K_tmc[:n_tr, :n_tr], K_tmc[n_tr:, :n_tr], Y_trn, a_tmc)
        record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", with_do(p_tmc))

        w_tco, a_tco = optimize_mkl_mse(inner_splits, tier_folds, Y_trn, list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"])
        K_tco = combine_kernels(K_tiers, w_tco)
        p_tco = krr_fit_predict(K_tco[:n_tr, :n_tr], K_tco[n_tr:, :n_tr], Y_trn, a_tco)
        record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", with_do(p_tco))

        fit_tmco = optimize_mkl_dm_orth(
            inner_splits, tier_folds, Y_trn, list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"], init_block=TIER_NAMES[0]
        )
        p_tmco = predict_dm_orth(K_tiers, n_tr, Y_trn, fit_tmco, pred_mse_base=p_tco)
        record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", with_do(p_tmco))

        # Paired contrasts on exact 85% train-only parity
        contrast_defs = [
            ("OffF40Cpx_vs_OffF40_orth", "Official_PRESAGE_F40_plus_Cpx", "Official_PRESAGE_F40", "r_sys_orth"),
            ("OWLOrth_vs_OffF40_orth", "owl_ro_5blk_dmorth_selfDO", "Official_PRESAGE_F40", "r_sys_orth"),
            ("OWLOrth_vs_OffF40_rsys", "owl_ro_5blk_dmorth_selfDO", "Official_PRESAGE_F40", "r_sys"),
            ("OWLOrth_vs_OffF40_mse", "owl_ro_5blk_dmorth_selfDO", "Official_PRESAGE_F40", "top20_mse"),
            ("OWLOrth_vs_OffK35_orth", "owl_ro_5blk_dmorth_selfDO", "Official_PRESAGE_K35", "r_sys_orth"),
            ("TierMKL_OWLOrth_vs_OffF40_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "Official_PRESAGE_F40", "r_sys_orth"),
            ("TierMKL_OWLOrth_vs_OffF40_rsys", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "Official_PRESAGE_F40", "r_sys"),
            ("TierMKL_OWLOrth_vs_OffF40_mse", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "Official_PRESAGE_F40", "top20_mse"),
            ("TierMKL_OWLOrth_vs_TierMKLCpxIDF_orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "r_sys_orth"),
        ]
        contrasts: Dict[str, Dict] = {}
        for idx, (cid, ma, mb, mk) in enumerate(contrast_defs):
            va, vb = metrics_by_model[ma][mk], metrics_by_model[mb][mk]
            b = paired_gene_bootstrap(va, vb, comp_ids, n_boot=5000, seed=20266000 + idx)
            pr = paired_gene_signflip_p(va, vb, comp_ids, n_perm=10000, seed=20266100 + idx)
            contrasts[cid] = {
                "model_a": ma,
                "model_b": mb,
                "metric": mk,
                "delta": float(b["delta"]),
                "ci_lo": float(b["ci_lo"]),
                "ci_hi": float(b["ci_hi"]),
                "p_raw": float(pr),
            }

        ds_sum = {m: summarize_metrics(v) for m, v in metrics_by_model.items()}
        out_report["datasets"][ds] = {
            "n_train_only": len(trn_g),
            "n_val_excluded": len(val_g),
            "n_test": len(ev_g),
            "n_clusters": len(set(comp_ids)),
            "summary": ds_sum,
            "contrasts": contrasts,
        }
        print(
            f"[{ds} train-only={len(trn_g)}/{len(ev_g)}] "
            f"OffF40={ds_sum['Official_PRESAGE_F40']['r_sys_orth']:.4f} ({ds_sum['Official_PRESAGE_F40']['top20_mse']:.4f}) | "
            f"OWL-Orth={ds_sum['owl_ro_5blk_dmorth_selfDO']['r_sys_orth']:.4f} ({ds_sum['owl_ro_5blk_dmorth_selfDO']['top20_mse']:.4f}) | "
            f"Tier+OWL-Orth={ds_sum['KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO']['r_sys_orth']:.4f} ({ds_sum['KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO']['top20_mse']:.4f})",
            flush=True,
        )

    out_json = CONF_DIR / "presage_official_parity_trainonly.json"
    out_npz = CONF_DIR / "presage_official_parity_trainonly_per_pert.npz"
    out_json.write_text(json.dumps(out_report, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    print(f"Saved {out_json} and {out_npz} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
