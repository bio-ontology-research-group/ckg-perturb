"""Endpoint sensitivity audit (r_sys vs mean-direction-removed r_sys_orth),
Complex Portal membership stratification, Official PRESAGE r_sys_orth, and
per-complex biological consequence analysis across all eight Perturb-seq screens.

Reads existing saved predictions (`*_predictions.npz`) and official PRESAGE CSVs
without overwriting any prior confirmatory or registered prospective result files.
Writes:
  - results/confirmatory/endpoint_audit_summary.json
  - results/confirmatory/endpoint_audit_<dataset>_per_pert.npz
"""
from __future__ import annotations

import argparse
import csv
import json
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
from ckg_perturb.datasets import load_replogle_gears
from ckg_perturb.metrics import (
    holm_bonferroni,
    mean_orth_pearson_rows,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    pearson_rows,
    prediction_centered_pearson_rows,
    retrieval_score,
    top_k_de_mse,
)
from ckg_perturb.models import apply_self_knockdown_intervention, compute_complex_component_ids

PATHS = get_paths()
CONF_DIR = PATHS.results_dir / "confirmatory"

SCREENS_8 = [
    "replogle_k562_essential",
    "replogle_rpe1_essential",
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_gwps",
    "replogle_k562_gwps_cpx_ood",
    "orion_hek293t",
    "orion_hct116",
]


def load_complex_portal_info() -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, set], Dict[str, set]]:
    """Load canonical Complex Portal ID -> Recommended name, complex -> genes, gene -> complexes, and full-graph sets."""
    comp_manifest = json.loads((PKG_DIR / "manifests" / "complex_portal_components.json").read_text())
    cpx_members_list: Dict[str, List[str]] = {k: list(v) for k, v in comp_manifest["complex_members"].items()}
    cpx_members_set: Dict[str, set] = {k: set(v) for k, v in cpx_members_list.items()}
    gene_to_cpx: Dict[str, set] = {}
    for cid, members in cpx_members_list.items():
        for g in members:
            gene_to_cpx.setdefault(g, set()).add(cid)

    cpx_names: Dict[str, str] = {}
    if PATHS.complex_portal.exists():
        with open(PATHS.complex_portal, "r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            _hdr = next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    cid = row[0].strip()
                    cname = row[1].strip()
                    cpx_names[cid] = cname
                    cpx_names[f"CPX:{cid}"] = cname
    return cpx_names, cpx_members_list, gene_to_cpx, cpx_members_set


def map_components(genes: List[str], gene_to_cpx: Dict[str, set], cpx_members_set: Dict[str, set]) -> List[str]:
    return compute_complex_component_ids(genes, gene_to_cpx, cpx_members_set)


def top_k_de_sign_acc(pred_delta: np.ndarray, obs_delta: np.ndarray, k: int = 20) -> np.ndarray:
    """Fraction of each perturbation's top-k true |obs_delta| DE genes whose predicted sign matches observed sign."""
    n = obs_delta.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        idx = np.argsort(-np.abs(obs_delta[i]))[:k]
        out[i] = float(np.mean(np.sign(pred_delta[i, idx]) == np.sign(obs_delta[i, idx])))
    return out


def compute_fold_retrieval(pred_delta: np.ndarray, obs_delta: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    """Compute TxPert Pearson-delta retrieval score separately within each outer fold."""
    out = np.zeros(len(fold_ids), dtype=np.float64)
    for fid in np.unique(fold_ids):
        m = fold_ids == fid
        out[m] = retrieval_score(pred_delta[m], obs_delta[m])
    return out


def load_screen_predictions(
    ds: str,
    gene_to_cpx: Dict[str, List[str]],
    cpx_members: Optional[Dict[str, set]] = None,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Load aligned obs_delta, train_mean_delta, masks, and all saved model predictions for a screen."""
    preds: Dict[str, np.ndarray] = {}

    if ds == "orion_hct116":
        z = np.load(CONF_DIR / "orion_prospective_hct116_predictions.npz", allow_pickle=True)
        genes = [str(g) for g in z["eval_genes"]]
        fold_ids = z["fold_ids"].astype(np.int32)
        obs = z["obs_top"].astype(np.float64)
        mu_f = z["train_mean_per_fold"].astype(np.float64)
        mu = mu_f[fold_ids] if mu_f.ndim == 2 and mu_f.shape[0] < len(genes) else mu_f
        untouched = np.ones(len(genes), dtype=bool)
        pp_p = CONF_DIR / "orion_prospective_hct116_per_pert.npz"
        if pp_p.exists():
            z_m = np.load(pp_p, allow_pickle=True)
            no_cpx = z_m["no_cpx_mask"].astype(bool)
        else:
            # Compute exact fold-wise Complex Portal partner mask directly from bundled manifest (standalone mode)
            no_cpx = np.ones(len(genes), dtype=bool)
            cm = {k: set(v) for k, v in (cpx_members or {}).items()}
            for fid in np.unique(fold_ids):
                tr_set = {g for g, f in zip(genes, fold_ids) if f != fid}
                for idx_g, (g, f) in enumerate(zip(genes, fold_ids)):
                    if f == fid and any(len(cm.get(c, set()) & tr_set) >= 2 for c in gene_to_cpx.get(g, ())):
                        no_cpx[idx_g] = False
        in_cp = np.array([g in gene_to_cpx for g in genes], dtype=bool)
        for k in z.files:
            if k.endswith("__pred"):
                preds[k[:-6]] = z[k].astype(np.float64)
            elif k.startswith("pred__"):
                preds[k[6:]] = z[k].astype(np.float64)
        if "mkl_goplus_no_vi_selfDO" in preds and "ckg_pert_idf_selfDO" not in preds:
            preds["ckg_pert_idf_selfDO"] = preds["mkl_goplus_no_vi_selfDO"]
        owl_hct_p = CONF_DIR / "ckg_owl_dmorth_orion_hct116_predictions.npz"
        if owl_hct_p.exists():
            z_owl = np.load(owl_hct_p, allow_pickle=True)
            if [str(g) for g in z_owl["genes"]] == genes:
                for k in z_owl.files:
                    if k.startswith("pred__") and k[6:] not in preds:
                        preds[k[6:]] = z_owl[k].astype(np.float64)
        preds["no_change"] = np.zeros_like(obs)
        return genes, fold_ids, obs, mu, untouched, in_cp, no_cpx, preds

    # All 7 non-HCT116 screens: anchor on ckg_idf_core_<ds>_predictions.npz
    z_idf = np.load(CONF_DIR / f"ckg_idf_core_{ds}_predictions.npz", allow_pickle=True)
    genes = [str(g) for g in z_idf["genes"]]
    fold_ids = z_idf["fold_ids"].astype(np.int32)
    obs = z_idf["obs_delta"].astype(np.float64)
    mu = z_idf["train_mean_delta"].astype(np.float64)
    untouched = z_idf["untouched_mask"].astype(bool)
    in_cp = z_idf["in_cp_mask"].astype(bool)
    no_cpx = z_idf["no_cpx_mask"].astype(bool)
    for k in z_idf.files:
        if k.startswith("pred__"):
            preds[k[6:]] = z_idf[k].astype(np.float64)

    if ds == "orion_hek293t":
        z_hek = np.load(CONF_DIR / "orion_prospective_hek293t_predictions.npz", allow_pickle=True)
        assert [str(g) for g in z_hek["eval_genes"]] == genes
        assert np.array_equal(z_hek["fold_ids"], fold_ids)
        # Use exact float32 obs and train_mean from original HEK archive for consistency
        obs = z_hek["obs_delta"].astype(np.float64)
        mu_f = z_hek["train_mean_delta"].astype(np.float64)
        mu = mu_f[fold_ids] if mu_f.shape[0] < len(genes) else mu_f
        for k in z_hek.files:
            if k.startswith("pred__") and k[6:] not in preds:
                preds[k[6:]] = z_hek[k].astype(np.float64)
        return genes, fold_ids, obs, mu, untouched, in_cp, no_cpx, preds

    # Active & OOD screens: load original float32 obs/mu + prior saved predictions
    z_conf = np.load(CONF_DIR / f"ckg_confirmatory_{ds}_predictions.npz", allow_pickle=True)
    assert [str(g) for g in z_conf["genes"]] == genes
    assert np.array_equal(z_conf["fold_ids"], fold_ids)
    obs = z_conf["obs_delta"].astype(np.float64)
    mu = z_conf["train_mean_delta"].astype(np.float64)
    for k in z_conf.files:
        if k.startswith("pred__") and k[6:] not in preds:
            preds[k[6:]] = z_conf[k].astype(np.float64)

    supp_p = CONF_DIR / f"ckg_supp_controls_{ds}_predictions.npz"
    if supp_p.exists():
        z_s = np.load(supp_p, allow_pickle=True)
        assert [str(g) for g in z_s["eval_genes"]] == genes
        for k in z_s.files:
            if k.startswith("pred__") and k[6:] not in preds:
                preds[k[6:]] = z_s[k].astype(np.float64)

    pr_p = CONF_DIR / f"presage_krr_confirmatory_{ds}_predictions.npz"
    if pr_p.exists():
        z_p = np.load(pr_p, allow_pickle=True)
        assert [str(g) for g in z_p["genes"]] == genes
        for k in z_p.files:
            if k.endswith("__pred") and k[:-6] not in preds:
                preds[k[:-6]] = z_p[k].astype(np.float64)

    return genes, fold_ids, obs, mu, untouched, in_cp, no_cpx, preds


def contrast_stats(
    va: np.ndarray,
    vb: np.ndarray,
    comp_ids: List[str],
    mask: np.ndarray,
    seed: int,
) -> Dict:
    a_s = va[mask]
    b_s = vb[mask]
    c_s = [comp_ids[i] for i in range(len(comp_ids)) if mask[i]]
    if len(a_s) == 0:
        return {"n_obs": 0, "n_clusters": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_raw": 1.0}
    b_res = paired_gene_bootstrap(a_s, b_s, c_s, n_boot=5000, seed=seed)
    p_raw = paired_gene_signflip_p(a_s, b_s, c_s, n_perm=10000, seed=seed + 10000)
    return {
        "n_obs": int(len(a_s)),
        "n_clusters": len(set(c_s)),
        "delta": float(b_res["delta"]),
        "ci_lo": float(b_res["ci_lo"]),
        "ci_hi": float(b_res["ci_hi"]),
        "p_raw": float(p_raw),
    }


def audit_official_presage(
    work_dir: Path,
    gene_to_cpx: Dict[str, set],
    cpx_members_set: Dict[str, set],
) -> Dict:
    """Compute r_sys and r_sys_orth for official unmodified Genentech/PRESAGE (3 seeds x K562, RPE1)."""
    out: Dict[str, Dict] = {}
    for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
        fl = load_replogle_gears(ds, 1, allow_test=True)
        top_readouts = [fl.readout_genes[i] for i in fl.top_idx]
        mu_tr = fl.D_train_top.mean(axis=0)
        Y_ev = fl.D_eval_top
        assert Y_ev is not None
        comp_ids = map_components(list(fl.eval_genes), gene_to_cpx, cpx_members_set)

        ds_out: Dict[str, Dict] = {}
        # No-change baseline on exact seed-1 split
        nc_sys = evaluate_predictions(np.zeros_like(Y_ev), Y_ev, mu_tr)["r_sys"]
        nc_orth = mean_orth_pearson_rows(np.zeros_like(Y_ev), Y_ev, mu_tr)
        ds_out["no_change"] = {"r_sys": float(nc_sys.mean()), "r_sys_orth": float(nc_orth.mean())}

        per_var_seed_orth: Dict[str, List[np.ndarray]] = {}
        per_var_seed_sys: Dict[str, List[np.ndarray]] = {}
        for vtag in ("Official_PRESAGE_K35", "Official_PRESAGE_F40", "Official_PRESAGE_F40_plus_Cpx"):
            raw_sys_s, raw_orth_s = [], []
            do_sys_s, do_orth_s = [], []
            for s in (0, 1, 2):
                p_csv = work_dir / "preds" / f"{ds}_{vtag}_s{s}.csv.gz"
                if not p_csv.exists():
                    continue
                df = pd.read_csv(p_csv, index_col=0)[top_readouts]
                P = np.vstack([df.loc[g].to_numpy(dtype=np.float64) for g in fl.eval_genes])
                P_do = apply_self_knockdown_intervention(P, fl.eval_genes, top_readouts, fl.train_genes, fl.D_train_top)
                raw_sys_s.append(evaluate_predictions(P, Y_ev, mu_tr)["r_sys"])
                raw_orth_s.append(mean_orth_pearson_rows(P, Y_ev, mu_tr))
                do_sys_s.append(evaluate_predictions(P_do, Y_ev, mu_tr)["r_sys"])
                do_orth_s.append(mean_orth_pearson_rows(P_do, Y_ev, mu_tr))
            if not do_sys_s:
                continue
            per_var_seed_sys[vtag] = do_sys_s
            per_var_seed_orth[vtag] = do_orth_s
            ds_out[vtag] = {
                "n_seeds": len(do_sys_s),
                "no_shift_r_sys": float(np.mean([a.mean() for a in raw_sys_s])),
                "no_shift_r_sys_orth": float(np.mean([a.mean() for a in raw_orth_s])),
                "selfDO_r_sys": float(np.mean([a.mean() for a in do_sys_s])),
                "selfDO_r_sys_orth": float(np.mean([a.mean() for a in do_orth_s])),
                "per_seed_selfDO_r_sys_orth": [float(a.mean()) for a in do_orth_s],
            }
        if "Official_PRESAGE_F40_plus_Cpx" in per_var_seed_orth and "Official_PRESAGE_F40" in per_var_seed_orth:
            a_o = np.mean(per_var_seed_orth["Official_PRESAGE_F40_plus_Cpx"], axis=0)
            b_o = np.mean(per_var_seed_orth["Official_PRESAGE_F40"], axis=0)
            a_s = np.mean(per_var_seed_sys["Official_PRESAGE_F40_plus_Cpx"], axis=0)
            b_s = np.mean(per_var_seed_sys["Official_PRESAGE_F40"], axis=0)
            mask_all = np.ones(len(comp_ids), dtype=bool)
            ds_out["contrast_F40Cpx_vs_F40_r_sys"] = contrast_stats(a_s, b_s, comp_ids, mask_all, seed=20263001)
            ds_out["contrast_F40Cpx_vs_F40_r_sys_orth"] = contrast_stats(a_o, b_o, comp_ids, mask_all, seed=20263002)
        out[ds] = ds_out
    return out


def per_complex_analysis(
    genes: List[str],
    fold_ids: np.ndarray,
    obs: np.ndarray,
    metrics_by_model: Dict[str, Dict[str, np.ndarray]],
    preds: Dict[str, np.ndarray],
    cpx_names: Dict[str, str],
    cpx_members: Dict[str, List[str]],
    min_tested_subunits: int = 5,
    mask: Optional[np.ndarray] = None,
) -> Dict:
    """Quantify target-specific biological consequences across curated Complex Portal assemblies."""
    target_models = [
        "untyped_go_krr_selfDO",
        "flat_concat_idf_selfDO",
        "cpx_vs_rest_2block_idf_selfDO",
        "KRR_PRESAGE_F40_TierMKL_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO",
    ]
    present = [m for m in target_models if m in preds and m in metrics_by_model]
    if "cpx_vs_rest_2block_idf_selfDO" not in present:
        return {}

    idx_mask = np.ones(len(genes), dtype=bool) if mask is None else mask
    g_to_rows: Dict[str, List[int]] = {}
    for i, g in enumerate(genes):
        if idx_mask[i]:
            g_to_rows.setdefault(g, []).append(i)

    # Precompute fold-scoped retrieval and top20 DE sign accuracy once per model
    retr_by_m = {m: compute_fold_retrieval(preds[m], obs, fold_ids) for m in present}
    sign_by_m = {m: top_k_de_sign_acc(preds[m], obs, k=20) for m in present}
    mse_by_m = {m: top_k_de_mse(preds[m], obs, k=20) for m in present}

    rows = []
    for cid, members in sorted(cpx_members.items()):
        tested_genes = sorted(g for g in set(members) if g in g_to_rows)
        if len(tested_genes) < min_tested_subunits:
            continue
        ridx = np.array([r for g in tested_genes for r in g_to_rows[g]], dtype=np.int64)
        rec: Dict = {
            "complex_id": cid,
            "name": cpx_names.get(cid, cid),
            "n_subunits_total": len(set(members)),
            "n_subunits_tested": len(tested_genes),
            "n_obs": int(len(ridx)),
            "models": {},
        }
        for m in present:
            rec["models"][m] = {
                "r_sys": float(metrics_by_model[m]["r_sys"][ridx].mean()),
                "r_sys_orth": float(metrics_by_model[m]["r_sys_orth"][ridx].mean()),
                "retrieval": float(retr_by_m[m][ridx].mean()),
                "top20_mse": float(mse_by_m[m][ridx].mean()),
                "top20_sign_acc": float(sign_by_m[m][ridx].mean()),
            }
        if "untyped_go_krr_selfDO" in present:
            rec["delta_2blk_vs_go_orth"] = (
                rec["models"]["cpx_vs_rest_2block_idf_selfDO"]["r_sys_orth"]
                - rec["models"]["untyped_go_krr_selfDO"]["r_sys_orth"]
            )
            rec["delta_2blk_vs_go_retr"] = (
                rec["models"]["cpx_vs_rest_2block_idf_selfDO"]["retrieval"]
                - rec["models"]["untyped_go_krr_selfDO"]["retrieval"]
            )
        if "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO" in present and "KRR_PRESAGE_F40_TierMKL_selfDO" in present:
            rec["delta_tierCpxIDF_vs_tier_orth"] = (
                rec["models"]["KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"]["r_sys_orth"]
                - rec["models"]["KRR_PRESAGE_F40_TierMKL_selfDO"]["r_sys_orth"]
            )
            rec["delta_tierCpxIDF_vs_tier_retr"] = (
                rec["models"]["KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"]["retrieval"]
                - rec["models"]["KRR_PRESAGE_F40_TierMKL_selfDO"]["retrieval"]
            )
            rec["delta_tierCpxIDF_vs_tier_sign"] = (
                rec["models"]["KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"]["top20_sign_acc"]
                - rec["models"]["KRR_PRESAGE_F40_TierMKL_selfDO"]["top20_sign_acc"]
            )
        rows.append(rec)

    # Deduplicate exact-member complexes when ranking top biological examples, but retain full summary
    by_tier = sorted(rows, key=lambda r: r.get("delta_tierCpxIDF_vs_tier_orth", r.get("delta_2blk_vs_go_orth", 0.0)), reverse=True)
    by_2blk = sorted(rows, key=lambda r: r.get("delta_2blk_vs_go_orth", 0.0), reverse=True)
    n_cpx = len(rows)
    n_pos_tier = sum(1 for r in rows if r.get("delta_tierCpxIDF_vs_tier_orth", 0.0) > 0)
    n_pos_2blk = sum(1 for r in rows if r.get("delta_2blk_vs_go_orth", 0.0) > 0)
    return {
        "min_tested_subunits": min_tested_subunits,
        "n_complexes": n_cpx,
        "n_improved_tierCpxIDF_vs_tier_orth": n_pos_tier,
        "n_improved_2blkIDF_vs_go_orth": n_pos_2blk,
        "median_delta_tierCpxIDF_orth": float(np.median([r["delta_tierCpxIDF_vs_tier_orth"] for r in rows if "delta_tierCpxIDF_vs_tier_orth" in r])) if n_cpx else 0.0,
        "median_delta_2blk_vs_go_orth": float(np.median([r["delta_2blk_vs_go_orth"] for r in rows if "delta_2blk_vs_go_orth" in r])) if n_cpx else 0.0,
        "top20_by_tierCpxIDF_orth": by_tier[:20],
        "bottom5_by_tierCpxIDF_orth": by_tier[-5:] if len(by_tier) >= 5 else by_tier,
        "top20_by_2blkIDF_orth": by_2blk[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--presage-work-dir",
        type=Path,
        default=PATHS.results_dir / "presage_official_work",
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Subset of screens to audit (default: all 8 screens).",
    )
    ap.add_argument(
        "--hct116-only",
        action="store_true",
        help="Audit only orion_hct116 using released orion_prospective_hct116_predictions.npz.",
    )
    args = ap.parse_args()
    t0 = time.time()
    screens_to_run = ["orion_hct116"] if args.hct116_only else (args.datasets if args.datasets else list(SCREENS_8))

    cpx_names, cpx_members, gene_to_cpx, cpx_members_set = load_complex_portal_info()
    print(f"Loaded Complex Portal names={len(cpx_names)}, complexes={len(cpx_members)}, genes={len(gene_to_cpx)}", flush=True)

    # Load registered HCT116 contract contrasts
    hct_contract = json.loads((PKG_DIR / "PROSPECTIVE_HCT116_CONTRACT.json").read_text())

    core_contrasts = [
        ("2blkIDF_vs_UntypedGO", "cpx_vs_rest_2block_idf_selfDO", "untyped_go_krr_selfDO"),
        ("2blkIDF_vs_FlatIDF", "cpx_vs_rest_2block_idf_selfDO", "flat_concat_idf_selfDO"),
        ("7blkIDF_vs_2blkIDF", "ckg_pert_idf_selfDO", "cpx_vs_rest_2block_idf_selfDO"),
        ("7blkVI_vs_2blkIDF", "ckg_pert", "cpx_vs_rest_2block_idf_selfDO"),
        ("2blkVI_vs_2blkIDF", "cpx_vs_rest_2block_vi_selfDO", "cpx_vs_rest_2block_idf_selfDO"),
        ("2blkIDF_vs_K35", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO"),
        ("2blkIDF_vs_F40", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Full_40_selfDO"),
        ("TierMKL_CpxIDF_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO"),
        ("TierMKL_Cpx_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO"),
        ("TierMKL_CpxIDF_vs_K35", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO"),
        ("TierMKL_CpxIDF_vs_F40", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_Full_40_selfDO"),
        ("TierMKL_Cpx_vs_K35", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO"),
        ("TierMKL_Cpx_vs_F40", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_Full_40_selfDO"),
        ("TierMKL_Cpx_vs_F40CKG", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_Full_40_plus_CKG_selfDO"),
        ("TierMKL_CpxIDF_vs_F40CKG", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_Full_40_plus_CKG_selfDO"),
        ("TierMKL_CpxIDF_vs_F40MSig", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO"),
        ("F40_2blkIDF_vs_F40", "KRR_PRESAGE_F40_plus_2blkIDF_selfDO", "KRR_PRESAGE_Full_40_selfDO"),
        ("F40_2blk_vs_F40", "KRR_PRESAGE_Full_40_plus_2blk_selfDO", "KRR_PRESAGE_Full_40_selfDO"),
    ]

    from concurrent.futures import ProcessPoolExecutor
    ap_workers = getattr(args, "workers", 4)
    report: Dict = {"screens": {}, "hct116_registered_audit": {}, "official_presage_audit": {}, "per_complex": {}}

    def _run_one_screen(ds: str) -> Tuple[str, Dict, Optional[Dict], Optional[Dict]]:
        t_s = time.time()
        print(f"\n--- Auditing {ds} ---", flush=True)
        genes, fold_ids, obs, mu, untouched, in_cp, no_cpx, preds = load_screen_predictions(ds, gene_to_cpx, cpx_members)
        has_cpx = ~no_cpx
        out_cp = ~in_cp
        comp_ids = map_components(genes, gene_to_cpx, cpx_members_set)

        # Compute per-perturbation r_sys, r_sys_orth, r_sys_pcent, top20_mse, and within-out_cp prediction-centered r
        metrics_m: Dict[str, Dict[str, np.ndarray]] = {}
        npz_out: Dict[str, np.ndarray] = {
            "genes": np.array(genes, dtype=object),
            "fold_ids": fold_ids,
            "untouched_mask": untouched,
            "in_cp_mask": in_cp,
            "no_cpx_mask": no_cpx,
            "comp_ids": np.array(comp_ids, dtype=object),
        }
        model_summaries: Dict[str, Dict] = {}

        # Active screens feature the untouched split in Table 1; prospective screens (HEK, HCT) use all 5 folds
        feat_mask = untouched if ds not in ("orion_hek293t", "orion_hct116") else np.ones(len(genes), dtype=bool)
        strata_masks = {
            "featured_all": feat_mask,
            "featured_in_cp": feat_mask & in_cp,
            "featured_out_cp": feat_mask & out_cp,
            "featured_has_cpx": feat_mask & has_cpx,
            "featured_no_cpx": feat_mask & no_cpx,
            "full_all": np.ones(len(genes), dtype=bool),
            "full_in_cp": in_cp,
            "full_out_cp": out_cp,
            "full_has_cpx": has_cpx,
            "full_no_cpx": no_cpx,
        }

        # Add deterministic constant off-axis control (orthogonal to mu_tr per fold)
        rng_off = np.random.default_rng(20261213)
        off_pred = np.zeros_like(obs)
        for fid in np.unique(fold_ids):
            m_f = fold_ids == fid
            mu_f0 = mu[m_f][0]
            mc = mu_f0 - mu_f0.mean()
            u_f = mc / max(float(np.linalg.norm(mc)), 1e-12)
            v = rng_off.normal(size=obs.shape[1])
            v = v - v.mean()
            v = v - float(v @ u_f) * u_f
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            off_pred[m_f] = mu_f0[None, :] + 0.1 * v[None, :]
        preds["const_off_axis"] = off_pred

        # Observed parallel projection along unit centered train_mean per perturbation
        mc_all = mu - mu.mean(axis=1, keepdims=True)
        mc_n = np.linalg.norm(mc_all, axis=1, keepdims=True)
        u_all = np.where(mc_n > 1e-12, mc_all / np.maximum(mc_n, 1e-300), 0.0)
        obs_res = obs - mu
        obs_res_c = obs_res - obs_res.mean(axis=1, keepdims=True)
        a_obs_all = np.sum(obs_res_c * u_all, axis=1)

        for mname, P in sorted(preds.items()):
            r_sys = pearson_rows(P - mu, obs - mu)
            r_delta = pearson_rows(P, obs)
            r_orth = mean_orth_pearson_rows(P, obs, mu)
            r_pcent = prediction_centered_pearson_rows(P, obs, mu, fold_ids=fold_ids)
            t20_mse = top_k_de_mse(P, obs, k=20)
            retr = compute_fold_retrieval(P, obs, fold_ids)
            # Parallel projection along unit centered train_mean (diagnoses shrinkage vs target-dependent mean-axis skill)
            p_res = P - mu
            p_res_c = p_res - p_res.mean(axis=1, keepdims=True)
            a_hat = np.sum(p_res_c * u_all, axis=1)
            # Within-out_cp prediction centering (strictly checks target-specific signal among non-members)
            r_pcent_out = np.zeros(len(genes), dtype=np.float64)
            if out_cp.any():
                r_pcent_out[out_cp] = prediction_centered_pearson_rows(
                    P[out_cp], obs[out_cp], mu[out_cp], fold_ids=fold_ids[out_cp]
                )
            metrics_m[mname] = {
                "r_sys": r_sys,
                "r_delta": r_delta,
                "r_sys_orth": r_orth,
                "r_sys_pcent": r_pcent,
                "r_sys_pcent_out": r_pcent_out,
                "top20_mse": t20_mse,
                "retrieval": retr,
            }
            npz_out[f"{mname}__r_sys"] = r_sys.astype(np.float32)
            npz_out[f"{mname}__r_delta"] = r_delta.astype(np.float32)
            npz_out[f"{mname}__r_sys_orth"] = r_orth.astype(np.float32)
            npz_out[f"{mname}__r_sys_pcent"] = r_pcent.astype(np.float32)
            npz_out[f"{mname}__top20_mse"] = t20_mse.astype(np.float32)
            npz_out[f"{mname}__retrieval"] = retr.astype(np.float32)

            msum = {}
            for sname, smask in strata_masks.items():
                if not smask.any():
                    continue
                ah_s, ao_s = a_hat[smask], a_obs_all[smask]
                corr_a = (
                    float(np.corrcoef(ah_s, ao_s)[0, 1])
                    if (np.std(ah_s) > 1e-12 and np.std(ao_s) > 1e-12)
                    else 0.0
                )
                msum[sname] = {
                    "n": int(smask.sum()),
                    "r_sys": float(r_sys[smask].mean()),
                    "r_delta": float(r_delta[smask].mean()),
                    "r_sys_orth": float(r_orth[smask].mean()),
                    "r_sys_pcent": float(r_pcent[smask].mean()),
                    "top20_mse": float(t20_mse[smask].mean()),
                    "retrieval": float(retr[smask].mean()),
                    "mean_a_hat": float(ah_s.mean()),
                    "mean_a_obs": float(ao_s.mean()),
                    "corr_a_hat_a_obs": corr_a,
                }
            if out_cp.any():
                msum["within_out_cp_pcent"] = float(r_pcent_out[out_cp].mean())
            model_summaries[mname] = msum

        # Core paired contrasts on featured split AND full CV (all, in_cp, out_cp, has_cpx, no_cpx)
        contrasts_out: Dict[str, Dict] = {}
        scopes_to_run = (
            (("full_all", np.ones(len(genes), dtype=bool)), ("full_in_cp", in_cp), ("full_out_cp", out_cp), ("full_has_cpx", has_cpx), ("full_no_cpx", no_cpx))
            if ds in ("orion_hek293t", "orion_hct116")
            else (
                ("featured_all", feat_mask),
                ("featured_in_cp", feat_mask & in_cp),
                ("featured_out_cp", feat_mask & out_cp),
                ("featured_has_cpx", feat_mask & has_cpx),
                ("featured_no_cpx", feat_mask & no_cpx),
                ("full_all", np.ones(len(genes), dtype=bool)),
                ("full_in_cp", in_cp),
                ("full_out_cp", out_cp),
                ("full_has_cpx", has_cpx),
                ("full_no_cpx", no_cpx),
            )
        )
        for idx, (cid, ma, mb) in enumerate(core_contrasts):
            if ma not in metrics_m or mb not in metrics_m:
                continue
            c_entry: Dict[str, Dict] = {}
            for scope_name, smask in scopes_to_run:
                if not smask.any():
                    continue
                c_entry[scope_name] = {
                    "r_sys": contrast_stats(metrics_m[ma]["r_sys"], metrics_m[mb]["r_sys"], comp_ids, smask, seed=20264000 + idx * 10),
                    "r_sys_orth": contrast_stats(
                        metrics_m[ma]["r_sys_orth"], metrics_m[mb]["r_sys_orth"], comp_ids, smask, seed=20264001 + idx * 10
                    ),
                }
            if ds in ("orion_hek293t", "orion_hct116"):
                for k_dup in ("all", "in_cp", "out_cp", "has_cpx", "no_cpx"):
                    if f"full_{k_dup}" in c_entry:
                        c_entry[f"featured_{k_dup}"] = c_entry[f"full_{k_dup}"]
            contrasts_out[cid] = {"model_a": ma, "model_b": mb, "scopes": c_entry}

        np.savez_compressed(CONF_DIR / f"endpoint_audit_{ds}_per_pert.npz", **npz_out)
        scr_res = {
            "n_obs": len(genes),
            "n_featured": int(feat_mask.sum()),
            "n_in_cp": int(in_cp.sum()),
            "n_out_cp": int(out_cp.sum()),
            "n_has_cpx": int(has_cpx.sum()),
            "n_clusters": len(set(comp_ids)),
            "models": model_summaries,
            "contrasts": contrasts_out,
        }

        hct_aud = None
        if ds == "orion_hct116":
            hct_aud = {"primary": {}, "secondary": {}}
            for fam, fam_key in (("primary", "primary_contrasts"), ("secondary", "secondary_contrasts")):
                p_orth_list = []
                ids_list = []
                for idx, spec in enumerate(hct_contract[fam_key]):
                    cid = spec["id"]
                    ma, mb, st = spec["model_a"], spec["model_b"], spec["stratum"]
                    ids_list.append(cid)
                    base_mask = has_cpx if st == "has_cpx" else np.ones(len(genes), dtype=bool)
                    entry = {
                        "model_a": ma,
                        "model_b": mb,
                        "registered_stratum": st,
                        "registered_r_sys": contrast_stats(
                            metrics_m[ma]["r_sys"], metrics_m[mb]["r_sys"], comp_ids, base_mask, seed=20265000 + idx
                        ),
                        "registered_r_sys_orth": contrast_stats(
                            metrics_m[ma]["r_sys_orth"], metrics_m[mb]["r_sys_orth"], comp_ids, base_mask, seed=20265100 + idx
                        ),
                        "in_cp_r_sys": contrast_stats(
                            metrics_m[ma]["r_sys"], metrics_m[mb]["r_sys"], comp_ids, in_cp, seed=20265200 + idx
                        ),
                        "in_cp_r_sys_orth": contrast_stats(
                            metrics_m[ma]["r_sys_orth"], metrics_m[mb]["r_sys_orth"], comp_ids, in_cp, seed=20265300 + idx
                        ),
                        "out_cp_r_sys": contrast_stats(
                            metrics_m[ma]["r_sys"], metrics_m[mb]["r_sys"], comp_ids, out_cp, seed=20265400 + idx
                        ),
                        "out_cp_r_sys_orth": contrast_stats(
                            metrics_m[ma]["r_sys_orth"], metrics_m[mb]["r_sys_orth"], comp_ids, out_cp, seed=20265500 + idx
                        ),
                        "has_cpx_r_sys_orth": contrast_stats(
                            metrics_m[ma]["r_sys_orth"], metrics_m[mb]["r_sys_orth"], comp_ids, has_cpx, seed=20265600 + idx
                        ),
                    }
                    tot_sum_sys = float((metrics_m[ma]["r_sys"] - metrics_m[mb]["r_sys"]).sum())
                    out_sum_sys = float((metrics_m[ma]["r_sys"][out_cp] - metrics_m[mb]["r_sys"][out_cp]).sum())
                    tot_sum_orth = float((metrics_m[ma]["r_sys_orth"] - metrics_m[mb]["r_sys_orth"]).sum())
                    out_sum_orth = float((metrics_m[ma]["r_sys_orth"][out_cp] - metrics_m[mb]["r_sys_orth"][out_cp]).sum())
                    entry["out_cp_share_r_sys"] = float(out_sum_sys / tot_sum_sys) if abs(tot_sum_sys) > 1e-9 else 0.0
                    entry["out_cp_share_r_sys_orth"] = float(out_sum_orth / tot_sum_orth) if abs(tot_sum_orth) > 1e-9 else 0.0
                    hct_aud[fam][cid] = entry
                    p_orth_list.append(entry["registered_r_sys_orth"]["p_raw"])
                adj_orth = holm_bonferroni(p_orth_list)
                for cid, ph in zip(ids_list, adj_orth):
                    hct_aud[fam][cid]["registered_r_sys_orth"]["p_holm"] = float(ph)

        pc_res = None
        if ds != "replogle_k562_gwps_cpx_ood":
            pc_res = per_complex_analysis(
                genes, fold_ids, obs, metrics_m, preds, cpx_names, cpx_members, min_tested_subunits=5
            )

        nc = model_summaries["no_change"]["featured_all"]
        m2 = model_summaries["cpx_vs_rest_2block_idf_selfDO"]["featured_all"]
        print(
            f"  [{ds}] n={len(genes)} (inCP={int(in_cp.sum())}) | no_change r_sys={nc['r_sys']:.4f}, orth={nc['r_sys_orth']:.4f} | "
            f"2blkIDF r_sys={m2['r_sys']:.4f}, orth={m2['r_sys_orth']:.4f} ({time.time() - t_s:.1f}s)",
            flush=True,
        )
        return ds, scr_res, hct_aud, pc_res

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(4, len(screens_to_run))) as ex:
        for ds, scr_res, hct_aud, pc_res in ex.map(_run_one_screen, screens_to_run):
            report["screens"][ds] = scr_res
            if hct_aud is not None:
                report["hct116_registered_audit"] = hct_aud
            if pc_res is not None:
                report["per_complex"][ds] = pc_res

    # Across-screen Holm-Bonferroni for core contrasts (5 active screens on featured_all and full_all)
    active_5 = [
        ds for ds in (
            "replogle_k562_essential",
            "replogle_rpe1_essential",
            "nadig_hepg2",
            "nadig_jurkat",
            "replogle_k562_gwps",
        )
        if ds in report["screens"]
    ]
    for cid, _, _ in core_contrasts:
        for scope_name in ("featured_all", "featured_in_cp", "featured_out_cp", "featured_has_cpx", "featured_no_cpx", "full_all", "full_in_cp", "full_out_cp"):
            for mkey in ("r_sys", "r_sys_orth"):
                avail = [
                    ds for ds in active_5
                    if cid in report["screens"][ds]["contrasts"]
                    and scope_name in report["screens"][ds]["contrasts"][cid]["scopes"]
                ]
                if not avail:
                    continue
                pvals = [report["screens"][ds]["contrasts"][cid]["scopes"][scope_name][mkey]["p_raw"] for ds in avail]
                adj = holm_bonferroni(pvals)
                for ds, ph in zip(avail, adj):
                    report["screens"][ds]["contrasts"][cid]["scopes"][scope_name][mkey]["p_holm_active5"] = float(ph)

    if (not args.hct116_only) and args.presage_work_dir.exists():
        print("\n--- Auditing Official Genentech/PRESAGE CSVs (r_sys_orth) ---", flush=True)
        report["official_presage_audit"] = audit_official_presage(args.presage_work_dir, gene_to_cpx, cpx_members_set)

    out_json = CONF_DIR / ("endpoint_audit_hct116_only.json" if args.hct116_only else "endpoint_audit_summary.json")
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
