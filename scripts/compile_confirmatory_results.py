"""Compile all Confirmatory Evaluation results (Step 6) across CKG-Pert, Ablations,
GEARS, scGPT, lpm_selftrained, PRESAGE (KRR & NN), TxPert (Exphormer-MG), and
PertAdapt (GB.Cell-3M).

Performs strict 1-to-1 perturbation alignment assertions across every model family,
computes paired gene-cluster bootstrap 95% CIs (n_boot=5000, seed=20261208) and
two-sided cluster sign-flip permutation p-values with Holm-Bonferroni correction,
and writes:
  - ckg-perturb/results/confirmatory/master_confirmatory_stats.json
  - ckg-perturb/results/confirmatory/MASTER_CONFIRMATORY_REPORT.md
  - paper/ckg/gen_confirmatory_macros.tex
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.metrics import paired_gene_bootstrap, paired_gene_signflip_p, holm_bonferroni

PATHS = get_paths()
CONF_DIR = PATHS.results_dir / "confirmatory"
MACRO_OUT = PATHS.paper_ckg_dir / "gen_confirmatory_macros.tex"
MACRO_OUT.parent.mkdir(parents=True, exist_ok=True)

MAIN_DATASETS = [
    "replogle_k562_essential",
    "replogle_rpe1_essential",
    "nadig_hepg2",
    "nadig_jurkat",
    "replogle_k562_gwps",
]
ALL_DATASETS = MAIN_DATASETS + ["replogle_k562_gwps_cpx_ood"]
PERTADAPT_DATASETS = [
    "replogle_k562_essential",
    "replogle_rpe1_essential",
    "nadig_hepg2",
    "nadig_jurkat",
]
METRIC_KEYS = ("r_sys", "r_sys20", "r_delta", "centroid_acc", "retrieval", "l2", "top20_mse")

DS_SHORT = {
    "replogle_k562_essential": "K562",
    "replogle_rpe1_essential": "RPE1",
    "nadig_hepg2": "HepG2",
    "nadig_jurkat": "Jurkat",
    "replogle_k562_gwps": "GWPS",
    "replogle_k562_gwps_cpx_ood": "GWPSOOD",
}


def load_all_models_for_dataset(ds: str) -> Tuple[List[str], np.ndarray, np.ndarray, Dict[str, Dict[str, np.ndarray]], Dict[str, dict]]:
    """Load and verify exact 1-to-1 perturbation alignment across all available model files."""
    ckg_npz = np.load(CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz", allow_pickle=True)
    ckg_json = json.loads((CONF_DIR / f"ckg_confirmatory_{ds}.json").read_text())
    genes = [str(g) for g in ckg_npz["genes"].tolist()]
    fold_ids = ckg_npz["fold_ids"]
    no_cpx = ckg_npz["no_cpx_mask"].astype(bool)
    has_cpx = ckg_npz["has_cpx_mask"].astype(bool) if "has_cpx_mask" in ckg_npz.files else (~no_cpx)

    models: Dict[str, Dict[str, np.ndarray]] = {}
    meta: Dict[str, dict] = {"ckg": ckg_json}

    def ingest_npz(path: Path, prefix: str = ""):
        if not path.exists():
            return
        z = np.load(path, allow_pickle=True)
        g2 = [str(g) for g in z["genes"].tolist()]
        assert g2 == genes, f"Gene mismatch in {path.name}: len {len(g2)} vs {len(genes)}"
        assert np.array_equal(z["fold_ids"], fold_ids), f"Fold ID mismatch in {path.name}"
        assert np.array_equal(z["no_cpx_mask"].astype(bool), no_cpx), f"no_cpx mismatch in {path.name}"
        for k in z.files:
            if "__" not in k:
                continue
            vname, mk = k.rsplit("__", 1)
            if mk not in METRIC_KEYS:
                continue
            full_name = f"{prefix}{vname}"
            models.setdefault(full_name, {})[mk] = z[k].astype(np.float64)

    ingest_npz(CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz")
    for fname, tag in [
        (f"gears_scgpt_confirmatory_{ds}_per_pert.npz", "gears_scgpt"),
        (f"presage_krr_confirmatory_{ds}_per_pert.npz", "presage_krr"),
        (f"presage_nn_confirmatory_{ds}_per_pert.npz", "presage_nn"),
        (f"txpert_confirmatory_{ds}_per_pert.npz", "txpert"),
        (f"pertadapt_confirmatory_{ds}_per_pert.npz", "pertadapt"),
    ]:
        p = CONF_DIR / fname
        if p.exists():
            ingest_npz(p)
            jp = CONF_DIR / fname.replace("_per_pert.npz", ".json")
            if jp.exists():
                meta[tag] = json.loads(jp.read_text())

    return genes, no_cpx, has_cpx, models, meta


def paired_contrast(
    models: Dict[str, Dict[str, np.ndarray]],
    genes: List[str],
    model_a: str,
    model_b: str,
    metric: str = "r_sys",
    mask: np.ndarray | None = None,
) -> dict | None:
    if model_a not in models or model_b not in models:
        return None
    va = models[model_a][metric]
    vb = models[model_b][metric]
    if mask is not None:
        idx = np.where(mask)[0]
        va, vb = va[idx], vb[idx]
        g_sub = [genes[i] for i in idx]
    else:
        g_sub = genes
    boot = paired_gene_bootstrap(va, vb, g_sub, n_boot=5000, seed=20261208)
    pval = paired_gene_signflip_p(va, vb, g_sub, n_perm=10000, seed=20261208)
    return {
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        **boot,
        "p_raw": pval,
    }


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<1e-4"
    if p < 1e-3:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main():
    all_loaded = {}
    for ds in ALL_DATASETS:
        p = CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz"
        if not p.exists():
            print(f"[SKIP] Missing {p}")
            continue
        all_loaded[ds] = load_all_models_for_dataset(ds)

    # 1. Summary matrix across every dataset & available model
    summary_by_ds: Dict[str, Dict[str, dict]] = {}
    for ds, (genes, no_cpx, has_cpx, models, meta) in all_loaded.items():
        summary_by_ds[ds] = {
            "_counts": {
                "n_obs": len(genes),
                "n_unique_genes": len(set(genes)),
                "n_no_cpx": int(no_cpx.sum()),
                "n_has_cpx": int(has_cpx.sum()),
            }
        }
        for mname, md in sorted(models.items()):
            summary_by_ds[ds][mname] = {
                "all": {mk: float(np.mean(md[mk])) for mk in METRIC_KEYS},
                "no_cpx": {mk: float(np.mean(md[mk][no_cpx])) for mk in METRIC_KEYS} if no_cpx.any() else {},
                "has_cpx": {mk: float(np.mean(md[mk][has_cpx])) for mk in METRIC_KEYS} if has_cpx.any() else {},
            }

    # 2. Pre-registered Hypothesis Tests (H1-H5) with Holm-Bonferroni correction across datasets
    contrast_specs = [
        # H1: Relation-typed CKG vs untyped GO, flat-table comparator, and shuffled control
        ("H1a_CKG_vs_UntypedGO", "ckg_pert", "untyped_go_krr", "r_sys", "all", ALL_DATASETS),
        ("H1b_CKGnoDO_vs_FlatVI", "ckg_pert_no_selfdo", "flat_goplus_vi", "r_sys", "all", ALL_DATASETS),
        ("H1c_CKG_vs_Shuffled", "ckg_pert", "shuffled_ckg", "r_sys", "all", ALL_DATASETS),
        # H2: Mechanistic ablations (GO-Plus definitions, Proposition 1 VI, do(g down))
        ("H2a_GOPlus_vs_GOobo_all", "ckg_pert_no_selfdo", "mkl_go_obo_vi", "r_sys", "all", ALL_DATASETS),
        ("H2a_GOPlus_vs_GOobo_noCPX", "ckg_pert_no_selfdo", "mkl_go_obo_vi", "r_sys", "no_cpx", ALL_DATASETS),
        ("H2b_VI_vs_noVI", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys", "all", ALL_DATASETS),
        ("H2c_selfDO_gain_rsys", "ckg_pert", "ckg_pert_no_selfdo", "r_sys", "all", ALL_DATASETS),
        ("H2c_selfDO_gain_rsys20", "ckg_pert", "ckg_pert_no_selfdo", "r_sys20", "all", ALL_DATASETS),
        ("H2c_selfDO_gain_top20mse", "ckg_pert", "ckg_pert_no_selfdo", "top20_mse", "all", ALL_DATASETS),
        # H3: CKG-Pert vs published SOTA baselines
        ("H3a_CKG_vs_LPM", "ckg_pert", "lpm_selftrained", "r_sys", "all", MAIN_DATASETS),
        ("H3b_CKG_vs_GEARS", "ckg_pert", "gears", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"]),
        ("H3c_CKG_vs_scGPT", "ckg_pert", "scgpt", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"]),
        ("H3d_CKG_vs_TxPert_GO", "ckg_pert", "TxPert_GO_untyped", "r_sys", "all", MAIN_DATASETS),
        ("H3e_CKG_vs_TxPert_MG", "ckg_pert", "TxPert_MG_STRING_untypedGO", "r_sys", "all", MAIN_DATASETS),
        ("H3f_CKG_vs_PertAdapt_GO_rsys", "ckg_pert", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS),
        ("H3f_CKG_vs_PertAdapt_GO_top20mse", "ckg_pert", "PertAdapt_GO_untyped", "top20_mse", "all", PERTADAPT_DATASETS),
        ("H3g_CKG_vs_PRESAGE_NN_K35", "ckg_pert", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS),
        ("H3h_CKG_vs_PRESAGE_NN_F40", "ckg_pert", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS),
        # H4: Plug-in CKG upgrade across ALL THREE published SOTA neural architectures
        ("H4a_TxPert_CKG_vs_GO", "TxPert_CKG_only", "TxPert_GO_untyped", "r_sys", "all", MAIN_DATASETS),
        ("H4b_TxPert_MG_CKGDO_vs_MG_GO", "TxPert_MG_STRING_CKG_selfDO", "TxPert_MG_STRING_untypedGO", "r_sys", "all", MAIN_DATASETS),
        ("H4c_PRESAGE_MSigDB_plusCKG", "NN_PRESAGE_MSigDB_GO_plus_CKG", "NN_PRESAGE_MSigDB_GO", "r_sys", "all", MAIN_DATASETS),
        ("H4d_PRESAGE_K35_plusCKG", "NN_PRESAGE_Knowledge_35_plus_CKG", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS),
        ("H4e_PRESAGE_K35_plusCKGDO", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS),
        ("H4f_PRESAGE_F40_plusCKG", "NN_PRESAGE_Full_40_plus_CKG", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS),
        ("H4g_PRESAGE_F40_plusCKGDO", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS),
        ("H4h_PertAdapt_CKG_vs_GO_rsys", "PertAdapt_CKG", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS),
        ("H4i_PertAdapt_CKGDO_vs_GO_rsys", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS),
        ("H4j_PertAdapt_CKGDO_vs_GO_top20mse", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "top20_mse", "all", PERTADAPT_DATASETS),
        # H5: Fusion with STRING and Track B cross-screen Perturb-seq
        ("H5a_STRING_CKG_vs_STRING_GO", "string_plus_ckg_pert", "string_plus_untyped_go", "r_sys", "all", MAIN_DATASETS),
        ("H5b_TrackB_plusCKG_vs_TrackB", "track_b_other_plus_ckg_pert", "track_b_other_only", "r_sys", "all", MAIN_DATASETS),
    ]

    contrasts_out: Dict[str, Dict[str, dict]] = {}
    for cname, ma, mb, metric, stratum, ds_list in contrast_specs:
        per_ds = {}
        raw_ps = []
        valid_ds = []
        for ds in ds_list:
            if ds not in all_loaded:
                continue
            genes, no_cpx, _has_cpx, models, _meta = all_loaded[ds]
            mask = no_cpx if stratum == "no_cpx" else None
            res = paired_contrast(models, genes, ma, mb, metric=metric, mask=mask)
            if res is not None:
                per_ds[ds] = res
                raw_ps.append(res["p_raw"])
                valid_ds.append(ds)
        adj_ps = holm_bonferroni(raw_ps)
        for ds, ap in zip(valid_ds, adj_ps):
            per_ds[ds]["p_holm"] = ap
        contrasts_out[cname] = {
            "model_a": ma,
            "model_b": mb,
            "metric": metric,
            "stratum": stratum,
            "per_dataset": per_ds,
        }

    # Save master JSON
    master = {"summary": summary_by_ds, "contrasts": contrasts_out}
    (CONF_DIR / "master_confirmatory_stats.json").write_text(json.dumps(master, indent=2))

    # Build human-readable Markdown report
    lines = ["# Master Confirmatory Report (CONFIRMATORY_CONTRACT v1.0.0)\n"]
    lines.append("## 1. Primary Benchmark Table ($r_{\\mathrm{sys}}$ across all 5 confirmatory benchmarks + Complex-Held-Out OOD)\n")
    key_models = [
        "train_mean",
        "shuffled_ckg",
        "scgpt",
        "gears",
        "lpm_selftrained",
        "untyped_go_krr",
        "flat_goplus_vi",
        "mkl_go_obo_vi",
        "mkl_goplus_no_vi",
        "ckg_pert_no_selfdo",
        "ckg_pert",
        "TxPert_GO_untyped",
        "TxPert_CKG_only",
        "TxPert_CKG_only_selfDO",
        "TxPert_MG_STRING_untypedGO",
        "TxPert_MG_STRING_CKG_selfDO",
        "PertAdapt_GO_untyped",
        "PertAdapt_CKG",
        "PertAdapt_CKG_selfDO",
        "PertAdapt_Shuffled_CKG",
        "NN_PRESAGE_MSigDB_GO",
        "NN_PRESAGE_MSigDB_GO_plus_CKG",
        "NN_PRESAGE_Knowledge_35",
        "NN_PRESAGE_Knowledge_35_plus_CKG",
        "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO",
        "NN_PRESAGE_Full_40",
        "NN_PRESAGE_Full_40_plus_CKG",
        "NN_PRESAGE_Full_40_plus_CKG_selfDO",
        "KRR_PRESAGE_Knowledge_35",
        "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO",
        "KRR_PRESAGE_Full_40",
        "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
        "string_only",
        "string_plus_untyped_go",
        "string_plus_ckg_pert",
        "track_b_other_only",
        "track_b_other_plus_ckg_pert",
    ]
    hdr = "| Model | " + " | ".join(DS_SHORT[d] for d in ALL_DATASETS) + " |"
    sep = "|---|" + "|".join(["---:" for _ in ALL_DATASETS]) + "|"
    lines.append(hdr)
    lines.append(sep)
    for km in key_models:
        vals = []
        any_present = False
        for d in ALL_DATASETS:
            if d in summary_by_ds and km in summary_by_ds[d]:
                vals.append(f"{summary_by_ds[d][km]['all']['r_sys']:.4f}")
                any_present = True
            else:
                vals.append("--")
        if any_present:
            lines.append(f"| `{km}` | " + " | ".join(vals) + " |")

    lines.append("\n## 2. Paired Gene-Cluster Bootstrap 95% CIs & Holm-Bonferroni p-values (H1–H5)\n")
    lines.append("| Hypothesis / Contrast | Metric | Stratum | " + " | ".join(DS_SHORT[d] for d in ALL_DATASETS) + " |")
    lines.append("|---|---|---|" + "|".join(["---:" for _ in ALL_DATASETS]) + "|")
    for cname, info in contrasts_out.items():
        cells = []
        for d in ALL_DATASETS:
            r = info["per_dataset"].get(d)
            if r is None:
                cells.append("--")
            else:
                cells.append(f"{r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] (p={fmt_p(r['p_holm'])})")
        lines.append(f"| `{cname}` | {info['metric']} | {info['stratum']} | " + " | ".join(cells) + " |")

    (CONF_DIR / "MASTER_CONFIRMATORY_REPORT.md").write_text("\n".join(lines) + "\n")

    # Generate LaTeX lookup macros via \csname (safe for digits/underscores in names)
    mlines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py — DO NOT EDIT BY HAND",
        "\\newcommand{\\ckgval}[1]{\\csname ckgval@#1\\endcsname}",
    ]
    for ds, dmap in summary_by_ds.items():
        dtag = DS_SHORT[ds]
        cnt = dmap["_counts"]
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_obs\\endcsname{{{cnt['n_obs']:,}}}")
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_genes\\endcsname{{{cnt['n_unique_genes']:,}}}")
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_no_cpx\\endcsname{{{cnt['n_no_cpx']:,}}}")
        for mname, md in dmap.items():
            if mname.startswith("_") or mname.endswith("_ens"):
                continue
            for mk in ("r_sys", "r_sys20", "r_delta", "centroid_acc", "retrieval", "l2", "top20_mse"):
                v = md["all"][mk]
                fmt = f"{v:.3f}" if mk == "l2" else f"{v:.4f}"
                mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.{mname}.{mk}\\endcsname{{{fmt}}}")
            if md["no_cpx"]:
                mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.{mname}.no_cpx.r_sys\\endcsname{{{md['no_cpx']['r_sys']:.4f}}}")
    MACRO_OUT.parent.mkdir(parents=True, exist_ok=True)
    MACRO_OUT.write_text("\n".join(mlines) + "\n")

    # Auto-generate Table 1 (Master 5-benchmark SOTA comparison: r_sys and top-20 DE MSE)
    # Programmatically bold ONLY the true best displayed value(s) per column within standalone
    # models (group="standalone") and within plug-in/fused models (group="fused").
    t1_rows = [
        ("Constant train mean", "train_mean", "standalone"),
        ("Curveball-shuffled CKG", "shuffled_ckg", "standalone"),
        ("scGPT (frozen, mean fallback)", "scgpt", "standalone"),
        ("GEARS (frozen)", "gears", "standalone"),
        ("LPM co-expression (self-trained)", "lpm_selftrained", "standalone"),
        ("Untyped GO KRR", "untyped_go_krr", "standalone"),
        ("Flat GO-Plus + VI (same facts)", "flat_goplus_vi", "standalone"),
        ("TxPert (untyped GO)", "TxPert_GO_untyped", "standalone"),
        ("TxPert + CKG + $\\mathrm{do}(g\\downarrow)$", "TxPert_CKG_only_selfDO", "standalone"),
        ("TxPert-MG (STRING + GO)", "TxPert_MG_STRING_untypedGO", "standalone"),
        ("TxPert-MG (STRING + CKG + $\\mathrm{do}$)", "TxPert_MG_STRING_CKG_selfDO", "standalone"),
        ("PertAdapt (GB.Cell-3M, GO)", "PertAdapt_GO_untyped", "standalone"),
        ("PertAdapt (GB.Cell-3M, CKG + $\\mathrm{do}$)", "PertAdapt_CKG_selfDO", "standalone"),
        ("PRESAGE NN (Knowledge 35)", "NN_PRESAGE_Knowledge_35", "standalone"),
        ("PRESAGE NN (Full 40)", "NN_PRESAGE_Full_40", "standalone"),
        ("CKG-Pert (standalone)", "ckg_pert", "standalone"),
        ("PRESAGE NN (K35 + CKG + $\\mathrm{do}$)", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "fused"),
        ("PRESAGE NN (F40 + CKG + $\\mathrm{do}$)", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "fused"),
        ("PRESAGE KRR (F40 + CKG + $\\mathrm{do}$)", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "fused"),
        ("STRING + CKG-Pert", "string_plus_ckg_pert", "fused"),
        ("Cross-screen (Track B) only", "track_b_other_only", "fused"),
        ("Cross-screen + CKG-Pert", "track_b_other_plus_ckg_pert", "fused"),
    ]
    best_rs: Dict[Tuple[str, str], float] = {}
    best_tm: Dict[Tuple[str, str], float] = {}
    for grp in ("standalone", "fused"):
        grp_keys = [mk for _, mk, g in t1_rows if g == grp]
        for ds in MAIN_DATASETS:
            rs_vals = [round(summary_by_ds[ds][mk]["all"]["r_sys"], 3) for mk in grp_keys if mk in summary_by_ds.get(ds, {})]
            tm_vals = [round(summary_by_ds[ds][mk]["all"]["top20_mse"], 3) for mk in grp_keys if mk in summary_by_ds.get(ds, {})]
            if rs_vals:
                best_rs[(grp, ds)] = max(rs_vals)
            if tm_vals:
                best_tm[(grp, ds)] = min(tm_vals)

    t1_lines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        "\\caption{Confirmatory Perturb-seq benchmark across five human screens. Each cell reports perturbation-specific residual correlation $r_{\\mathrm{sys}}$ ($\\uparrow$) and top-20 differentially expressed mean squared error (top-20 DE MSE, $\\downarrow$, in parentheses). Nadig HepG2 and Jurkat use pre-May-2024 GO-Plus and GAF cutoffs; neural architectures report three-seed means. Bold marks the best value per column among standalone models (upper sections) and among plug-in or fused models (lower sections).\\label{tab:master}}",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "Model & K562 ess ($n{=}544$) & RPE1 ess ($n{=}768$) & HepG2 ($n{=}2{,}160$) & Jurkat ($n{=}2{,}270$) & K562 GWPS ($n{=}3{,}646$) \\\\",
        "\\midrule",
    ]
    mid_breaks = {"flat_goplus_vi", "PertAdapt_CKG_selfDO", "ckg_pert", "KRR_PRESAGE_Full_40_plus_CKG_selfDO"}
    for lbl, mkey, grp in t1_rows:
        cells = []
        for ds in MAIN_DATASETS:
            md = summary_by_ds.get(ds, {}).get(mkey)
            if md is None:
                cells.append("--")
            else:
                rs = md["all"]["r_sys"]
                tm = md["all"]["top20_mse"]
                rs_s = f"{rs:.3f}"
                tm_s = f"({tm:.3f})"
                if round(rs, 3) >= best_rs.get((grp, ds), 999.0) - 1e-9:
                    rs_s = f"\\textbf{{{rs_s}}}"
                if round(tm, 3) <= best_tm.get((grp, ds), -999.0) + 1e-9:
                    tm_s = f"\\textbf{{{tm_s}}}"
                cells.append(f"{rs_s} {tm_s}")
        t1_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        if mkey in mid_breaks:
            t1_lines.append("\\midrule")
    t1_lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
    ]
    (MACRO_OUT.parent / "gen_table1_master.tex").write_text("\n".join(t1_lines) + "\n")

    # Auto-generate Table 2 (Pre-registered paired contrasts H1-H5 with Holm-Bonferroni stars + 95% CIs)
    def sig_stars(p: float) -> str:
        if p < 0.001:
            return "$^{***}$"
        if p < 0.01:
            return "$^{**}$"
        if p < 0.05:
            return "$^{*}$"
        return ""

    t2_rows = [
        ("H1a: CKG-Pert vs Untyped GO", "H1a_CKG_vs_UntypedGO"),
        ("H1b: CKG (no do) vs Flat+VI", "H1b_CKGnoDO_vs_FlatVI"),
        ("H2a: GO-Plus vs go.obo MKL", "H2a_GOPlus_vs_GOobo_all"),
        ("H2b: Prop. 1 VI vs IDF", "H2b_VI_vs_noVI"),
        ("H2c: Explicit $\\mathrm{do}(g\\downarrow)$ ($r_{\\mathrm{sys}}$)", "H2c_selfDO_gain_rsys"),
        ("H2c: Explicit $\\mathrm{do}(g\\downarrow)$ ($r_{\\mathrm{sys20}}$)", "H2c_selfDO_gain_rsys20"),
        ("H3g: CKG vs PRESAGE (K35)", "H3g_CKG_vs_PRESAGE_NN_K35"),
        ("H3h: CKG vs PRESAGE (F40)", "H3h_CKG_vs_PRESAGE_NN_F40"),
        ("H4a: TxPert CKG vs GO", "H4a_TxPert_CKG_vs_GO"),
        ("H4b: TxPert-MG CKG+do vs GO", "H4b_TxPert_MG_CKGDO_vs_MG_GO"),
        ("H4e: PRESAGE K35+CKG+do", "H4e_PRESAGE_K35_plusCKGDO"),
        ("H4g: PRESAGE F40+CKG+do", "H4g_PRESAGE_F40_plusCKGDO"),
        ("H4i: PertAdapt CKG+do ($r_{\\mathrm{sys}}$)", "H4i_PertAdapt_CKGDO_vs_GO_rsys"),
        ("H4j: PertAdapt CKG+do (top-20 MSE)", "H4j_PertAdapt_CKGDO_vs_GO_top20mse"),
        ("H5a: STRING+CKG vs +GO", "H5a_STRING_CKG_vs_STRING_GO"),
        ("H5b: Track B+CKG vs Track B", "H5b_TrackB_plusCKG_vs_TrackB"),
    ]
    def short_ci(x: float) -> str:
        s = f"{x:+.3f}"
        return s.replace("+0.", "+.").replace("-0.", "-.")

    t2_lines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        "\\caption{Pre-registered confirmatory paired contrasts (H1--H5). Entries give paired difference $\\Delta$ with 95\\% gene-cluster bootstrap intervals (5{,}000 resamples) and Holm--Bonferroni adjusted two-sided sign-flip permutation significance ($^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$). All rows report $\\Delta r_{\\mathrm{sys}}$ unless noted.\\label{tab:contrasts}}",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "Pre-registered contrast & K562 ess & RPE1 ess & HepG2 & Jurkat & K562 GWPS & GWPS OOD \\\\",
        "\\midrule",
    ]
    t2_breaks = {"H1b_CKGnoDO_vs_FlatVI", "H2c_selfDO_gain_rsys20", "H3h_CKG_vs_PRESAGE_NN_F40", "H4j_PertAdapt_CKGDO_vs_GO_top20mse"}
    for lbl, ckey in t2_rows:
        per_ds = contrasts_out.get(ckey, {}).get("per_dataset", {})
        cells = []
        for ds in ALL_DATASETS:
            r = per_ds.get(ds)
            if r is None:
                cells.append("--")
            else:
                st = sig_stars(r["p_holm"])
                cells.append(f"{r['delta']:+.3f}{st}\\,[{short_ci(r['ci_lo'])},{short_ci(r['ci_hi'])}]")
        t2_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        if ckey in t2_breaks:
            t2_lines.append("\\midrule")
    t2_lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
    ]
    (MACRO_OUT.parent / "gen_table2_ablations.tex").write_text("\n".join(t2_lines) + "\n")
    print(f"Wrote {CONF_DIR / 'master_confirmatory_stats.json'}, {CONF_DIR / 'MASTER_CONFIRMATORY_REPORT.md'}, {MACRO_OUT}, gen_table1_master.tex, and gen_table2_ablations.tex")


if __name__ == "__main__":
    main()
