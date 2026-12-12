"""Compile all Perturb-seq benchmark results across CKG-Pert, surgical ablations,
GEARS, scGPT, two-sided LPM, GenePert, 5-head GATPool PRESAGE (NN & leak-free KRR),
TxPert (Exphormer-MG), PertAdapt (GB.Cell-3M), and prospective X-Atlas/Orion HEK293T.

Uses Complex Portal connected-component cluster inference across all screens,
per-seed paired delta standard deviations for neural architectures, and global
Holm-Bonferroni correction across the declared primary test family.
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


def load_all_models_for_dataset(ds: str):
    """Load and verify exact 1-to-1 perturbation alignment across all available model files."""
    ckg_npz = np.load(CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz", allow_pickle=True)
    ckg_json = json.loads((CONF_DIR / f"ckg_confirmatory_{ds}.json").read_text())
    genes = [str(g) for g in ckg_npz["genes"].tolist()]
    fold_ids = ckg_npz["fold_ids"]
    no_cpx = ckg_npz["no_cpx_mask"].astype(bool)
    has_cpx = ckg_npz["has_cpx_mask"].astype(bool) if "has_cpx_mask" in ckg_npz.files else (~no_cpx)
    untouched = ckg_npz["untouched_mask"].astype(bool) if "untouched_mask" in ckg_npz.files else (fold_ids == 0)
    comp_ids = (
        [str(c) for c in ckg_npz["component_ids"].tolist()]
        if "component_ids" in ckg_npz.files
        else genes
    )
    # Use Complex Portal connected-component clusters on CPX-OOD (R1.16), gene clusters elsewhere
    clusters = comp_ids if ds == "replogle_k562_gwps_cpx_ood" else genes

    models: Dict[str, Dict[str, np.ndarray]] = {}
    seed_models: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    meta: Dict[str, dict] = {"ckg": ckg_json}

    def ingest_npz(path: Path):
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
            parts = k.split("__")
            if len(parts) == 3 and parts[1].startswith("seed"):
                vname, stag, mk = parts
                if mk not in METRIC_KEYS:
                    continue
                sd = int(stag.replace("seed", ""))
                seed_models.setdefault(vname, {}).setdefault(sd, {})[mk] = z[k].astype(np.float64)
            else:
                vname, mk = k.rsplit("__", 1)
                if mk not in METRIC_KEYS:
                    continue
                models.setdefault(vname, {})[mk] = z[k].astype(np.float64)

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

    return {
        "genes": genes,
        "clusters": clusters,
        "fold_ids": fold_ids,
        "no_cpx": no_cpx,
        "has_cpx": has_cpx,
        "untouched": untouched,
        "models": models,
        "seed_models": seed_models,
        "meta": meta,
    }


def paired_contrast(
    ds_bundle: dict,
    model_a: str,
    model_b: str,
    metric: str = "r_sys",
    mask: np.ndarray | None = None,
    n_boot: int = 5000,
    n_perm: int = 10000,
) -> dict | None:
    models = ds_bundle["models"]
    seed_models = ds_bundle["seed_models"]
    clusters = ds_bundle["clusters"]
    if model_a not in models or model_b not in models:
        return None
    va = models[model_a][metric]
    vb = models[model_b][metric]
    if mask is not None:
        idx = np.where(mask)[0]
        va, vb = va[idx], vb[idx]
        c_sub = [clusters[i] for i in idx]
    else:
        idx = np.arange(len(va))
        c_sub = clusters
    boot = paired_gene_bootstrap(va, vb, c_sub, n_boot=n_boot, seed=20261208)
    pval = paired_gene_signflip_p(va, vb, c_sub, n_perm=n_perm, seed=20261208)
    out = {
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "n_obs": int(len(idx)),
        "n_clusters": int(len(set(c_sub))),
        **boot,
        "p_raw": pval,
    }
    # Compute per-seed paired deltas when at least one model has per-seed vectors (R1.16)
    sa = seed_models.get(model_a)
    sb = seed_models.get(model_b)
    if sa or sb:
        seeds = sorted(set(sa.keys()) & set(sb.keys())) if (sa and sb) else sorted((sa or sb).keys())
        s_deltas = []
        for sd in seeds:
            a_s = sa[sd][metric][idx] if (sa and sd in sa) else va
            b_s = sb[sd][metric][idx] if (sb and sd in sb) else vb
            s_deltas.append(float(np.mean(a_s - b_s)))
        if s_deltas:
            out["seed_deltas"] = s_deltas
            out["seed_delta_mean"] = float(np.mean(s_deltas))
            out["seed_delta_sd"] = float(np.std(s_deltas, ddof=1)) if len(s_deltas) > 1 else 0.0
    return out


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

    # 1. Summary matrix across every dataset, slice (all / untouched / no_cpx / has_cpx), and model
    summary_by_ds: Dict[str, Dict[str, dict]] = {}
    for ds, b in all_loaded.items():
        genes = b["genes"]
        clusters = b["clusters"]
        no_cpx = b["no_cpx"]
        has_cpx = b["has_cpx"]
        unt = b["untouched"]
        unt_genes = [g for g, u in zip(genes, unt) if u]
        summary_by_ds[ds] = {
            "_counts": {
                "n_obs": len(genes),
                "n_unique_genes": len(set(genes)),
                "n_clusters": len(set(clusters)),
                "n_untouched": int(unt.sum()),
                "n_untouched_unique_genes": len(set(unt_genes)),
                "n_no_cpx": int(no_cpx.sum()),
                "n_has_cpx": int(has_cpx.sum()),
            }
        }
        for mname, md in sorted(b["models"].items()):
            entry = {
                "all": {mk: float(np.mean(md[mk])) for mk in METRIC_KEYS},
                "untouched": {mk: float(np.mean(md[mk][unt])) for mk in METRIC_KEYS} if unt.any() else {},
                "no_cpx": {mk: float(np.mean(md[mk][no_cpx])) for mk in METRIC_KEYS} if no_cpx.any() else {},
                "has_cpx": {mk: float(np.mean(md[mk][has_cpx])) for mk in METRIC_KEYS} if has_cpx.any() else {},
            }
            if mname in b["seed_models"]:
                sm = b["seed_models"][mname]
                seeds = sorted(sm.keys())
                entry["seed_sd_all"] = {
                    mk: float(np.std([np.mean(sm[sd][mk]) for sd in seeds], ddof=1)) if len(seeds) > 1 else 0.0
                    for mk in METRIC_KEYS
                }
                entry["seed_sd_untouched"] = {
                    mk: float(np.std([np.mean(sm[sd][mk][unt]) for sd in seeds], ddof=1)) if len(seeds) > 1 else 0.0
                    for mk in METRIC_KEYS
                }
            summary_by_ds[ds][mname] = entry

    # 2. Exact Contract-to-Analysis Hypothesis Contrasts (H1-H5 primary + S1/E1-E2 surgical/exploratory)
    # Tuple: (name, model_a, model_b, metric, stratum, ds_list, is_primary_contract_family)
    contrast_specs = [
        # --- H1: Relation-typed CKG vs Untyped GO, Flat concat+VI, Random 7-group MKL, Complex-only ---
        ("H1a_CKG_vs_UntypedGO_rsys", "ckg_pert", "untyped_go_krr", "r_sys", "all", ALL_DATASETS, True),
        ("H1a_CKG_vs_UntypedGO_rsys20", "ckg_pert", "untyped_go_krr", "r_sys20", "all", ALL_DATASETS, True),
        ("H1a_CKG_vs_UntypedGO_rdelta", "ckg_pert", "untyped_go_krr", "r_delta", "all", ALL_DATASETS, True),
        ("H1a_CKG_vs_UntypedGO_l2", "ckg_pert", "untyped_go_krr", "l2", "all", ALL_DATASETS, True),
        ("H1a_CKG_vs_UntypedGODO_rsys", "ckg_pert", "untyped_go_krr_selfDO", "r_sys", "all", ALL_DATASETS, False),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys", "ckg_pert_no_selfdo", "flat_concat_vi", "r_sys", "all", ALL_DATASETS, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys20", "ckg_pert_no_selfdo", "flat_concat_vi", "r_sys20", "all", ALL_DATASETS, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rdelta", "ckg_pert_no_selfdo", "flat_concat_vi", "r_delta", "all", ALL_DATASETS, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_l2", "ckg_pert_no_selfdo", "flat_concat_vi", "l2", "all", ALL_DATASETS, True),
        ("H1b_CKGnoDO_vs_FlatLegacyVI_rsys", "ckg_pert_no_selfdo", "flat_goplus_vi", "r_sys", "all", ALL_DATASETS, False),
        ("S1a_CKGnoDO_vs_Rand7MKL_rsys", "ckg_pert_no_selfdo", "random_7group_mkl_vi", "r_sys", "all", ALL_DATASETS, False),
        ("S1b_CKGnoDO_vs_BlockNormEq_rsys", "ckg_pert_no_selfdo", "flat_concat_blocknorm_equal", "r_sys", "all", ALL_DATASETS, False),
        ("S1c_CKGnoDO_vs_ComplexOnly_rsys", "ckg_pert_no_selfdo", "complex_only_vi", "r_sys", "all", ALL_DATASETS, False),
        ("S1d_CKGnoDO_vs_CpxDirectGO_rsys", "ckg_pert_no_selfdo", "cpx_plus_direct_go_vi", "r_sys", "all", ALL_DATASETS, False),
        # --- H2: Mechanistic ablations (True go.obo without ldefs, VI weighting, explicit do(g down), top-1000 VI) ---
        ("H2a_GOPlus_vs_TrueGOobo_rsys", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys", "all", ALL_DATASETS, True),
        ("H2a_GOPlus_vs_TrueGOobo_rsys20", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys20", "all", ALL_DATASETS, True),
        ("H2a_GOPlus_vs_TrueGOobo_noCPX", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys", "no_cpx", ALL_DATASETS, False),
        ("H2b_VI_vs_noVI_rsys", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys", "all", ALL_DATASETS, True),
        ("H2b_VI_vs_noVI_rsys20", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys20", "all", ALL_DATASETS, True),
        ("H2c_selfDO_gain_rsys", "ckg_pert", "ckg_pert_no_selfdo", "r_sys", "all", ALL_DATASETS, False),
        ("H2c_selfDO_gain_rsys20", "ckg_pert", "ckg_pert_no_selfdo", "r_sys20", "all", ALL_DATASETS, False),
        ("H2c_selfDO_gain_top20mse", "ckg_pert", "ckg_pert_no_selfdo", "top20_mse", "all", ALL_DATASETS, False),
        ("S2a_Top1000VI_vs_FullVI_rsys", "ckg_pert_top1000", "ckg_pert", "r_sys", "all", ALL_DATASETS, False),
        # --- H3: Standalone CKG-Pert vs published & faithful SOTA baselines ---
        ("H3a_CKG_vs_LPM_exact_rsys", "ckg_pert", "lpm_selftrained_exact", "r_sys", "all", MAIN_DATASETS, True),
        ("H3a_CKG_vs_LPM_exact_DO_rsys", "ckg_pert", "lpm_selftrained_exact_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3b_CKG_vs_GEARS_rsys", "ckg_pert", "gears", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], True),
        ("H3c_CKG_vs_scGPT_rsys", "ckg_pert", "scgpt", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], True),
        ("H3d_CKG_vs_TxPert_GO_rsys", "ckg_pert", "TxPert_GO_untyped", "r_sys", "all", MAIN_DATASETS, True),
        ("H3d_CKG_vs_TxPert_GODO_rsys", "ckg_pert", "TxPert_GO_untyped_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3e_CKG_vs_TxPert_MG_rsys", "ckg_pert", "TxPert_MG_STRING_untypedGO", "r_sys", "all", MAIN_DATASETS, True),
        ("H3e_CKG_vs_TxPert_MGDO_rsys", "ckg_pert", "TxPert_MG_STRING_untypedGO_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3f_CKG_vs_PertAdapt_GO_rsys", "ckg_pert", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS, True),
        ("H3f_CKG_vs_PertAdapt_GODO_rsys", "ckg_pert", "PertAdapt_GO_untyped_selfDO", "r_sys", "all", PERTADAPT_DATASETS, False),
        ("H3f_CKG_vs_PertAdapt_GO_top20mse", "ckg_pert", "PertAdapt_GO_untyped", "top20_mse", "all", PERTADAPT_DATASETS, False),
        ("H3g_CKG_vs_PRESAGE_K35_rsys", "ckg_pert", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS, True),
        ("H3g_CKG_vs_PRESAGE_K35DO_rsys", "ckg_pert", "NN_PRESAGE_Knowledge_35_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3h_CKG_vs_PRESAGE_F40_rsys", "ckg_pert", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS, True),
        ("H3h_CKG_vs_PRESAGE_F40DO_rsys", "ckg_pert", "NN_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        # --- H4: Plug-in CKG upgrade (full factorial: no-DO, matched-DO, and combined, on r_sys & L2) ---
        ("H4a_TxPert_CKG_vs_GO_noDO_rsys", "TxPert_CKG_only", "TxPert_GO_untyped", "r_sys", "all", MAIN_DATASETS, True),
        ("H4a_TxPert_CKG_vs_GO_noDO_l2", "TxPert_CKG_only", "TxPert_GO_untyped", "l2", "all", MAIN_DATASETS, True),
        ("H4a_TxPert_CKGDO_vs_GODO_rsys", "TxPert_CKG_only_selfDO", "TxPert_GO_untyped_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H4b_TxPert_MG_CKG_vs_GO_noDO_rsys", "TxPert_MG_STRING_CKG", "TxPert_MG_STRING_untypedGO", "r_sys", "all", MAIN_DATASETS, True),
        ("H4b_TxPert_MG_CKGDO_vs_GODO_rsys", "TxPert_MG_STRING_CKG_selfDO", "TxPert_MG_STRING_untypedGO_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H4b_TxPert_MG_CKGDO_vs_GO_rsys", "TxPert_MG_STRING_CKG_selfDO", "TxPert_MG_STRING_untypedGO", "r_sys", "all", MAIN_DATASETS, True),
        ("H4b_TxPert_MG_CKGDO_vs_GO_l2", "TxPert_MG_STRING_CKG_selfDO", "TxPert_MG_STRING_untypedGO", "l2", "all", MAIN_DATASETS, True),
        ("H4c_PRESAGE_MSigDB_CKG_noDO_rsys", "NN_PRESAGE_MSigDB_GO_plus_CKG", "NN_PRESAGE_MSigDB_GO", "r_sys", "all", MAIN_DATASETS, True),
        ("H4c_PRESAGE_MSigDB_CKGDO_vs_DO_rsys", "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO", "NN_PRESAGE_MSigDB_GO_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H4c_PRESAGE_MSigDB_CKGDO_vs_Base_rsys", "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO", "NN_PRESAGE_MSigDB_GO", "r_sys", "all", MAIN_DATASETS, True),
        ("H4d_PRESAGE_K35_CKG_noDO_rsys", "NN_PRESAGE_Knowledge_35_plus_CKG", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS, True),
        ("H4d_PRESAGE_K35_CKGDO_vs_DO_rsys", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "NN_PRESAGE_Knowledge_35_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H4e_PRESAGE_K35_CKGDO_vs_Base_rsys", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS, True),
        ("H4e_PRESAGE_K35_CKGDO_vs_Base_l2", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "NN_PRESAGE_Knowledge_35", "l2", "all", MAIN_DATASETS, True),
        ("H4f_PRESAGE_F40_CKG_noDO_rsys", "NN_PRESAGE_Full_40_plus_CKG", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS, True),
        ("H4f_PRESAGE_F40_CKGDO_vs_DO_rsys", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "NN_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H4g_PRESAGE_F40_CKGDO_vs_Base_rsys", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS, True),
        ("H4g_PRESAGE_F40_CKGDO_vs_Base_l2", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "NN_PRESAGE_Full_40", "l2", "all", MAIN_DATASETS, True),
        ("H4h_PertAdapt_CKG_vs_GO_noDO_rsys", "PertAdapt_CKG", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS, True),
        ("H4h_PertAdapt_CKG_vs_GO_noDO_l2", "PertAdapt_CKG", "PertAdapt_GO_untyped", "l2", "all", PERTADAPT_DATASETS, True),
        ("H4i_PertAdapt_CKGDO_vs_GODO_rsys", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped_selfDO", "r_sys", "all", PERTADAPT_DATASETS, False),
        ("H4j_PertAdapt_CKGDO_vs_GO_rsys", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS, True),
        ("H4j_PertAdapt_CKGDO_vs_GO_l2", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "l2", "all", PERTADAPT_DATASETS, True),
        ("H4j_PertAdapt_CKGDO_vs_GO_top20mse", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "top20_mse", "all", PERTADAPT_DATASETS, False),
        # --- H5 (exact CONFIRMATORY_CONTRACT.md §5): Curveball-shuffled collapse control ---
        ("H5a_CKG_vs_Shuffled_rsys", "ckg_pert", "shuffled_ckg", "r_sys", "all", ALL_DATASETS, True),
        ("H5b_CKGnoDO_vs_Shuffled_rsys", "ckg_pert_no_selfdo", "shuffled_ckg", "r_sys", "all", ALL_DATASETS, True),
        # --- E1-E2 (Explicitly Exploratory Fusion Analyses, matched selfDO & no-DO) ---
        ("E1a_STRING_CKG_vs_GO_noDO_rsys", "string_plus_ckg_pert_no_selfdo", "string_plus_untyped_go", "r_sys", "all", MAIN_DATASETS, False),
        ("E1b_STRING_CKG_vs_GO_selfDO_rsys", "string_plus_ckg_pert", "string_plus_untyped_go_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("E2a_TrackB_plusCKG_vs_TrackB_noDO_rsys", "track_b_other_plus_ckg_pert_no_selfdo", "track_b_other_only", "r_sys", "all", MAIN_DATASETS, False),
        ("E2b_TrackB_plusCKG_vs_TrackB_selfDO_rsys", "track_b_other_plus_ckg_pert", "track_b_other_only_selfDO", "r_sys", "all", MAIN_DATASETS, False),
    ]

    def run_contrast_suite(slice_name: str) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        primary_keys: List[Tuple[str, str]] = []
        primary_raw_ps: List[float] = []

        for cname, ma, mb, metric, stratum, ds_list, is_prim in contrast_specs:
            per_ds = {}
            raw_ps = []
            valid_ds = []
            for ds in ds_list:
                if ds not in all_loaded:
                    continue
                b = all_loaded[ds]
                mask = None
                if slice_name == "untouched":
                    mask = b["untouched"].copy()
                if stratum == "no_cpx":
                    mask = b["no_cpx"].copy() if mask is None else (mask & b["no_cpx"])
                if mask is not None and int(mask.sum()) < 5:
                    continue
                res = paired_contrast(b, ma, mb, metric=metric, mask=mask)
                if res is not None:
                    per_ds[ds] = res
                    raw_ps.append(res["p_raw"])
                    valid_ds.append(ds)
                    if is_prim:
                        primary_keys.append((cname, ds))
                        primary_raw_ps.append(res["p_raw"])
            adj_row = holm_bonferroni(raw_ps)
            for ds, ap in zip(valid_ds, adj_row):
                per_ds[ds]["p_holm"] = ap
            out[cname] = {
                "model_a": ma,
                "model_b": mb,
                "metric": metric,
                "stratum": stratum,
                "is_primary_contract": is_prim,
                "per_dataset": per_ds,
            }
        # Global Holm-Bonferroni across the entire declared primary contract family (R1.11)
        if primary_raw_ps:
            adj_glob = holm_bonferroni(primary_raw_ps)
            for (cname, ds), apg in zip(primary_keys, adj_glob):
                out[cname]["per_dataset"][ds]["p_holm_global"] = apg
        return out

    contrasts_all = run_contrast_suite("all")
    contrasts_unt = run_contrast_suite("untouched")

    master = {
        "protocol_version": "1.2.0",
        "summary": summary_by_ds,
        "contrasts": contrasts_all,
        "contrasts_untouched": contrasts_unt,
    }
    (CONF_DIR / "master_confirmatory_stats.json").write_text(json.dumps(master, indent=2))

    # Build human-readable Markdown report (both non-dev-overlapping and full CV)
    lines = ["# Master Benchmark Report (v1.2.0)\n"]
    for sl_lbl, sl_key in [
        ("Non-Development-Overlapping Splits (fold 0 / seed 1; rescored in Pass 2)", "untouched"),
        ("Full Cross-Validation / All Splits (includes folds inspected during Gate-1 development)", "all"),
    ]:
        lines.append(f"## {sl_lbl}\n")
        key_models = [
            "train_mean",
            "shuffled_ckg",
            "scgpt",
            "gears",
            "lpm_selftrained_exact",
            "lpm_selftrained_exact_selfDO",
            "svd_cos_krr",
            "untyped_go_krr",
            "untyped_go_krr_selfDO",
            "complex_only_vi",
            "cpx_plus_direct_go_vi",
            "flat_concat_vi",
            "flat_concat_blocknorm_equal",
            "random_7group_mkl_vi",
            "mkl_go_obo_true_vi",
            "mkl_goplus_no_vi",
            "ckg_pert_no_selfdo",
            "ckg_pert",
            "ckg_pert_top1000",
            "TxPert_GO_untyped",
            "TxPert_GO_untyped_selfDO",
            "TxPert_CKG_only",
            "TxPert_CKG_only_selfDO",
            "TxPert_MG_STRING_untypedGO",
            "TxPert_MG_STRING_untypedGO_selfDO",
            "TxPert_MG_STRING_CKG",
            "TxPert_MG_STRING_CKG_selfDO",
            "PertAdapt_GO_untyped",
            "PertAdapt_GO_untyped_selfDO",
            "PertAdapt_CKG",
            "PertAdapt_CKG_selfDO",
            "PertAdapt_Shuffled_CKG",
            "NN_PRESAGE_MSigDB_GO",
            "NN_PRESAGE_MSigDB_GO_selfDO",
            "NN_PRESAGE_MSigDB_GO_plus_CKG",
            "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO",
            "NN_PRESAGE_Knowledge_35",
            "NN_PRESAGE_Knowledge_35_selfDO",
            "NN_PRESAGE_Knowledge_35_plus_CKG",
            "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO",
            "NN_PRESAGE_Full_40",
            "NN_PRESAGE_Full_40_selfDO",
            "NN_PRESAGE_Full_40_plus_CKG",
            "NN_PRESAGE_Full_40_plus_CKG_selfDO",
            "KRR_PRESAGE_Knowledge_35",
            "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO",
            "KRR_PRESAGE_Full_40",
            "KRR_PRESAGE_Full_40_selfDO",
            "KRR_PRESAGE_Full_40_plus_CKG",
            "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
            "string_only",
            "string_plus_untyped_go_selfDO",
            "string_plus_ckg_pert",
            "track_b_other_only_selfDO",
            "track_b_other_plus_ckg_pert",
        ]
        lines.append("| Model | " + " | ".join(DS_SHORT[d] for d in ALL_DATASETS) + " |")
        lines.append("|---|" + "|".join(["---:" for _ in ALL_DATASETS]) + "|")
        for km in key_models:
            vals = []
            any_p = False
            for d in ALL_DATASETS:
                if d in summary_by_ds and km in summary_by_ds[d] and summary_by_ds[d][km].get(sl_key):
                    vals.append(f"{summary_by_ds[d][km][sl_key]['r_sys']:.4f}")
                    any_p = True
                else:
                    vals.append("--")
            if any_p:
                lines.append(f"| `{km}` | " + " | ".join(vals) + " |")
        lines.append("")

    for sl_lbl, cdict in [("Paired Contrasts (Full CV, global Holm in parens)", contrasts_all), ("Paired Contrasts (Strictly Untouched Held-Out Splits)", contrasts_unt)]:
        lines.append(f"## {sl_lbl}\n")
        lines.append("| Contrast | Metric | Stratum | " + " | ".join(DS_SHORT[d] for d in ALL_DATASETS) + " |")
        lines.append("|---|---|---|" + "|".join(["---:" for _ in ALL_DATASETS]) + "|")
        for cname, info in cdict.items():
            cells = []
            for d in ALL_DATASETS:
                r = info["per_dataset"].get(d)
                if r is None:
                    cells.append("--")
                else:
                    pg = f"/g={fmt_p(r['p_holm_global'])}" if "p_holm_global" in r else ""
                    sd_s = f" (seed±{r['seed_delta_sd']:.3f})" if "seed_delta_sd" in r else ""
                    cells.append(f"{r['delta']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] (p={fmt_p(r['p_holm'])}{pg}){sd_s}")
            lines.append(f"| `{cname}` | {info['metric']} | {info['stratum']} | " + " | ".join(cells) + " |")
        lines.append("")

    (CONF_DIR / "MASTER_CONFIRMATORY_REPORT.md").write_text("\n".join(lines) + "\n")

    # 3. Generate LaTeX macros
    mlines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v2) — DO NOT EDIT BY HAND",
        "\\newcommand{\\ckgval}[1]{\\csname ckgval@#1\\endcsname}",
    ]
    for ds, dmap in summary_by_ds.items():
        dtag = DS_SHORT[ds]
        cnt = dmap["_counts"]
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_obs\\endcsname{{{cnt['n_obs']:,}}}")
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_genes\\endcsname{{{cnt['n_unique_genes']:,}}}")
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_untouched\\endcsname{{{cnt['n_untouched']:,}}}")
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_clusters\\endcsname{{{cnt['n_clusters']:,}}}")
        mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.n_no_cpx\\endcsname{{{cnt['n_no_cpx']:,}}}")
        for mname, md in dmap.items():
            if mname.startswith("_") or mname.endswith("_ens"):
                continue
            for sl in ("all", "untouched", "no_cpx"):
                if not md.get(sl):
                    continue
                for mk in METRIC_KEYS:
                    v = md[sl][mk]
                    fmt = f"{v:.3f}" if mk == "l2" else f"{v:.4f}"
                    suffix = "" if sl == "all" else f".{sl}"
                    mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.{mname}{suffix}.{mk}\\endcsname{{{fmt}}}")
    MACRO_OUT.parent.mkdir(parents=True, exist_ok=True)
    MACRO_OUT.write_text("\n".join(mlines) + "\n")

    # 4. Auto-generate Table 1 (Strictly Untouched Held-Out + Full-CV Master Comparison)
    t1_rows = [
        ("Constant train mean", "train_mean", "standalone"),
        ("Curveball-shuffled CKG", "shuffled_ckg", "standalone"),
        ("scGPT (frozen, mean fallback)", "scgpt", "standalone"),
        ("GEARS (frozen)", "gears", "standalone"),
        ("LPM two-sided (Ahlmann-Eltze)", "lpm_selftrained_exact", "standalone"),
        ("Untyped GO KRR (+ $\\mathrm{do}$)", "untyped_go_krr_selfDO", "standalone"),
        ("Complex Portal only + VI", "complex_only_vi", "standalone"),
        ("Flat concat GO-Plus + VI", "flat_concat_vi", "standalone"),
        ("Random 7-group MKL + VI", "random_7group_mkl_vi", "standalone"),
        ("TxPert (untyped GO + $\\mathrm{do}$)", "TxPert_GO_untyped_selfDO", "standalone"),
        ("TxPert (CKG + $\\mathrm{do}$)", "TxPert_CKG_only_selfDO", "standalone"),
        ("TxPert-MG (STRING + GO + $\\mathrm{do}$)", "TxPert_MG_STRING_untypedGO_selfDO", "standalone"),
        ("TxPert-MG (STRING + CKG + $\\mathrm{do}$)", "TxPert_MG_STRING_CKG_selfDO", "standalone"),
        ("PertAdapt (GB.Cell-3M, GO + $\\mathrm{do}$)", "PertAdapt_GO_untyped_selfDO", "standalone"),
        ("PertAdapt (GB.Cell-3M, CKG + $\\mathrm{do}$)", "PertAdapt_CKG_selfDO", "standalone"),
        ("PRESAGE GAT NN (K35 + $\\mathrm{do}$)", "NN_PRESAGE_Knowledge_35_selfDO", "standalone"),
        ("PRESAGE GAT NN (F40 + $\\mathrm{do}$)", "NN_PRESAGE_Full_40_selfDO", "standalone"),
        ("CKG-Pert (standalone)", "ckg_pert", "standalone"),
        ("PRESAGE GAT NN (K35 + CKG + $\\mathrm{do}$)", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO", "fused"),
        ("PRESAGE GAT NN (F40 + CKG + $\\mathrm{do}$)", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "fused"),
        ("PRESAGE KRR (F40 + CKG + $\\mathrm{do}$)", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "fused"),
        ("STRING + CKG-Pert", "string_plus_ckg_pert", "fused"),
        ("Cross-screen (Track B) + $\\mathrm{do}$", "track_b_other_only_selfDO", "fused"),
        ("Cross-screen + CKG-Pert", "track_b_other_plus_ckg_pert", "fused"),
    ]

    def write_master_table(sl_key: str, out_name: str, caption: str, label: str):
        best_rs: Dict[Tuple[str, str], float] = {}
        best_tm: Dict[Tuple[str, str], float] = {}
        for grp in ("standalone", "fused"):
            grp_keys = [mk for _, mk, g in t1_rows if g == grp]
            for ds in MAIN_DATASETS:
                rs_vals = [round(summary_by_ds[ds][mk][sl_key]["r_sys"], 3) for mk in grp_keys if mk in summary_by_ds.get(ds, {}) and summary_by_ds[ds][mk].get(sl_key)]
                tm_vals = [round(summary_by_ds[ds][mk][sl_key]["top20_mse"], 3) for mk in grp_keys if mk in summary_by_ds.get(ds, {}) and summary_by_ds[ds][mk].get(sl_key)]
                if rs_vals:
                    best_rs[(grp, ds)] = max(rs_vals)
                if tm_vals:
                    best_tm[(grp, ds)] = min(tm_vals)

        col_hdrs = []
        for ds in MAIN_DATASETS:
            cnt = summary_by_ds[ds]["_counts"]
            if sl_key == "untouched":
                col_hdrs.append(f"{DS_SHORT[ds]} ($n{{=}}{cnt['n_untouched']:,}$)")
            else:
                if cnt["n_obs"] != cnt["n_unique_genes"]:
                    col_hdrs.append(f"{DS_SHORT[ds]} ({cnt['n_obs']:,}/{cnt['n_unique_genes']:,}g)")
                else:
                    col_hdrs.append(f"{DS_SHORT[ds]} ($n{{=}}{cnt['n_obs']:,}$)")

        t1_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v2) — DO NOT EDIT BY HAND",
            "\\begin{table*}[t]",
            f"\\caption{{{caption}\\label{{{label}}}}}",
            "\\centering",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.2pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{@{}lccccc@{}}",
            "\\toprule",
            "Model & " + " & ".join(col_hdrs) + " \\\\",
            "\\midrule",
        ]
        mid_breaks = {"random_7group_mkl_vi", "PertAdapt_CKG_selfDO", "ckg_pert", "KRR_PRESAGE_Full_40_plus_CKG_selfDO"}
        for lbl, mkey, grp in t1_rows:
            cells = []
            for ds in MAIN_DATASETS:
                md = summary_by_ds.get(ds, {}).get(mkey, {}).get(sl_key)
                if not md:
                    cells.append("--")
                else:
                    rs = md["r_sys"]
                    tm = md["top20_mse"]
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
        t1_lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
        (MACRO_OUT.parent / out_name).write_text("\n".join(t1_lines) + "\n")

    write_master_table(
        "untouched",
        "gen_table1_untouched.tex",
        "Strictly untouched held-out Perturb-seq benchmark ($n{=}2{,}272$ total perturbations across fold~0 of Nadig/GWPS and seed~1 of K562/RPE1, with zero overlap against development training or validation folds). Entries give perturbed-reference residual correlation $r_{\\mathrm{sys}}$ ($\\uparrow$) and magnitude-ranked top-20 control-delta MSE ($\\downarrow$, in parentheses). Neural baselines match published layers/losses (5-head GATPool PRESAGE, adaptive DE-loss PertAdapt, Exphormer-MG TxPert) with zero inner-validation leakage and matched 1{,}000-readout CKG supervision; native models are shown with matched target correction $+\\mathrm{do}$ so ontology representation effects are isolated. Bold marks the best displayed value per column within single-architecture models (upper sections) and multi-source/fused models (lower sections).",
        "tab:master",
    )
    write_master_table(
        "all",
        "gen_table1_master.tex",
        "Full cross-validation Perturb-seq benchmark across all five screens (exploratory where Nadig/GWPS fold~1 and Replogle seed~2 overlapped development splits; K562 has 544 observations across 479 unique genes and RPE1 has 768 observations across 681 unique genes). Entries give $r_{\\mathrm{sys}}$ ($\\uparrow$) and magnitude-ranked top-20 control-delta MSE ($\\downarrow$, in parentheses); bold marks the best value per column within single-architecture (upper) and multi-source/fused (lower) groups.",
        "tab:master_full",
    )

    # 5. Auto-generate Table 2 (Exact contract H1-H5 + surgical controls + exploratory fusion E1-E2)
    def sig_stars(p: float) -> str:
        if p < 0.001:
            return "$^{***}$"
        if p < 0.01:
            return "$^{**}$"
        if p < 0.05:
            return "$^{*}$"
        return ""

    def short_ci(x: float) -> str:
        s = f"{x:+.3f}"
        return s.replace("+0.", "+.").replace("-0.", "-.")

    t2_rows = [
        ("H1a: CKG-Pert vs Untyped GO (+$\\mathrm{do}$)", "H1a_CKG_vs_UntypedGODO_rsys"),
        ("H1b: CKG (no $\\mathrm{do}$) vs Flat concat+VI", "H1b_CKGnoDO_vs_FlatConcatVI_rsys"),
        ("S1a: CKG (no $\\mathrm{do}$) vs Random 7-grp MKL", "S1a_CKGnoDO_vs_Rand7MKL_rsys"),
        ("S1c: CKG (no $\\mathrm{do}$) vs Complex-only+VI", "S1c_CKGnoDO_vs_ComplexOnly_rsys"),
        ("H2a: GO-Plus vs true go.obo MKL", "H2a_GOPlus_vs_TrueGOobo_rsys"),
        ("H2b: Residual-agreement VI vs IDF", "H2b_VI_vs_noVI_rsys"),
        ("H2c: On-target $\\mathrm{do}(g\\downarrow)$ ($r_{\\mathrm{sys}}$)", "H2c_selfDO_gain_rsys"),
        ("H2c: On-target $\\mathrm{do}(g\\downarrow)$ ($r_{\\mathrm{sys20}}$)", "H2c_selfDO_gain_rsys20"),
        ("H3g: CKG vs PRESAGE GAT (K35+$\\mathrm{do}$)", "H3g_CKG_vs_PRESAGE_K35DO_rsys"),
        ("H3h: CKG vs PRESAGE GAT (F40+$\\mathrm{do}$)", "H3h_CKG_vs_PRESAGE_F40DO_rsys"),
        ("H4a: TxPert CKG vs GO (no $\\mathrm{do}$)", "H4a_TxPert_CKG_vs_GO_noDO_rsys"),
        ("H4b: TxPert-MG CKG+$\\mathrm{do}$ vs GO+$\\mathrm{do}$", "H4b_TxPert_MG_CKGDO_vs_GODO_rsys"),
        ("H4c: PRESAGE MSigDB+CKG+$\\mathrm{do}$ vs +$\\mathrm{do}$", "H4c_PRESAGE_MSigDB_CKGDO_vs_DO_rsys"),
        ("H4d: PRESAGE K35+CKG+$\\mathrm{do}$ vs +$\\mathrm{do}$", "H4d_PRESAGE_K35_CKGDO_vs_DO_rsys"),
        ("H4f: PRESAGE F40+CKG+$\\mathrm{do}$ vs +$\\mathrm{do}$", "H4f_PRESAGE_F40_CKGDO_vs_DO_rsys"),
        ("H4i: PertAdapt CKG+$\\mathrm{do}$ vs GO+$\\mathrm{do}$ ($r_{\\mathrm{sys}}$)", "H4i_PertAdapt_CKGDO_vs_GODO_rsys"),
        ("H5a: CKG-Pert vs Shuffled CKG", "H5a_CKG_vs_Shuffled_rsys"),
        ("E1b: STRING+CKG vs STRING+GO (+$\\mathrm{do}$)", "E1b_STRING_CKG_vs_GO_selfDO_rsys"),
        ("E2b: Track B+CKG vs Track B (+$\\mathrm{do}$)", "E2b_TrackB_plusCKG_vs_TrackB_selfDO_rsys"),
    ]
    t2_breaks = {
        "S1c_CKGnoDO_vs_ComplexOnly_rsys",
        "H2c_selfDO_gain_rsys20",
        "H3h_CKG_vs_PRESAGE_F40DO_rsys",
        "H4i_PertAdapt_CKGDO_vs_GODO_rsys",
        "H5a_CKG_vs_Shuffled_rsys",
    }

    n_glob = sum(
        len(v["per_dataset"])
        for v in contrasts_all.values()
        if v["is_primary_contract"]
    )
    for sl_name, csrc, out_tex, cap, lbl in [
        (
            "all",
            contrasts_all,
            "gen_table2_ablations.tex",
            f"Paired contrasts across all six evaluations (full CV; strictly untouched held-out estimates appear in the text and repository report). Contract labels match the frozen specification (H1--H5; S1 surgical controls; E1--E2 exploratory fusion). Entries report paired $\\Delta r_{{\\mathrm{{sys}}}}$ with 95\\% cluster bootstrap intervals (5{{,}}000 draws; gene clusters on main screens, Complex Portal connected-component clusters on GWPS OOD) and within-contrast Holm--Bonferroni adjusted two-sided sign-flip significance ($^{{*}}p<0.05$, $^{{**}}p<0.01$, $^{{***}}p<0.001$; 10{{,}}000 permutations). Original frozen-contract primary entries surviving global Holm--Bonferroni correction across all {n_glob} declared primary tests ($p_{{\\mathrm{{global}}}}<0.05$) carry $\\dagger$; added matched-$+\\mathrm{{do}}$ factorial rows carry within-contrast Holm stars.",
            "tab:contrasts",
        ),
        (
            "untouched",
            contrasts_unt,
            "gen_table2_untouched.tex",
            "Strictly untouched held-out paired contrasts (fold~0 of Nadig/GWPS/OOD and seed~1 of K562/RPE1; zero overlap with Gate-1 development folds). Format as in Table~\\ref{tab:contrasts}.",
            "tab:contrasts_untouched",
        ),
    ]:
        t2_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v2) — DO NOT EDIT BY HAND",
            "\\begin{table*}[t]",
            f"\\caption{{{cap}\\label{{{lbl}}}}}",
            "\\centering",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.3pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{@{}lcccccc@{}}",
            "\\toprule",
            "Contrast (matched $\\mathrm{do}$ where shown) & K562 ess & RPE1 ess & HepG2 & Jurkat & K562 GWPS & GWPS OOD \\\\",
            "\\midrule",
        ]
        for rlbl, ckey in t2_rows:
            per_ds = csrc.get(ckey, {}).get("per_dataset", {})
            cells = []
            for ds in ALL_DATASETS:
                r = per_ds.get(ds)
                if r is None:
                    cells.append("--")
                else:
                    st = sig_stars(r["p_holm"])
                    dag = "$^{\\dagger}$" if r.get("p_holm_global", 1.0) < 0.05 else ""
                    cells.append(f"{r['delta']:+.3f}{st}{dag}\\,[{short_ci(r['ci_lo'])},{short_ci(r['ci_hi'])}]")
            t2_lines.append(f"{rlbl} & " + " & ".join(cells) + " \\\\")
            if ckey in t2_breaks:
                t2_lines.append("\\midrule")
        t2_lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
        (MACRO_OUT.parent / out_tex).write_text("\n".join(t2_lines) + "\n")

    print(
        f"Wrote {CONF_DIR / 'master_confirmatory_stats.json'}, {CONF_DIR / 'MASTER_CONFIRMATORY_REPORT.md'}, "
        f"{MACRO_OUT}, gen_table1_untouched.tex, gen_table1_master.tex, gen_table2_ablations.tex, and gen_table2_untouched.tex"
    )


if __name__ == "__main__":
    main()
