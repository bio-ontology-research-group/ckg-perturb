"""Compile all Perturb-seq benchmark results across CKG-Pert, surgical ablations,
GEARS, scGPT, two-sided LPM, GenePert, dense GO-Plus SVD embeddings, 5-head GATPool
PRESAGE (NN & leak-free KRR), TxPert (Exphormer-MG), PertAdapt (GB.Cell-3M), and
prospective single-shot X-Atlas/Orion HEK293T.

Uses Complex Portal connected-component cluster inference across all screens,
per-seed paired delta standard deviations for neural architectures, and Holm-Bonferroni
correction across declared primary contrast families.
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
from ckg_perturb.metrics import holm_bonferroni, paired_gene_bootstrap, paired_gene_signflip_p
from ckg_perturb.models import compute_complex_component_ids
from ckg_perturb.ontology import OntologyCKG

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
PROSPECTIVE_DATASETS = ["orion_hek293t"]
PRIMARY_TABLE_DATASETS = MAIN_DATASETS + PROSPECTIVE_DATASETS
ALL_DATASETS = MAIN_DATASETS + ["replogle_k562_gwps_cpx_ood"] + PROSPECTIVE_DATASETS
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
    "orion_hek293t": "Orion",
}


def load_complex_graph() -> Tuple[Dict[str, set], Dict[str, set]]:
    """Load Complex Portal memberships for full-graph connected-component clustering.

    Uses the full Complex Portal TSV via OntologyCKG when raw inputs are present (and
    writes a compact clean-clone manifest `manifests/complex_portal_components.json`);
    falls back to that bundled manifest on a clean clone without raw ontology files.
    """
    manifest_p = PKG_DIR / "manifests" / "complex_portal_components.json"
    if PATHS.complex_portal.exists() and PATHS.go_plus_2025.exists() and PATHS.gaf.exists():
        ckg = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, include_ldefs=False)
        manifest_p.parent.mkdir(parents=True, exist_ok=True)
        manifest_p.write_text(
            json.dumps(
                {
                    "source": "complexportal_9606.tsv",
                    "n_complexes": len(ckg.complex_members),
                    "complex_members": {k: sorted(v) for k, v in sorted(ckg.complex_members.items())},
                },
                indent=None,
                separators=(",", ":"),
            )
        )
        return ckg.gene_complexes, ckg.complex_members
    if manifest_p.exists():
        raw = json.loads(manifest_p.read_text())
        cpx_mem = {k: set(v) for k, v in raw["complex_members"].items()}
        gene_cpx: Dict[str, set] = {}
        for cid, mems in cpx_mem.items():
            for g in mems:
                gene_cpx.setdefault(g, set()).add(cid)
        return gene_cpx, cpx_mem
    raise FileNotFoundError(
        f"Missing both Complex Portal inputs ({PATHS.complex_portal}) and clean-clone manifest ({manifest_p})."
    )


def load_all_models_for_dataset(ds: str, gene_cpx: Dict[str, set], cpx_mem: Dict[str, set]):
    """Load and verify exact 1-to-1 perturbation alignment across all available model files."""
    if ds == "orion_hek293t":
        p = CONF_DIR / "orion_prospective_hek293t_per_pert.npz"
        jp = CONF_DIR / "orion_prospective_hek293t.json"
        z = np.load(p, allow_pickle=True)
        genes = [str(g) for g in z["eval_genes"].tolist()]
        fold_ids = z["fold_ids"]
        no_cpx = z["no_cpx_mask"].astype(bool)
        has_cpx = ~no_cpx
        assert not np.any(has_cpx & no_cpx) and np.all(has_cpx | no_cpx), "Stratum overlap/gap in Orion"
        untouched = np.ones(len(genes), dtype=bool)
        # Full-graph Complex Portal connected components across all retained memberships
        clusters = compute_complex_component_ids(genes, gene_cpx, cpx_mem)
        models: Dict[str, Dict[str, np.ndarray]] = {}
        for k in z.files:
            if "__" not in k:
                continue
            vname, mk = k.rsplit("__", 1)
            if mk in METRIC_KEYS:
                models.setdefault(vname, {})[mk] = z[k].astype(np.float64)
        # Ingest exploratory post-hoc fusion and PRESAGE reweighting controls if present
        meta_out: Dict[str, dict] = {"orion": json.loads(jp.read_text())} if jp.exists() else {}
        for extra_prefix, meta_key in (
            ("ckg_fusion_controls_orion_hek293t", "fusion"),
            ("ckg_presage_reweight_orion_hek293t", "reweight"),
        ):
            ep = CONF_DIR / f"{extra_prefix}_per_pert.npz"
            if ep.exists():
                fz = np.load(ep, allow_pickle=True)
                fg = [str(g) for g in fz["genes"].tolist()]
                assert fg == genes, f"Gene mismatch in {ep.name}"
                assert np.array_equal(fz["fold_ids"], fold_ids), f"Fold mismatch in {ep.name}"
                for k in fz.files:
                    if "__" not in k:
                        continue
                    vname, mk = k.rsplit("__", 1)
                    if mk in METRIC_KEYS:
                        models.setdefault(vname, {})[mk] = fz[k].astype(np.float64)
                ejp = CONF_DIR / f"{extra_prefix}.json"
                if ejp.exists():
                    meta_out[meta_key] = json.loads(ejp.read_text())
        # Alias mkl_go_edge_only_vi -> mkl_go_obo_true_vi for uniform contrast table indexing
        if "mkl_go_edge_only_vi" in models and "mkl_go_obo_true_vi" not in models:
            models["mkl_go_obo_true_vi"] = models["mkl_go_edge_only_vi"]
        if "mkl_go_edge_only_vi_selfDO" in models and "mkl_go_obo_true_vi_selfDO" not in models:
            models["mkl_go_obo_true_vi_selfDO"] = models["mkl_go_edge_only_vi_selfDO"]
        return {
            "genes": genes,
            "clusters": clusters,
            "fold_ids": fold_ids,
            "no_cpx": no_cpx,
            "has_cpx": has_cpx,
            "untouched": untouched,
            "models": models,
            "seed_models": {},
            "meta": meta_out,
        }

    ckg_npz = np.load(CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz", allow_pickle=True)
    ckg_json = json.loads((CONF_DIR / f"ckg_confirmatory_{ds}.json").read_text())
    genes = [str(g) for g in ckg_npz["genes"].tolist()]
    fold_ids = ckg_npz["fold_ids"]
    no_cpx = ckg_npz["no_cpx_mask"].astype(bool)
    # Positive stratum is the exact disjoint complement (>=2 Complex Portal training partners)
    has_cpx = ~no_cpx
    assert not np.any(has_cpx & no_cpx), f"Overlap between has_cpx and no_cpx in {ds}"
    assert np.all(has_cpx | no_cpx), f"Incomplete stratum coverage in {ds}"
    untouched = ckg_npz["untouched_mask"].astype(bool) if "untouched_mask" in ckg_npz.files else (fold_ids == 0)

    # Full-graph Complex Portal connected-component clusters across all screens
    clusters = compute_complex_component_ids(genes, gene_cpx, cpx_mem)
    supp_p = CONF_DIR / f"ckg_supp_controls_{ds}_per_pert.npz"
    fus_p = CONF_DIR / f"ckg_fusion_controls_{ds}_per_pert.npz"
    rew_p = CONF_DIR / f"ckg_presage_reweight_{ds}_per_pert.npz"

    models: Dict[str, Dict[str, np.ndarray]] = {}
    seed_models: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    meta: Dict[str, dict] = {"ckg": ckg_json}

    def ingest_npz(path: Path, gene_key: str = "genes", check_nocpx: bool = True):
        if not path.exists():
            return
        z = np.load(path, allow_pickle=True)
        g2 = [str(g) for g in z[gene_key].tolist()]
        assert g2 == genes, f"Gene mismatch in {path.name}: len {len(g2)} vs {len(genes)}"
        assert np.array_equal(z["fold_ids"], fold_ids), f"Fold ID mismatch in {path.name}"
        if check_nocpx and "no_cpx_mask" in z.files:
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
    if supp_p.exists():
        ingest_npz(supp_p, gene_key="eval_genes", check_nocpx=False)
        sjp = CONF_DIR / f"ckg_supp_controls_{ds}.json"
        if sjp.exists():
            meta["supp"] = json.loads(sjp.read_text())
    if fus_p.exists():
        ingest_npz(fus_p, gene_key="genes", check_nocpx=True)
        fjp = CONF_DIR / f"ckg_fusion_controls_{ds}.json"
        if fjp.exists():
            meta["fusion"] = json.loads(fjp.read_text())
    if rew_p.exists():
        ingest_npz(rew_p, gene_key="genes", check_nocpx=True)
        rjp = CONF_DIR / f"ckg_presage_reweight_{ds}.json"
        if rjp.exists():
            meta["reweight"] = json.loads(rjp.read_text())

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


def load_orion_contract_families(contrast_specs: list) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Read PROSPECTIVE_ORION_CONTRACT.json directly so Orion Holm families match the frozen contract."""
    contract_p = PKG_DIR / "PROSPECTIVE_ORION_CONTRACT.json"
    contract = json.loads(contract_p.read_text())
    alias = {"mkl_go_edge_only_vi": "mkl_go_obo_true_vi", "mkl_go_edge_only_vi_selfDO": "mkl_go_obo_true_vi_selfDO"}
    spec_lookup: Dict[Tuple[str, str, str], str] = {}
    for cname, ma, mb, metric, stratum, _ds_list, _is_prim in contrast_specs:
        if stratum == "all":
            spec_lookup[(ma, mb, metric)] = cname

    def _resolve(entries: list) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for item in entries:
            ma = alias.get(item["model_a"], item["model_a"])
            mb = alias.get(item["model_b"], item["model_b"])
            metric = item["metric"]
            if (ma, mb, metric) not in spec_lookup:
                raise KeyError(
                    f"Registered Orion contrast {item['id']} ({ma} vs {mb}, {metric}) missing from contrast_specs"
                )
            out[spec_lookup[(ma, mb, metric)]] = item["id"]
        return out

    primary_map = _resolve(contract["primary_contrasts"])
    secondary_map = _resolve(contract["secondary_contrasts"])
    assert len(primary_map) == len(contract["primary_contrasts"]), "Incomplete Orion primary family map"
    assert len(secondary_map) == len(contract["secondary_contrasts"]), "Incomplete Orion secondary family map"
    return primary_map, secondary_map


def main():
    gene_cpx, cpx_mem = load_complex_graph()
    all_loaded = {}
    missing_req = []
    for ds in ALL_DATASETS:
        if ds == "orion_hek293t":
            p = CONF_DIR / "orion_prospective_hek293t_per_pert.npz"
        else:
            p = CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz"
        if not p.exists():
            missing_req.append(str(p))
            continue
        all_loaded[ds] = load_all_models_for_dataset(ds, gene_cpx, cpx_mem)
    if missing_req:
        raise FileNotFoundError(
            "Missing required per-perturbation metric archive(s): "
            + ", ".join(missing_req)
            + ". Download per_pert_metrics_v1.2.2.tar.gz from GitHub Release v1.2.2 into results/confirmatory/ "
            + "(see REPRODUCE.md)."
        )

    # 1. Summary matrix across every dataset, slice, and model
    summary_by_ds: Dict[str, Dict[str, dict]] = {}
    for ds, b in all_loaded.items():
        genes = b["genes"]
        clusters = b["clusters"]
        no_cpx = b["no_cpx"]
        has_cpx = b["has_cpx"]
        unt = b["untouched"]
        unt_genes = [g for g, u in zip(genes, unt) if u]
        unt_no_cpx = unt & no_cpx
        unt_has_cpx = unt & has_cpx
        summary_by_ds[ds] = {
            "_counts": {
                "n_obs": len(genes),
                "n_unique_genes": len(set(genes)),
                "n_clusters": len(set(clusters)),
                "n_untouched": int(unt.sum()),
                "n_untouched_unique_genes": len(set(unt_genes)),
                "n_untouched_clusters": len({c for c, u in zip(clusters, unt) if u}),
                "n_untouched_no_cpx": int(unt_no_cpx.sum()),
                "n_untouched_has_cpx": int(unt_has_cpx.sum()),
                "n_no_cpx": int(no_cpx.sum()),
                "n_has_cpx": int(has_cpx.sum()),
            }
        }
        if "scgpt" in b["models"]:
            sc_r = b["models"]["scgpt"]["r_sys"]
            cov_all = np.abs(sc_r) > 1e-12
            cov_unt = unt & cov_all
            summary_by_ds[ds]["_counts"]["scgpt_covered_all"] = int(cov_all.sum())
            summary_by_ds[ds]["_counts"]["scgpt_covered_untouched"] = int(cov_unt.sum())
            summary_by_ds[ds]["scgpt_covered"] = {
                "all": {mk: float(np.mean(b["models"]["scgpt"][mk][cov_all])) for mk in METRIC_KEYS} if cov_all.any() else {},
                "untouched": {mk: float(np.mean(b["models"]["scgpt"][mk][cov_unt])) for mk in METRIC_KEYS} if cov_unt.any() else {},
            }
            if "ckg_pert" in b["models"]:
                summary_by_ds[ds]["ckg_pert_on_scgpt_covered"] = {
                    "all": {mk: float(np.mean(b["models"]["ckg_pert"][mk][cov_all])) for mk in METRIC_KEYS} if cov_all.any() else {},
                    "untouched": {mk: float(np.mean(b["models"]["ckg_pert"][mk][cov_unt])) for mk in METRIC_KEYS} if cov_unt.any() else {},
                }
        for mname, md in sorted(b["models"].items()):
            entry = {
                "all": {mk: float(np.mean(md[mk])) for mk in METRIC_KEYS},
                "untouched": {mk: float(np.mean(md[mk][unt])) for mk in METRIC_KEYS} if unt.any() else {},
                "no_cpx": {mk: float(np.mean(md[mk][no_cpx])) for mk in METRIC_KEYS} if no_cpx.any() else {},
                "has_cpx": {mk: float(np.mean(md[mk][has_cpx])) for mk in METRIC_KEYS} if has_cpx.any() else {},
                "untouched_no_cpx": {mk: float(np.mean(md[mk][unt_no_cpx])) for mk in METRIC_KEYS} if unt_no_cpx.any() else {},
                "untouched_has_cpx": {mk: float(np.mean(md[mk][unt_has_cpx])) for mk in METRIC_KEYS} if unt_has_cpx.any() else {},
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

    # 2. Hypothesis & surgical contrast specifications
    orig_6 = MAIN_DATASETS + ["replogle_k562_gwps_cpx_ood"]
    all_7 = ALL_DATASETS
    main_and_orion = PRIMARY_TABLE_DATASETS

    contrast_specs = [
        # --- H1: Relation-typed MKL vs Untyped GO, Flat concat, Random 7-group, 2-block ablations ---
        ("H1a_CKG_vs_UntypedGO_rsys", "ckg_pert", "untyped_go_krr", "r_sys", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGO_rsys20", "ckg_pert", "untyped_go_krr", "r_sys20", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGO_rdelta", "ckg_pert", "untyped_go_krr", "r_delta", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGO_l2", "ckg_pert", "untyped_go_krr", "l2", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGODO_rsys", "ckg_pert", "untyped_go_krr_selfDO", "r_sys", "all", all_7, False),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys", "ckg_pert_no_selfdo", "flat_concat_vi", "r_sys", "all", all_7, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys20", "ckg_pert_no_selfdo", "flat_concat_vi", "r_sys20", "all", orig_6, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rdelta", "ckg_pert_no_selfdo", "flat_concat_vi", "r_delta", "all", orig_6, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_l2", "ckg_pert_no_selfdo", "flat_concat_vi", "l2", "all", orig_6, True),
        ("H1b_CKGnoDO_vs_FlatLegacyVI_rsys", "ckg_pert_no_selfdo", "flat_goplus_vi", "r_sys", "all", orig_6, False),
        ("S1a_CKGnoDO_vs_Rand7MKL_rsys", "ckg_pert_no_selfdo", "random_7group_mkl_vi", "r_sys", "all", all_7, False),
        ("S1b_CKGnoDO_vs_BlockNormEq_rsys", "ckg_pert_no_selfdo", "flat_concat_blocknorm_equal", "r_sys", "all", orig_6, False),
        ("S1c_CKGnoDO_vs_ComplexOnly_rsys", "ckg_pert_no_selfdo", "complex_only_vi", "r_sys", "all", all_7, False),
        ("S1d_CKGnoDO_vs_CpxDirectGO_rsys", "ckg_pert_no_selfdo", "cpx_plus_direct_go_vi", "r_sys", "all", all_7, False),
        ("S1e_CKGnoDO_vs_CpxRest2Blk_rsys", "ckg_pert_no_selfdo", "cpx_vs_rest_2block_vi", "r_sys", "all", all_7, False),
        # --- H2: GO-Plus logical definitions, residual-agreement weighting, on-target shift, sensitivity ---
        ("H2a_GOPlus_vs_NoLdef_rsys", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys", "all", all_7, True),
        ("H2a_GOPlus_vs_NoLdef_rsys20", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys20", "all", orig_6, True),
        ("H2a_GOPlus_vs_NoLdef_noCPX", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys", "no_cpx", all_7, False),
        ("H2b_VI_vs_noVI_rsys", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys", "all", all_7, True),
        ("H2b_VI_vs_noVI_rsys20", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys20", "all", orig_6, True),
        ("H2c_selfDO_gain_rsys", "ckg_pert", "ckg_pert_no_selfdo", "r_sys", "all", all_7, False),
        ("H2c_selfDO_gain_rsys20", "ckg_pert", "ckg_pert_no_selfdo", "r_sys20", "all", all_7, False),
        ("H2c_selfDO_gain_top20mse", "ckg_pert", "ckg_pert_no_selfdo", "top20_mse", "all", all_7, False),
        ("S2a_Top1000VI_vs_FullVI_rsys", "ckg_pert_top1000", "ckg_pert", "r_sys", "all", orig_6, False),
        ("S2b_WideGrid_vs_StdGrid_rsys", "ckg_pert_widegrid", "ckg_pert", "r_sys", "all", all_7, False),
        ("S2c_Pre2022GAF_vs_2025GAF_rsys", "ckg_pert_pre2022_gaf", "ckg_pert", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], False),
        # --- H3: Standalone CKG-Pert vs linear, embedding, foundation, neural, and matched KRR baselines ---
        ("H3a_CKG_vs_LPM_exact_rsys", "ckg_pert", "lpm_selftrained_exact", "r_sys", "all", MAIN_DATASETS, True),
        ("H3a_CKG_vs_LPM_exact_DO_rsys", "ckg_pert", "lpm_selftrained_exact_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3b_CKG_vs_GEARS_rsys", "ckg_pert", "gears", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], True),
        ("H3b_CKG_vs_GEARS_DO_rsys", "ckg_pert", "gears_selfDO", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], False),
        ("H3c_CKG_vs_scGPT_rsys", "ckg_pert", "scgpt", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], True),
        ("H3c_CKG_vs_scGPT_DO_rsys", "ckg_pert", "scgpt_selfDO", "r_sys", "all", ["replogle_k562_essential", "replogle_rpe1_essential"], False),
        ("H3d_CKG_vs_TxPert_GO_rsys", "ckg_pert", "TxPert_GO_untyped", "r_sys", "all", MAIN_DATASETS, True),
        ("H3d_CKG_vs_TxPert_GODO_rsys", "ckg_pert", "TxPert_GO_untyped_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3e_CKG_vs_TxPert_MG_rsys", "ckg_pert", "TxPert_MG_STRING_untypedGO", "r_sys", "all", MAIN_DATASETS, True),
        ("H3e_CKG_vs_TxPert_MGDO_rsys", "ckg_pert", "TxPert_MG_STRING_untypedGO_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3f_CKG_vs_PertAdapt_GO_rsys", "ckg_pert", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS, True),
        ("H3f_CKG_vs_PertAdapt_GODO_rsys", "ckg_pert", "PertAdapt_GO_untyped_selfDO", "r_sys", "all", PERTADAPT_DATASETS, False),
        ("H3g_CKG_vs_PRESAGE_K35_rsys", "ckg_pert", "NN_PRESAGE_Knowledge_35", "r_sys", "all", MAIN_DATASETS, True),
        ("H3g_CKG_vs_PRESAGE_K35DO_rsys", "ckg_pert", "NN_PRESAGE_Knowledge_35_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3h_CKG_vs_PRESAGE_F40_rsys", "ckg_pert", "NN_PRESAGE_Full_40", "r_sys", "all", MAIN_DATASETS, True),
        ("H3h_CKG_vs_PRESAGE_F40DO_rsys", "ckg_pert", "NN_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("H3i_CKG_vs_GenePert_DO_rsys", "ckg_pert", "genepert_ridge_selfDO", "r_sys", "all", all_7, False),
        ("H3j_CKG_vs_GO_SVD_DO_rsys", "ckg_pert", "go_lsa_svd_krr_selfDO", "r_sys", "all", all_7, False),
        ("H3k_CKG_vs_PRESAGE_KRR_K35DO_rsys", "ckg_pert", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys", "all", main_and_orion, False),
        ("H3l_CKG_vs_PRESAGE_KRR_F40DO_rsys", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("H3l_CKG_vs_PRESAGE_KRR_F40DO_hasCPX", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "has_cpx", main_and_orion, False),
        ("H3l_CKG_vs_PRESAGE_KRR_F40DO_noCPX", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "no_cpx", main_and_orion, False),
        # --- H4: Plug-in CKG upgrades (matched on-target shift & combined) ---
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
        ("H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_hasCPX", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "has_cpx", main_and_orion, False),
        ("H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_noCPX", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "no_cpx", main_and_orion, False),
        # --- F1-F3: Exploratory matched fusion and source-reweighted PRESAGE controls ---
        ("F1a_F40CKG_vs_F40Complex_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_ComplexOnly_selfDO", "r_sys", "all", main_and_orion, False),
        ("F1b_F40CKG_vs_F402Blk_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "r_sys", "all", main_and_orion, False),
        ("F1c_F40CKG_vs_F40Flat_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_FlatConcat_selfDO", "r_sys", "all", main_and_orion, False),
        ("F1d_F40CKG_vs_F40UntypedGO_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_UntypedGO_selfDO", "r_sys", "all", main_and_orion, False),
        ("F1e_F40CKG_vs_F40CKGIDF_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_CKG_IDF_selfDO", "r_sys", "all", main_and_orion, False),
        ("F1f_F40CKG_vs_F40MSigDBGO_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", "r_sys", "all", main_and_orion, False),
        ("F1g_F40CKG_vs_F40TierMKL_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2a_F40Complex_vs_F40_rsys", "KRR_PRESAGE_F40_plus_ComplexOnly_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2b_F402Blk_vs_F40_rsys", "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2c_F40Flat_vs_F40_rsys", "KRR_PRESAGE_F40_plus_FlatConcat_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2d_F40UntypedGO_vs_F40_rsys", "KRR_PRESAGE_F40_plus_UntypedGO_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2e_F40CKGIDF_vs_F40_rsys", "KRR_PRESAGE_F40_plus_CKG_IDF_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2f_F40MSigDBGO_vs_F40_rsys", "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F2g_F40TierMKL_vs_F40_rsys", "KRR_PRESAGE_F40_TierMKL_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_orion, False),
        ("F3a_TierMKLCpx_vs_TierMKL_rsys", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", main_and_orion, False),
        ("F3b_TierMKLCpxGO_vs_TierMKL_rsys", "KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", main_and_orion, False),
        # --- H5: Shuffled null control ---
        ("H5a_CKG_vs_Shuffled_rsys", "ckg_pert", "shuffled_ckg", "r_sys", "all", all_7, True),
        ("H5b_Shuffled_vs_Mean_rsys", "shuffled_ckg", "train_mean", "r_sys", "all", all_7, False),
        # --- E1-E2: Exploratory STRING and cross-screen fusion ---
        ("E1a_STRING_CKG_vs_GO_noDO_rsys", "string_plus_ckg_pert_no_selfdo", "string_plus_untyped_go", "r_sys", "all", orig_6, False),
        ("E1b_STRING_CKG_vs_GO_selfDO_rsys", "string_plus_ckg_pert", "string_plus_untyped_go_selfDO", "r_sys", "all", orig_6, False),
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
                elif stratum == "has_cpx":
                    mask = b["has_cpx"].copy() if mask is None else (mask & b["has_cpx"])
                if mask is not None and int(mask.sum()) < 5:
                    continue
                res = paired_contrast(b, ma, mb, metric=metric, mask=mask)
                if res is not None:
                    per_ds[ds] = res
                    raw_ps.append(res["p_raw"])
                    valid_ds.append(ds)
                    if is_prim and ds != "orion_hek293t":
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
        if primary_raw_ps:
            adj_glob = holm_bonferroni(primary_raw_ps)
            for (cname, ds), apg in zip(primary_keys, adj_glob):
                out[cname]["per_dataset"][ds]["p_holm_global"] = apg
        return out

    contrasts_all = run_contrast_suite("all")
    contrasts_unt = run_contrast_suite("untouched")

    # Compute Orion registered 8-test primary family (P1-P8) and 3-test secondary family directly from contract
    orion_p1_p8_map, orion_sec_map = load_orion_contract_families(contrast_specs)
    orion_p1_p8_holm: Dict[str, float] = {}
    orion_sec_holm: Dict[str, float] = {}
    if "orion_hek293t" in all_loaded:
        p_keys = [k for k in orion_p1_p8_map if "orion_hek293t" in contrasts_unt.get(k, {}).get("per_dataset", {})]
        assert len(p_keys) == len(orion_p1_p8_map), f"Expected {len(orion_p1_p8_map)} Orion primary contrasts, got {len(p_keys)}"
        p_raws = [contrasts_unt[k]["per_dataset"]["orion_hek293t"]["p_raw"] for k in p_keys]
        p_adjs = holm_bonferroni(p_raws)
        for k, ap in zip(p_keys, p_adjs):
            orion_p1_p8_holm[k] = ap
            contrasts_unt[k]["per_dataset"]["orion_hek293t"]["p_holm_orion_registered"] = ap
            contrasts_unt[k]["per_dataset"]["orion_hek293t"]["orion_contract_id"] = orion_p1_p8_map[k]
            contrasts_all[k]["per_dataset"]["orion_hek293t"]["p_holm_orion_registered"] = ap
            contrasts_all[k]["per_dataset"]["orion_hek293t"]["orion_contract_id"] = orion_p1_p8_map[k]

        s_keys = [k for k in orion_sec_map if "orion_hek293t" in contrasts_unt.get(k, {}).get("per_dataset", {})]
        assert len(s_keys) == len(orion_sec_map), f"Expected {len(orion_sec_map)} Orion secondary contrasts, got {len(s_keys)}"
        s_raws = [contrasts_unt[k]["per_dataset"]["orion_hek293t"]["p_raw"] for k in s_keys]
        s_adjs = holm_bonferroni(s_raws)
        for k, ap in zip(s_keys, s_adjs):
            orion_sec_holm[k] = ap
            contrasts_unt[k]["per_dataset"]["orion_hek293t"]["p_holm_orion_secondary"] = ap
            contrasts_unt[k]["per_dataset"]["orion_hek293t"]["orion_contract_id"] = orion_sec_map[k]
            contrasts_all[k]["per_dataset"]["orion_hek293t"]["p_holm_orion_secondary"] = ap
            contrasts_all[k]["per_dataset"]["orion_hek293t"]["orion_contract_id"] = orion_sec_map[k]

    master = {
        "protocol_version": "1.2.2",
        "clustering": "full_graph_complex_portal_connected_components_all_screens",
        "orion_registered_p1_p8_map": orion_p1_p8_map,
        "orion_registered_p1_p8_holm": orion_p1_p8_holm,
        "orion_registered_secondary_map": orion_sec_map,
        "orion_registered_secondary_holm": orion_sec_holm,
        "summary": summary_by_ds,
        "contrasts": contrasts_all,
        "contrasts_untouched": contrasts_unt,
    }
    (CONF_DIR / "master_confirmatory_stats.json").write_text(json.dumps(master, indent=2))

    # Build human-readable Markdown report
    present_all = [d for d in ALL_DATASETS if d in summary_by_ds]
    lines = ["# Master Benchmark Report (v1.2.2)\n"]
    lines.append("All paired confidence intervals and sign-flip p-values use full-graph Complex Portal connected-component clustering across every screen.\n")
    for sl_lbl, sl_key in [
        ("Primary Slice: Non-Development-Overlapping Splits (fold 0 / seed 1, second scoring) + Prospective X-Atlas/Orion HEK293T", "untouched"),
        ("Full Cross-Validation / All Splits (exploratory) + Prospective Orion HEK293T", "all"),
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
            "go_lsa_svd_krr",
            "go_lsa_svd_krr_selfDO",
            "genepert_ridge",
            "genepert_ridge_selfDO",
            "untyped_go_krr",
            "untyped_go_krr_selfDO",
            "complex_only_vi",
            "complex_only_vi_selfDO",
            "flat_concat_vi",
            "flat_concat_vi_selfDO",
            "random_7group_mkl_vi",
            "random_7group_mkl_vi_selfDO",
            "cpx_vs_rest_2block_vi",
            "cpx_vs_rest_2block_vi_selfDO",
            "cpx_plus_direct_go_vi",
            "cpx_plus_direct_go_vi_selfDO",
            "mkl_go_obo_true_vi",
            "mkl_go_obo_true_vi_selfDO",
            "mkl_goplus_no_vi",
            "ckg_pert_no_selfdo",
            "ckg_pert",
            "ckg_pert_widegrid",
            "ckg_pert_top1000",
            "ckg_pert_pre2022_gaf",
            "TxPert_GO_untyped_selfDO",
            "TxPert_CKG_only_selfDO",
            "TxPert_MG_STRING_untypedGO_selfDO",
            "TxPert_MG_STRING_CKG_selfDO",
            "PertAdapt_GO_untyped_selfDO",
            "PertAdapt_CKG_selfDO",
            "NN_PRESAGE_MSigDB_GO_selfDO",
            "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO",
            "NN_PRESAGE_Knowledge_35_selfDO",
            "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO",
            "NN_PRESAGE_Full_40_selfDO",
            "NN_PRESAGE_Full_40_plus_CKG_selfDO",
            "KRR_PRESAGE_Knowledge_35_selfDO",
            "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO",
            "KRR_PRESAGE_Full_40_selfDO",
            "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
            "string_plus_untyped_go_selfDO",
            "string_plus_ckg_pert",
            "track_b_other_only_selfDO",
            "track_b_other_plus_ckg_pert",
        ]
        lines.append("| Model | " + " | ".join(DS_SHORT[d] for d in present_all) + " |")
        lines.append("|---|" + "|".join(["---:" for _ in present_all]) + "|")
        for km in key_models:
            vals = []
            any_p = False
            for d in present_all:
                if km in summary_by_ds[d] and summary_by_ds[d][km].get(sl_key):
                    vals.append(f"{summary_by_ds[d][km][sl_key]['r_sys']:.4f}")
                    any_p = True
                else:
                    vals.append("--")
            if any_p:
                lines.append(f"| `{km}` | " + " | ".join(vals) + " |")
        lines.append("")

    for sl_lbl, cdict in [
        ("Paired Contrasts (Primary Slice: fold 0 / seed 1 + Prospective Orion HEK293T)", contrasts_unt),
        ("Paired Contrasts (Full CV, global Holm in parens)", contrasts_all),
    ]:
        lines.append(f"## {sl_lbl}\n")
        lines.append("| Contrast | Metric | Stratum | " + " | ".join(DS_SHORT[d] for d in present_all) + " |")
        lines.append("|---|---|---|" + "|".join(["---:" for _ in present_all]) + "|")
        for cname, info in cdict.items():
            cells = []
            for d in present_all:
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

    # 3. Generate LaTeX macros (3 decimals for compact prose consistency, 4 decimals available with .4 suffix)
    mlines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.2.2) — DO NOT EDIT BY HAND",
        "\\newcommand{\\ckgval}[1]{\\csname ckgval@#1\\endcsname}",
    ]
    for ds, dmap in summary_by_ds.items():
        dtag = DS_SHORT[ds]
        cnt = dmap["_counts"]
        for ck in ("n_obs", "n_unique_genes", "n_untouched", "n_clusters", "n_no_cpx", "n_has_cpx", "n_untouched_no_cpx", "n_untouched_has_cpx"):
            mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.{ck}\\endcsname{{{cnt[ck]:,}}}")
        for mname, md in dmap.items():
            if mname.startswith("_") or mname.endswith("_ens"):
                continue
            for sl in ("all", "untouched", "no_cpx", "has_cpx", "untouched_no_cpx", "untouched_has_cpx"):
                if not md.get(sl):
                    continue
                for mk in METRIC_KEYS:
                    v = md[sl][mk]
                    suffix = "" if sl == "all" else f".{sl}"
                    mlines.append(f"\\expandafter\\newcommand\\csname ckgval@{dtag}.{mname}{suffix}.{mk}\\endcsname{{{v:.3f}}}")
    MACRO_OUT.parent.mkdir(parents=True, exist_ok=True)
    MACRO_OUT.write_text("\n".join(mlines) + "\n")

    # 4. Auto-generate Table 1 (template-sized \scriptsize, NO shrink, matched +shift on every comparator!)
    t1_datasets = [d for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds]
    # Table 1 rows (template-sized \scriptsize, NO shrink, matched +shift on every comparator)
    t1_rows = [
        ("Constant train mean (no shift)", "train_mean", "single"),
        ("Curveball-shuffled CKG (no shift)", "shuffled_ckg", "single"),
        ("scGPT / GEARS (frozen, no shift)", "__scgpt_gears__", "single"),
        ("LPM two-sided (+shift)", "lpm_selftrained_exact_selfDO", "single"),
        ("GO-Plus SVD-128 (+shift)", "go_lsa_svd_krr_selfDO", "single"),
        ("GenePert (GenePT ridge, +shift)", "genepert_ridge_selfDO", "single"),
        ("Untyped GO KRR (+shift)", "untyped_go_krr_selfDO", "single"),
        ("Complex Portal only (+shift)", "complex_only_vi_selfDO", "single"),
        ("Flat concat GO-Plus (+shift)", "flat_concat_vi_selfDO", "single"),
        ("Random 7-group MKL (+shift)", "random_7group_mkl_vi_selfDO", "single"),
        ("Complex $|$ flat GO 2-blk (+shift)", "cpx_vs_rest_2block_vi_selfDO", "single"),
        ("GO-Plus edge-only MKL (+shift)", "mkl_go_obo_true_vi_selfDO", "single"),
        ("TxPert$^{\\ddagger}$ (untyped GO, +shift)", "TxPert_GO_untyped_selfDO", "single"),
        ("TxPert$^{\\ddagger}$ (CKG multi-graph, +shift)", "TxPert_CKG_only_selfDO", "single"),
        ("PertAdapt$^{\\ddagger}$ (untyped GO, +shift)", "PertAdapt_GO_untyped_selfDO", "single"),
        ("PertAdapt$^{\\ddagger}$ (CKG, +shift)", "PertAdapt_CKG_selfDO", "single"),
        ("PRESAGE KRR K35 (+shift)", "KRR_PRESAGE_Knowledge_35_selfDO", "single"),
        ("PRESAGE KRR K35 + CKG (+shift)", "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO", "single"),
        ("CKG-Pert (7-block, +shift)", "ckg_pert", "single"),
        ("PRESAGE GAT$^{\\ddagger}$ F40 (+shift)", "NN_PRESAGE_Full_40_selfDO", "multi"),
        ("PRESAGE GAT$^{\\ddagger}$ F40 + CKG (+shift)", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "multi"),
        ("PRESAGE KRR F40 (+shift)", "KRR_PRESAGE_Full_40_selfDO", "multi"),
        ("PRESAGE F40 Tier-MKL (+shift)", "KRR_PRESAGE_F40_TierMKL_selfDO", "multi"),
        ("PRESAGE KRR F40 + CKG (+shift)", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "multi"),
        ("PRESAGE F40 Tier-MKL+Cpx (+shift)", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "multi"),
        ("STRING + CKG-Pert (+shift)", "string_plus_ckg_pert", "multi"),
        ("Cross-screen transfer (+shift)", "track_b_other_only_selfDO", "multi"),
        ("Cross-screen + CKG-Pert (+shift)", "track_b_other_plus_ckg_pert", "multi"),
    ]

    def write_master_table(sl_key: str, out_name: str, caption: str, label: str):
        best_rs: Dict[Tuple[str, str], float] = {}
        best_tm: Dict[Tuple[str, str], float] = {}
        for grp in ("single", "multi"):
            grp_keys = [mk for _, mk, g in t1_rows if g == grp and not mk.startswith("__")]
            for ds in t1_datasets:
                rs_vals = [round(summary_by_ds[ds][mk][sl_key]["r_sys"], 3) for mk in grp_keys if mk in summary_by_ds.get(ds, {}) and summary_by_ds[ds][mk].get(sl_key)]
                tm_vals = [round(summary_by_ds[ds][mk][sl_key]["top20_mse"], 3) for mk in grp_keys if mk in summary_by_ds.get(ds, {}) and summary_by_ds[ds][mk].get(sl_key)]
                if rs_vals:
                    br = max(rs_vals)
                    if sum(1 for v in rs_vals if v >= br - 1e-9) <= 3:
                        best_rs[(grp, ds)] = br
                if tm_vals:
                    bt = min(tm_vals)
                    if sum(1 for v in tm_vals if v <= bt + 1e-9) <= 3:
                        best_tm[(grp, ds)] = bt

        col_hdrs = []
        for ds in t1_datasets:
            cnt = summary_by_ds[ds]["_counts"]
            if ds == "orion_hek293t":
                col_hdrs.append(f"Orion* ({cnt['n_obs']:,})")
            elif sl_key == "untouched":
                col_hdrs.append(f"{DS_SHORT[ds]} ({cnt['n_untouched']:,})")
            else:
                if cnt["n_obs"] != cnt["n_unique_genes"]:
                    col_hdrs.append(f"{DS_SHORT[ds]} ({cnt['n_obs']:,}/{cnt['n_unique_genes']:,}g)")
                else:
                    col_hdrs.append(f"{DS_SHORT[ds]} ({cnt['n_obs']:,})")

        t1_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.2.2) — DO NOT EDIT BY HAND",
            "\\begin{table*}[t]",
            f"\\caption{{{caption}\\label{{{label}}}}}",
            "\\centering",
            "\\scriptsize",
            "\\renewcommand{\\arraystretch}{0.91}",
            "\\setlength{\\tabcolsep}{2.2pt}",
            "\\begin{tabular}{@{}l" + "c" * len(t1_datasets) + "@{}}",
            "\\toprule",
            "Model & " + " & ".join(col_hdrs) + " \\\\",
            "\\midrule",
        ]
        mid_breaks = {"genepert_ridge_selfDO", "mkl_go_obo_true_vi_selfDO", "ckg_pert", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO"}
        for lbl, mkey, grp in t1_rows:
            if mkey == "__scgpt_gears__":
                cells = []
                for ds in t1_datasets:
                    s_m = summary_by_ds[ds].get("scgpt_covered", {}).get(sl_key)
                    g_m = summary_by_ds[ds].get("gears", {}).get(sl_key)
                    if s_m and g_m:
                        cells.append(f"{s_m['r_sys']:.3f} / {g_m['r_sys']:.3f}")
                    else:
                        cells.append("--")
                t1_lines.append("scGPT (covered) / GEARS (archived) & " + " & ".join(cells) + " \\\\")
                continue
            cells = []
            for ds in t1_datasets:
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
        t1_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        (MACRO_OUT.parent / out_name).write_text("\n".join(t1_lines) + "\n")

    write_master_table(
        "untouched",
        "gen_table1_untouched.tex",
        "Exploratory benchmark on non-development-overlapping splits (fold~0 Nadig/GWPS, seed~1 K562/RPE1; $n{=}2{,}272$, second scoring) and prospective Orion* (PIE 4{,}297-target release, 5-fold CV, pre-2024 GO-Plus/GAF). Entries show $r_{\\mathrm{sys}}$ ($\\uparrow$) and top-20 MSE ($\\downarrow$, parentheses); scGPT uses covered targets (107/272 K562, 171/384 RPE1) beside archived GEARS ($r_{\\mathrm{sys}}$, no shift); K35/F40 = 35/40-source PRESAGE; $^{\\ddagger}$local pseudobulk neural adaptations. Rows below archived baselines include +shift; bold marks column best within single-screen non-wet-lab vs multi-source/cross-screen tiers.",
        "tab:master",
    )
    write_master_table(
        "all",
        "gen_table1_master.tex",
        "Full cross-validation Perturb-seq benchmark across all folds/seeds plus prospective X-Atlas/Orion HEK293T. Format as in Table~\\ref{tab:master}.",
        "tab:master_full",
    )

    # 5. Auto-generate Table 2 (PRIMARY SLICE + Orion HEK293T, readable 7pt \scriptsize, NO shrink!)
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

    def short_delta(x: float) -> str:
        s = f"{x:+.3f}"
        return s.replace("+0.", "+.").replace("-0.", "-.")

    def short_seed(x: float) -> str:
        s = f"{x:+.2f}"
        return s.replace("+0.", "+.").replace("-0.", "-.")

    neural_ckeys = {
        "H4a_TxPert_CKGDO_vs_GODO_rsys",
        "H4f_PRESAGE_F40_CKGDO_vs_DO_rsys",
        "H4i_PertAdapt_CKGDO_vs_GODO_rsys",
    }

    t2_rows = [
        ("CKG vs Untyped GO (+shift)", "H1a_CKG_vs_UntypedGODO_rsys"),
        ("CKG vs Flat concat (no shift)", "H1b_CKGnoDO_vs_FlatConcatVI_rsys"),
        ("CKG vs Random 7-grp (no shift)", "S1a_CKGnoDO_vs_Rand7MKL_rsys"),
        ("CKG vs Complex $|$ GO 2-blk", "S1e_CKGnoDO_vs_CpxRest2Blk_rsys"),
        ("GO-Plus vs no-ldef edges", "H2a_GOPlus_vs_NoLdef_rsys"),
        ("Residual-wt vs IDF (no shift)", "H2b_VI_vs_noVI_rsys"),
        ("CKG vs GenePert (+shift)", "H3i_CKG_vs_GenePert_DO_rsys"),
        ("CKG vs PRESAGE KRR K35", "H3k_CKG_vs_PRESAGE_KRR_K35DO_rsys"),
        ("CKG vs PRESAGE KRR F40 (all)", "H3l_CKG_vs_PRESAGE_KRR_F40DO_rsys"),
        ("\\quad $\\ge$2 complex mates", "H3l_CKG_vs_PRESAGE_KRR_F40DO_hasCPX"),
        ("\\quad $<$2 complex mates", "H3l_CKG_vs_PRESAGE_KRR_F40DO_noCPX"),
        ("KRR F40+CKG vs KRR F40", "H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_rsys"),
        ("\\quad vs F40+Untyped GO", "F1d_F40CKG_vs_F40UntypedGO_rsys"),
        ("\\quad vs F40+MSigDB GO", "F1f_F40CKG_vs_F40MSigDBGO_rsys"),
        ("\\quad vs F40+Cpx$|$GO 2-blk", "F1b_F40CKG_vs_F402Blk_rsys"),
        ("F40 Tier-MKL+Cpx vs Tier-MKL", "F3a_TierMKLCpx_vs_TierMKL_rsys"),
        ("TxPert$^{\\ddagger}$ CKG vs GO ($s_0/s_1/s_2$)", "H4a_TxPert_CKGDO_vs_GODO_rsys"),
        ("PRESAGE GAT$^{\\ddagger}$ F40+CKG", "H4f_PRESAGE_F40_CKGDO_vs_DO_rsys"),
        ("PertAdapt$^{\\ddagger}$ CKG vs GO", "H4i_PertAdapt_CKGDO_vs_GODO_rsys"),
    ]
    t2_breaks = {
        "H2b_VI_vs_noVI_rsys",
        "F3a_TierMKLCpx_vs_TierMKL_rsys",
    }

    t2_datasets = [d for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds]
    for sl_name, csrc, out_tex, cap, lbl in [
        (
            "untouched",
            contrasts_unt,
            "gen_table2_ablations.tex",
            "Paired $\\Delta r_{\\mathrm{sys}}$ on exploratory splits (fold~0 / seed~1, second scoring) and prospective Orion* (5-fold CV; K35/F40 = 35/40-source PRESAGE). Kernel rows give full-graph Complex Portal component-cluster 95\\% bootstrap interval half-width ($\\pm(\\mathrm{CI}_{\\mathrm{hi}}-\\mathrm{CI}_{\\mathrm{lo}})/2$, asymmetric bounds in report; 5{,}000 draws; leading zeros omitted) and sign-flip significance ($^{*}p{<}0.05$, $^{**}p{<}0.01$, $^{***}p{<}0.001$; 10{,}000 perms): active screens use within-row Holm; Orion* uses registered 8-test primary Holm (all $p_{\\mathrm{Holm}}{\\ge}0.16$), with $^{\\dagger}$for registered secondary fusion ($p{=}0.001$, 3-test $p_{\\mathrm{Holm}}{=}0.004$) and exploratory post-hoc rows. Neural rows ($^{\\ddagger}$) omit seed-pooled stars and report individual seeds $s_0/s_1/s_2$.",
            "tab:contrasts",
        ),
        (
            "all",
            contrasts_all,
            "gen_table2_fullcv.tex",
            "Paired contrasts on exploratory full cross-validation plus prospective X-Atlas/Orion HEK293T. Format as in Table~\\ref{tab:contrasts}.",
            "tab:contrasts_fullcv",
        ),
    ]:
        hdr_cols = [("Orion*" if d == "orion_hek293t" else DS_SHORT[d]) for d in t2_datasets]
        t2_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.2.2) — DO NOT EDIT BY HAND",
            "\\begin{table*}[t]",
            f"\\caption{{{cap}\\label{{{lbl}}}}}",
            "\\centering",
            "\\scriptsize",
            "\\renewcommand{\\arraystretch}{0.91}",
            "\\setlength{\\tabcolsep}{1.2pt}",
            "\\begin{tabular}{@{}l" + "c" * len(t2_datasets) + "@{}}",
            "\\toprule",
            "Contrast (matched shift) & " + " & ".join(hdr_cols) + " \\\\",
            "\\midrule",
        ]
        for rlbl, ckey in t2_rows:
            per_ds = csrc.get(ckey, {}).get("per_dataset", {})
            cells = []
            for ds in t2_datasets:
                r = per_ds.get(ds)
                if r is None:
                    cells.append("--")
                elif ckey in neural_ckeys and r.get("seed_deltas"):
                    sd_txt = "/".join(short_seed(x) for x in r["seed_deltas"])
                    cells.append(sd_txt)
                else:
                    if ds == "orion_hek293t":
                        if "p_holm_orion_registered" in r:
                            st = sig_stars(r["p_holm_orion_registered"])
                        elif ckey == "H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_rsys":
                            st = "$^{\\dagger}$"
                        else:
                            st = ""
                    else:
                        st = sig_stars(r["p_holm"])
                    hw = 0.5 * (r["ci_hi"] - r["ci_lo"])
                    hw_s = f"{hw:.3f}".replace("0.", ".")
                    cells.append(f"{short_delta(r['delta'])}{st}\\,($\\pm${hw_s})")
            t2_lines.append(f"{rlbl} & " + " & ".join(cells) + " \\\\")
            if ckey in t2_breaks:
                t2_lines.append("\\midrule")
        t2_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        (MACRO_OUT.parent / out_tex).write_text("\n".join(t2_lines) + "\n")

    print(
        f"Wrote {CONF_DIR / 'master_confirmatory_stats.json'}, {CONF_DIR / 'MASTER_CONFIRMATORY_REPORT.md'}, "
        f"{MACRO_OUT}, gen_table1_untouched.tex, gen_table1_master.tex, gen_table2_ablations.tex, and gen_table2_fullcv.tex"
    )


if __name__ == "__main__":
    main()
