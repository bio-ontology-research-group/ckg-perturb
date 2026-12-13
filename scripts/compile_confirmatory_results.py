"""Compile all Perturb-seq benchmark results (v1.3.0) across two-block Complex Portal | flat GO,
tested 7-block CKG-Pert and GO-Plus extensions, controlled ablations, GEARS/scGPT diagnosis,
two-sided LPM, GenePert, GO-Plus SVD, PRESAGE (KRR, Tier-MKL, local GATPool, and official
unmodified Genentech/PRESAGE parity), local TxPert and PertAdapt plug-ins, matched single-screen
retrained official ArcInstitute/PIE, and two pre-registered single-shot prospective X-Atlas/Orion
holdouts (HEK293T n=4,297 and HCT116 n=8,987).

Uses full-graph Complex Portal connected-component cluster inference across every screen,
explicit asymmetric percentile 95% cluster bootstrap intervals (no symmetric +/- half-widths),
per-seed deltas for neural plug-ins, and contract-locked Holm-Bonferroni correction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
PROSPECTIVE_DATASETS = ["orion_hek293t", "orion_hct116"]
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
    "orion_hek293t": "HEK",
    "orion_hct116": "HCT",
}


def load_complex_graph() -> Tuple[Dict[str, set], Dict[str, set]]:
    """Load Complex Portal memberships for full-graph connected-component clustering."""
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
    if ds in ("orion_hek293t", "orion_hct116"):
        ctx = "hek293t" if ds == "orion_hek293t" else "hct116"
        p = CONF_DIR / f"orion_prospective_{ctx}_per_pert.npz"
        jp = CONF_DIR / f"orion_prospective_{ctx}.json"
        z = np.load(p, allow_pickle=True)
        genes = [str(g) for g in z["eval_genes"].tolist()]
        fold_ids = z["fold_ids"]
        no_cpx = z["no_cpx_mask"].astype(bool)
        has_cpx = ~no_cpx
        if "has_cpx_mask" in z.files:
            assert np.array_equal(z["has_cpx_mask"].astype(bool), has_cpx), f"has_cpx/no_cpx mismatch in {ds}"
        assert not np.any(has_cpx & no_cpx) and np.all(has_cpx | no_cpx), f"Stratum overlap/gap in {ds}"
        untouched = np.ones(len(genes), dtype=bool)
        clusters = compute_complex_component_ids(genes, gene_cpx, cpx_mem)
        models: Dict[str, Dict[str, np.ndarray]] = {}
        for k in z.files:
            if "__" not in k:
                continue
            vname, mk = k.rsplit("__", 1)
            if mk in METRIC_KEYS:
                models.setdefault(vname, {})[mk] = z[k].astype(np.float64)
        meta_out: Dict[str, dict] = {"orion": json.loads(jp.read_text())} if jp.exists() else {}
        if ds == "orion_hek293t":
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
        # Uniform naming aliases across screens
        if "mkl_go_edge_only_vi" in models and "mkl_go_obo_true_vi" not in models:
            models["mkl_go_obo_true_vi"] = models["mkl_go_edge_only_vi"]
        if "mkl_go_edge_only_vi_selfDO" in models and "mkl_go_obo_true_vi_selfDO" not in models:
            models["mkl_go_obo_true_vi_selfDO"] = models["mkl_go_edge_only_vi_selfDO"]
        if "KRR_PRESAGE_Full_40_plus_2blk_selfDO" in models and "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO" not in models:
            models["KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO"] = models["KRR_PRESAGE_Full_40_plus_2blk_selfDO"]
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
    has_cpx = ~no_cpx
    assert not np.any(has_cpx & no_cpx), f"Overlap between has_cpx and no_cpx in {ds}"
    assert np.all(has_cpx | no_cpx), f"Incomplete stratum coverage in {ds}"
    untouched = ckg_npz["untouched_mask"].astype(bool) if "untouched_mask" in ckg_npz.files else (fold_ids == 0)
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
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}" if p >= 0.095 else f"{p:.3f}"


def fmt_p_tex(p: float) -> str:
    if p < 1e-3:
        return "<0.001"
    if p < 0.01:
        return f"={p:.3f}"
    if p >= 0.995:
        return "=1.00"
    if p >= 0.095:
        return f"={p:.2f}"
    return f"={p:.3f}"


def fmt_p_exact_tex(p: float) -> str:
    """Exact relation-prefixed p-value formatting (never produces '= <')."""
    if p < 1e-4:
        return "<0.0001"
    if p < 0.01:
        return f"={p:.4f}"
    if p >= 0.995:
        return "=1.00"
    if p >= 0.095:
        return f"={p:.2f}"
    return f"={p:.3f}"


def fmt_signed(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}"


def fmt_ci(lo: float, hi: float, nd: int = 3) -> str:
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def load_orion_contract_families(contrast_specs: list) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Read PROSPECTIVE_ORION_CONTRACT.json directly so HEK293T Holm families match the frozen contract."""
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
                    f"Registered Orion HEK293T contrast {item['id']} ({ma} vs {mb}, {metric}) missing from contrast_specs"
                )
            out[spec_lookup[(ma, mb, metric)]] = item["id"]
        return out

    primary_map = _resolve(contract["primary_contrasts"])
    secondary_map = _resolve(contract["secondary_contrasts"])
    assert len(primary_map) == len(contract["primary_contrasts"]), "Incomplete Orion HEK293T primary family map"
    assert len(secondary_map) == len(contract["secondary_contrasts"]), "Incomplete Orion HEK293T secondary family map"
    return primary_map, secondary_map


def load_hct116_contract_families(contrast_specs: list) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Read PROSPECTIVE_HCT116_CONTRACT.json directly so HCT116 Holm families match the frozen contract."""
    contract_p = PKG_DIR / "PROSPECTIVE_HCT116_CONTRACT.json"
    contract = json.loads(contract_p.read_text())
    alias = {
        "mkl_go_edge_only_vi": "mkl_go_obo_true_vi",
        "mkl_go_edge_only_vi_selfDO": "mkl_go_obo_true_vi_selfDO",
        "KRR_PRESAGE_Full_40_plus_2blk_selfDO": "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO",
    }
    spec_lookup: Dict[Tuple[str, str, str, str], str] = {}
    for cname, ma, mb, metric, stratum, _ds_list, _is_prim in contrast_specs:
        spec_lookup[(ma, mb, metric, stratum)] = cname

    def _resolve(entries: list) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for item in entries:
            ma = alias.get(item["model_a"], item["model_a"])
            mb = alias.get(item["model_b"], item["model_b"])
            metric = item["metric"]
            stratum = item["stratum"]
            key = (ma, mb, metric, stratum)
            if key not in spec_lookup:
                raise KeyError(
                    f"Registered HCT116 contrast {item['id']} ({ma} vs {mb}, {metric}, {stratum}) missing from contrast_specs"
                )
            out[spec_lookup[key]] = item["id"]
        return out

    primary_map = _resolve(contract["primary_contrasts"])
    secondary_map = _resolve(contract["secondary_contrasts"])
    assert len(primary_map) == len(contract["primary_contrasts"]), "Incomplete HCT116 primary family map"
    assert len(secondary_map) == len(contract["secondary_contrasts"]), "Incomplete HCT116 secondary family map"
    return primary_map, secondary_map


def load_official_presage_parity(all_loaded: dict) -> dict:
    """Load official unmodified Genentech/PRESAGE parity outputs (JSON + per-pert NPZ) and compute paired contrasts."""
    out: Dict[str, dict] = {}
    combined_p = CONF_DIR / "presage_official_parity.json"
    ds_data: Dict[str, dict] = {}
    if combined_p.exists():
        raw = json.loads(combined_p.read_text())
        ds_data = raw.get("datasets", {})
    else:
        for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
            p = CONF_DIR / f"presage_official_parity_{ds}.json"
            if p.exists():
                ds_data[ds] = json.loads(p.read_text()).get("variants", {})
    if not ds_data:
        return {}

    for ds, vmap in ds_data.items():
        entry = {"variants": vmap, "paired_contrasts": {}}
        npz_p = CONF_DIR / f"presage_official_parity_{ds}_per_pert.npz"
        if npz_p.exists() and ds in all_loaded:
            b = all_loaded[ds]
            unt_idx = np.where(b["untouched"])[0]
            unt_genes = [b["genes"][i] for i in unt_idx]
            unt_clusters = [b["clusters"][i] for i in unt_idx]
            z = np.load(npz_p, allow_pickle=True)
            z_genes = [str(g) for g in z["genes"].tolist()]
            assert z_genes == unt_genes, f"Official PRESAGE gene mismatch on {ds}"
            pairs = [
                ("2blk_vs_OffK35", "cpx_vs_rest_2block_vi_selfDO", "Official_PRESAGE_K35_selfDO__mean_r_sys"),
                ("2blk_vs_OffF40", "cpx_vs_rest_2block_vi_selfDO", "Official_PRESAGE_F40_selfDO__mean_r_sys"),
                ("TierMKLCpx_vs_OffF40", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "Official_PRESAGE_F40_selfDO__mean_r_sys"),
                ("TierMKLCpx_vs_OffF40Cpx", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "Official_PRESAGE_F40_plus_Cpx_selfDO__mean_r_sys"),
                ("OffF40Cpx_vs_OffF40", "Official_PRESAGE_F40_plus_Cpx_selfDO__mean_r_sys", "Official_PRESAGE_F40_selfDO__mean_r_sys"),
                ("OffF40_vs_LocalGATF40", "Official_PRESAGE_F40_selfDO__mean_r_sys", "NN_PRESAGE_Full_40_selfDO"),
                ("OffK35_vs_LocalGATK35", "Official_PRESAGE_K35_selfDO__mean_r_sys", "NN_PRESAGE_Knowledge_35_selfDO"),
            ]
            for pname, ka, kb in pairs:
                va = z[ka].astype(np.float64) if ka in z.files else (b["models"][ka]["r_sys"][unt_idx] if ka in b["models"] else None)
                vb = z[kb].astype(np.float64) if kb in z.files else (b["models"][kb]["r_sys"][unt_idx] if kb in b["models"] else None)
                if va is None or vb is None:
                    continue
                boot = paired_gene_bootstrap(va, vb, unt_clusters, n_boot=5000, seed=20261208)
                pval = paired_gene_signflip_p(va, vb, unt_clusters, n_perm=10000, seed=20261208)
                entry["paired_contrasts"][pname] = {
                    "mean_a": float(np.mean(va)),
                    "mean_b": float(np.mean(vb)),
                    "n_obs": len(unt_genes),
                    "n_clusters": len(set(unt_clusters)),
                    **boot,
                    "p_raw": pval,
                }
        out[ds] = entry
    return out


def main():
    gene_cpx, cpx_mem = load_complex_graph()
    all_loaded = {}
    missing_req = []
    for ds in ALL_DATASETS:
        if ds == "orion_hek293t":
            p = CONF_DIR / "orion_prospective_hek293t_per_pert.npz"
        elif ds == "orion_hct116":
            p = CONF_DIR / "orion_prospective_hct116_per_pert.npz"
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
            + ". Download per_pert_metrics_v1.3.0.tar.gz from GitHub Release v1.3.0 into results/confirmatory/ "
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
        has_cpx_clusters = len({c for c, h in zip(clusters, has_cpx) if h})
        unt_has_cpx_clusters = len({c for c, h in zip(clusters, unt_has_cpx) if h})
        summary_by_ds[ds] = {
            "_counts": {
                "n_obs": len(genes),
                "n_unique_genes": len(set(genes)),
                "n_clusters": len(set(clusters)),
                "n_has_cpx_clusters": has_cpx_clusters,
                "n_untouched": int(unt.sum()),
                "n_untouched_unique_genes": len(set(unt_genes)),
                "n_untouched_clusters": len({c for c, u in zip(clusters, unt) if u}),
                "n_untouched_has_cpx_clusters": unt_has_cpx_clusters,
                "n_untouched_no_cpx": int(unt_no_cpx.sum()),
                "n_untouched_has_cpx": int(unt_has_cpx.sum()),
                "n_no_cpx": int(no_cpx.sum()),
                "n_has_cpx": int(has_cpx.sum()),
            }
        }
        if "orion" in b["meta"] and "mean_vi_pruning_frac" in b["meta"]["orion"]:
            summary_by_ds[ds]["_counts"]["vi_pruning_frac"] = float(b["meta"]["orion"]["mean_vi_pruning_frac"])
        elif "fusion" in b["meta"] and "pruning_diagnostic" in b["meta"]["fusion"]:
            summary_by_ds[ds]["_counts"]["vi_pruning_frac"] = float(
                b["meta"]["fusion"]["pruning_diagnostic"]["overall_frac_pruned"]
            )
        # Extract mean normalized MKL complex weight share from saved per_split diagnostics
        splits_mkl = None
        if "orion" in b["meta"] and "ckg_pert" in b["meta"]["orion"].get("summary", {}):
            splits_mkl = b["meta"]["orion"]["summary"]["ckg_pert"].get("per_split")
        elif "ckg" in b["meta"] and "ckg_pert" in b["meta"]["ckg"].get("variants", {}):
            splits_mkl = b["meta"]["ckg"]["variants"]["ckg_pert"].get("per_split")
        if splits_mkl:
            cpx_shares, dir_shares, br_shares = [], [], []
            for sp in splits_mkl:
                wd = sp.get("w", {})
                sw = sum(wd.values()) or 1.0
                cpx_shares.append(wd.get("complex", 0.0) / sw)
                dir_shares.append(wd.get("goplus_enriched_dir", 0.0) / sw)
                br_shares.append(wd.get("goplus_sharp_bridge", 0.0) / sw)
            summary_by_ds[ds]["_counts"]["mkl_cpx_share"] = float(np.mean(cpx_shares))
            summary_by_ds[ds]["_counts"]["mkl_dir_share"] = float(np.mean(dir_shares))
            summary_by_ds[ds]["_counts"]["mkl_bridge_share"] = float(np.mean(br_shares))
            summary_by_ds[ds]["_counts"]["mkl_dir_plus_bridge_share"] = float(np.mean(dir_shares) + np.mean(br_shares))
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
            if "cpx_vs_rest_2block_vi_selfDO" in b["models"]:
                summary_by_ds[ds]["2blk_on_scgpt_covered"] = {
                    "all": {mk: float(np.mean(b["models"]["cpx_vs_rest_2block_vi_selfDO"][mk][cov_all])) for mk in METRIC_KEYS} if cov_all.any() else {},
                    "untouched": {mk: float(np.mean(b["models"]["cpx_vs_rest_2block_vi_selfDO"][mk][cov_unt])) for mk in METRIC_KEYS} if cov_unt.any() else {},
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

    # 2. Hypothesis & controlled contrast specifications
    orig_6 = MAIN_DATASETS + ["replogle_k562_gwps_cpx_ood"]
    all_8 = ALL_DATASETS
    main_and_prosp = PRIMARY_TABLE_DATASETS
    hct_only = ["orion_hct116"]

    contrast_specs = [
        # --- Core 2-block Complex | flat GO separation contrasts (uniform across all 8 screens) ---
        ("C2blk_vs_UntypedGODO_rsys", "cpx_vs_rest_2block_vi_selfDO", "untyped_go_krr_selfDO", "r_sys", "all", all_8, False),
        ("C2blk_vs_FlatConcatDO_rsys", "cpx_vs_rest_2block_vi_selfDO", "flat_concat_vi_selfDO", "r_sys", "all", all_8, False),
        ("C2blk_vs_FlatConcat_noDO_rsys", "cpx_vs_rest_2block_vi", "flat_concat_vi", "r_sys", "all", all_8, False),
        ("C2blk_vs_Rand7_noDO_rsys", "cpx_vs_rest_2block_vi", "random_7group_mkl_vi", "r_sys", "all", all_8, False),
        ("C2blk_vs_GenePertDO_rsys", "cpx_vs_rest_2block_vi_selfDO", "genepert_ridge_selfDO", "r_sys", "all", all_8, False),
        ("C2blk_vs_GOSVDDO_rsys", "cpx_vs_rest_2block_vi_selfDO", "go_lsa_svd_krr_selfDO", "r_sys", "all", all_8, False),
        ("C2blk_vs_LPMDO_rsys", "cpx_vs_rest_2block_vi_selfDO", "lpm_selftrained_exact_selfDO", "r_sys", "all", MAIN_DATASETS, False),
        ("C2blk_vs_K35DO_rsys", "cpx_vs_rest_2block_vi_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys", "all", main_and_prosp, False),
        ("C2blk_vs_F40DO_rsys", "cpx_vs_rest_2block_vi_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_prosp, False),
        ("C2blk_vs_F40DO_hasCPX", "cpx_vs_rest_2block_vi_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "has_cpx", main_and_prosp, False),
        ("C2blk_vs_F40DO_noCPX", "cpx_vs_rest_2block_vi_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "no_cpx", main_and_prosp, False),
        ("CKG_vs_2blkDO_rsys", "ckg_pert", "cpx_vs_rest_2block_vi_selfDO", "r_sys", "all", all_8, False),
        # --- HCT116 registered IDF-only contrasts ---
        ("HCT_H1_2blkIDF_vs_UntypedGO", "cpx_vs_rest_2block_idf_selfDO", "untyped_go_krr_selfDO", "r_sys", "all", hct_only, False),
        ("HCT_H2_2blkIDF_vs_FlatIDF", "cpx_vs_rest_2block_idf_selfDO", "flat_concat_idf_selfDO", "r_sys", "all", hct_only, False),
        ("HCT_H3_2blkIDF_vs_F40_hasCPX", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "has_cpx", hct_only, False),
        ("HCT_S1_2blkVI_vs_2blkIDF", "cpx_vs_rest_2block_vi_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys", "all", hct_only, False),
        ("HCT_S5_TierMKLCpxIDF_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", hct_only, False),
        # --- H1: 7-block CKG-Pert vs Untyped GO, Flat concat, Random 7-group, 2-block ablations ---
        ("H1a_CKG_vs_UntypedGO_rsys", "ckg_pert", "untyped_go_krr", "r_sys", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGO_rsys20", "ckg_pert", "untyped_go_krr", "r_sys20", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGO_rdelta", "ckg_pert", "untyped_go_krr", "r_delta", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGO_l2", "ckg_pert", "untyped_go_krr", "l2", "all", orig_6, True),
        ("H1a_CKG_vs_UntypedGODO_rsys", "ckg_pert", "untyped_go_krr_selfDO", "r_sys", "all", all_8, False),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys", "ckg_pert_no_selfdo", "flat_concat_vi", "r_sys", "all", all_8, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rsys20", "ckg_pert_no_selfdo", "flat_concat_vi", "r_sys20", "all", orig_6, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_rdelta", "ckg_pert_no_selfdo", "flat_concat_vi", "r_delta", "all", orig_6, True),
        ("H1b_CKGnoDO_vs_FlatConcatVI_l2", "ckg_pert_no_selfdo", "flat_concat_vi", "l2", "all", orig_6, True),
        ("H1b_CKGnoDO_vs_FlatLegacyVI_rsys", "ckg_pert_no_selfdo", "flat_goplus_vi", "r_sys", "all", orig_6, False),
        ("S1a_CKGnoDO_vs_Rand7MKL_rsys", "ckg_pert_no_selfdo", "random_7group_mkl_vi", "r_sys", "all", all_8, False),
        ("S1b_CKGnoDO_vs_BlockNormEq_rsys", "ckg_pert_no_selfdo", "flat_concat_blocknorm_equal", "r_sys", "all", orig_6, False),
        ("S1c_CKGnoDO_vs_ComplexOnly_rsys", "ckg_pert_no_selfdo", "complex_only_vi", "r_sys", "all", all_8, False),
        ("S1d_CKGnoDO_vs_CpxDirectGO_rsys", "ckg_pert_no_selfdo", "cpx_plus_direct_go_vi", "r_sys", "all", orig_6 + ["orion_hek293t"], False),
        ("S1e_CKGnoDO_vs_CpxRest2Blk_rsys", "ckg_pert_no_selfdo", "cpx_vs_rest_2block_vi", "r_sys", "all", all_8, False),
        # --- H2: GO-Plus logical definitions, residual-agreement weighting, on-target shift, sensitivity ---
        ("H2a_GOPlus_vs_NoLdef_rsys", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys", "all", all_8, True),
        ("H2a_GOPlus_vs_NoLdef_rsys20", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys20", "all", orig_6, True),
        ("H2a_GOPlus_vs_NoLdef_noCPX", "ckg_pert_no_selfdo", "mkl_go_obo_true_vi", "r_sys", "no_cpx", all_8, False),
        ("H2b_VI_vs_noVI_rsys", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys", "all", all_8, True),
        ("H2b_VI_vs_noVI_rsys20", "ckg_pert_no_selfdo", "mkl_goplus_no_vi", "r_sys20", "all", orig_6, True),
        ("H2c_selfDO_gain_rsys", "ckg_pert", "ckg_pert_no_selfdo", "r_sys", "all", all_8, False),
        ("H2c_selfDO_gain_rsys20", "ckg_pert", "ckg_pert_no_selfdo", "r_sys20", "all", all_8, False),
        ("H2c_selfDO_gain_top20mse", "ckg_pert", "ckg_pert_no_selfdo", "top20_mse", "all", all_8, False),
        ("S2a_Top1000VI_vs_FullVI_rsys", "ckg_pert_top1000", "ckg_pert", "r_sys", "all", orig_6, False),
        ("S2b_WideGrid_vs_StdGrid_rsys", "ckg_pert_widegrid", "ckg_pert", "r_sys", "all", orig_6 + ["orion_hek293t"], False),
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
        ("H3i_CKG_vs_GenePert_DO_rsys", "ckg_pert", "genepert_ridge_selfDO", "r_sys", "all", all_8, False),
        ("H3j_CKG_vs_GO_SVD_DO_rsys", "ckg_pert", "go_lsa_svd_krr_selfDO", "r_sys", "all", all_8, False),
        ("H3k_CKG_vs_PRESAGE_KRR_K35DO_rsys", "ckg_pert", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys", "all", main_and_prosp, False),
        ("H3l_CKG_vs_PRESAGE_KRR_F40DO_rsys", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_prosp, False),
        ("H3l_CKG_vs_PRESAGE_KRR_F40DO_hasCPX", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "has_cpx", main_and_prosp, False),
        ("H3l_CKG_vs_PRESAGE_KRR_F40DO_noCPX", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "no_cpx", main_and_prosp, False),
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
        ("H4i_PertAdapt_CKGDO_vs_GODO_top20mse", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped_selfDO", "top20_mse", "all", PERTADAPT_DATASETS, False),
        ("H4j_PertAdapt_CKGDO_vs_GO_rsys", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "r_sys", "all", PERTADAPT_DATASETS, True),
        ("H4j_PertAdapt_CKGDO_vs_GO_l2", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "l2", "all", PERTADAPT_DATASETS, True),
        ("H4j_PertAdapt_CKGDO_vs_GO_top20mse", "PertAdapt_CKG_selfDO", "PertAdapt_GO_untyped", "top20_mse", "all", PERTADAPT_DATASETS, False),
        ("H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_prosp, False),
        ("H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_hasCPX", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "has_cpx", main_and_prosp, False),
        ("H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_noCPX", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "no_cpx", main_and_prosp, False),
        # --- F1-F3: Matched fusion and source-reweighted PRESAGE controls ---
        ("F1a_F40CKG_vs_F40Complex_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_ComplexOnly_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F1b_F40CKG_vs_F402Blk_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F1c_F40CKG_vs_F40Flat_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_FlatConcat_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F1d_F40CKG_vs_F40UntypedGO_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_UntypedGO_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F1e_F40CKG_vs_F40CKGIDF_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_CKG_IDF_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F1f_F40CKG_vs_F40MSigDBGO_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F1g_F40CKG_vs_F40TierMKL_rsys", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F2a_F40Complex_vs_F40_rsys", "KRR_PRESAGE_F40_plus_ComplexOnly_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F2b_F402Blk_vs_F40_rsys", "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F2c_F40Flat_vs_F40_rsys", "KRR_PRESAGE_F40_plus_FlatConcat_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F2d_F40UntypedGO_vs_F40_rsys", "KRR_PRESAGE_F40_plus_UntypedGO_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F2e_F40CKGIDF_vs_F40_rsys", "KRR_PRESAGE_F40_plus_CKG_IDF_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", MAIN_DATASETS + ["orion_hek293t"], False),
        ("F2f_F40MSigDBGO_vs_F40_rsys", "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F2g_F40TierMKL_vs_F40_rsys", "KRR_PRESAGE_F40_TierMKL_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F3a_TierMKLCpx_vs_TierMKL_rsys", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", main_and_prosp, False),
        ("F3b_TierMKLCpxGO_vs_TierMKL_rsys", "KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys", "all", main_and_prosp, False),
        # --- H5: Shuffled null control ---
        ("H5a_CKG_vs_Shuffled_rsys", "ckg_pert", "shuffled_ckg", "r_sys", "all", all_8, True),
        ("H5b_Shuffled_vs_Mean_rsys", "shuffled_ckg", "train_mean", "r_sys", "all", all_8, False),
        # --- E1-E2: Exploratory STRING and cross-screen fusion ---
        ("E1a_STRING_CKG_vs_GO_noDO_rsys", "string_plus_ckg_pert_no_selfdo", "string_plus_untyped_go", "r_sys", "all", orig_6, False),
        ("E1b_STRING_CKG_vs_GO_selfDO_rsys", "string_plus_ckg_pert", "string_plus_untyped_go_selfDO", "r_sys", "all", orig_6, False),
        ("E2a_TrackB_plusCKG_vs_TrackB_noDO_rsys", "track_b_other_plus_ckg_pert_no_selfdo", "track_b_other_only", "r_sys", "all", MAIN_DATASETS, False),
        ("E2b_TrackB_plusCKG_vs_TrackB_selfDO_rsys", "track_b_other_plus_ckg_pert", "track_b_other_only_selfDO", "r_sys", "all", MAIN_DATASETS, False),
    ]

    prosp_set = set(PROSPECTIVE_DATASETS)
    contrast_cache: Dict[Tuple[str, str, str, str, str], Optional[dict]] = {}

    def run_contrast_suite(slice_name: str) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        primary_keys: List[Tuple[str, str]] = []
        primary_raw_ps: List[float] = []

        for cname, ma, mb, metric, stratum, ds_list, is_prim in contrast_specs:
            per_ds = {}
            active_raw_ps = []
            active_valid_ds = []
            for ds in ds_list:
                if ds not in all_loaded:
                    continue
                b = all_loaded[ds]
                eff_slice = "all" if ds in prosp_set else slice_name
                ckey_cache = (ds, ma, mb, metric, f"{eff_slice}:{stratum}")
                if ckey_cache in contrast_cache:
                    cached = contrast_cache[ckey_cache]
                    res = dict(cached) if cached is not None else None
                else:
                    mask = None
                    if eff_slice == "untouched":
                        mask = b["untouched"].copy()
                    if stratum == "no_cpx":
                        mask = b["no_cpx"].copy() if mask is None else (mask & b["no_cpx"])
                    elif stratum == "has_cpx":
                        mask = b["has_cpx"].copy() if mask is None else (mask & b["has_cpx"])
                    if mask is not None and int(mask.sum()) < 5:
                        contrast_cache[ckey_cache] = None
                        continue
                    res = paired_contrast(b, ma, mb, metric=metric, mask=mask)
                    contrast_cache[ckey_cache] = dict(res) if res is not None else None
                if res is not None:
                    per_ds[ds] = res
                    if ds not in prosp_set:
                        active_raw_ps.append(res["p_raw"])
                        active_valid_ds.append(ds)
                        if is_prim:
                            primary_keys.append((cname, ds))
                            primary_raw_ps.append(res["p_raw"])
                    else:
                        res["p_holm"] = res["p_raw"]
            if active_raw_ps:
                adj_row = holm_bonferroni(active_raw_ps)
                for ds, ap in zip(active_valid_ds, adj_row):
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

    # Registered HEK293T 8-test primary (P1-P8) and 3-test secondary families directly from contract
    orion_p1_p8_map, orion_sec_map = load_orion_contract_families(contrast_specs)
    orion_p1_p8_holm: Dict[str, float] = {}
    orion_sec_holm: Dict[str, float] = {}
    if "orion_hek293t" in all_loaded:
        p_keys = [k for k in orion_p1_p8_map if "orion_hek293t" in contrasts_unt.get(k, {}).get("per_dataset", {})]
        assert len(p_keys) == len(orion_p1_p8_map), f"Expected {len(orion_p1_p8_map)} HEK293T primary contrasts, got {len(p_keys)}"
        p_adjs = holm_bonferroni([contrasts_unt[k]["per_dataset"]["orion_hek293t"]["p_raw"] for k in p_keys])
        for k, ap in zip(p_keys, p_adjs):
            orion_p1_p8_holm[k] = ap
            for cdict in (contrasts_unt, contrasts_all):
                cdict[k]["per_dataset"]["orion_hek293t"]["p_holm"] = ap
                cdict[k]["per_dataset"]["orion_hek293t"]["p_holm_orion_registered"] = ap
                cdict[k]["per_dataset"]["orion_hek293t"]["orion_contract_id"] = orion_p1_p8_map[k]

        s_keys = [k for k in orion_sec_map if "orion_hek293t" in contrasts_unt.get(k, {}).get("per_dataset", {})]
        assert len(s_keys) == len(orion_sec_map), f"Expected {len(orion_sec_map)} HEK293T secondary contrasts, got {len(s_keys)}"
        s_adjs = holm_bonferroni([contrasts_unt[k]["per_dataset"]["orion_hek293t"]["p_raw"] for k in s_keys])
        for k, ap in zip(s_keys, s_adjs):
            orion_sec_holm[k] = ap
            for cdict in (contrasts_unt, contrasts_all):
                cdict[k]["per_dataset"]["orion_hek293t"]["p_holm"] = ap
                cdict[k]["per_dataset"]["orion_hek293t"]["p_holm_orion_secondary"] = ap
                cdict[k]["per_dataset"]["orion_hek293t"]["orion_contract_id"] = orion_sec_map[k]

    # Registered HCT116 8-test primary (H1-H8) and 5-test secondary (S1-S5) families directly from contract
    hct_h1_h8_map, hct_sec_map = load_hct116_contract_families(contrast_specs)
    hct_h1_h8_holm: Dict[str, float] = {}
    hct_sec_holm: Dict[str, float] = {}
    hct_by_id: Dict[str, dict] = {}
    if "orion_hct116" in all_loaded:
        h_keys = [k for k in hct_h1_h8_map if "orion_hct116" in contrasts_unt.get(k, {}).get("per_dataset", {})]
        assert len(h_keys) == len(hct_h1_h8_map), f"Expected {len(hct_h1_h8_map)} HCT116 primary contrasts, got {len(h_keys)}"
        h_adjs = holm_bonferroni([contrasts_unt[k]["per_dataset"]["orion_hct116"]["p_raw"] for k in h_keys])
        for k, ap in zip(h_keys, h_adjs):
            cid = hct_h1_h8_map[k]
            hct_h1_h8_holm[k] = ap
            for cdict in (contrasts_unt, contrasts_all):
                cdict[k]["per_dataset"]["orion_hct116"]["p_holm"] = ap
                cdict[k]["per_dataset"]["orion_hct116"]["p_holm_hct_registered"] = ap
                cdict[k]["per_dataset"]["orion_hct116"]["hct_contract_id"] = cid
            hct_by_id[cid] = dict(contrasts_unt[k]["per_dataset"]["orion_hct116"], contrast_key=k, family="primary")

        hs_keys = [k for k in hct_sec_map if "orion_hct116" in contrasts_unt.get(k, {}).get("per_dataset", {})]
        assert len(hs_keys) == len(hct_sec_map), f"Expected {len(hct_sec_map)} HCT116 secondary contrasts, got {len(hs_keys)}"
        hs_adjs = holm_bonferroni([contrasts_unt[k]["per_dataset"]["orion_hct116"]["p_raw"] for k in hs_keys])
        for k, ap in zip(hs_keys, hs_adjs):
            cid = hct_sec_map[k]
            hct_sec_holm[k] = ap
            for cdict in (contrasts_unt, contrasts_all):
                cdict[k]["per_dataset"]["orion_hct116"]["p_holm"] = ap
                cdict[k]["per_dataset"]["orion_hct116"]["p_holm_hct_secondary"] = ap
                cdict[k]["per_dataset"]["orion_hct116"]["hct_contract_id"] = cid
            hct_by_id[cid] = dict(contrasts_unt[k]["per_dataset"]["orion_hct116"], contrast_key=k, family="secondary")

        # Cross-verify exact point-estimate identity & Monte Carlo decision agreement against orion_prospective_hct116.json
        hct_meta = all_loaded["orion_hct116"]["meta"].get("orion", {})
        for fam_key in ("primary_contrasts", "secondary_contrasts"):
            for cid, ref in hct_meta.get(fam_key, {}).items():
                got = hct_by_id[cid]
                assert abs(got["delta"] - ref["delta"]) < 1e-12, f"HCT116 {cid} delta mismatch: {got['delta']} vs {ref['delta']}"
                assert abs(got["p_holm"] - ref["p_holm"]) < 0.025, f"HCT116 {cid} p_holm drift: {got['p_holm']} vs {ref['p_holm']}"
                assert (got["p_holm"] < 0.05) == (ref["p_holm"] < 0.05), f"HCT116 {cid} Holm decision mismatch"

    # External validation artifacts
    pie_p = CONF_DIR / "pie_matched_comparison.json"
    pie_data = json.loads(pie_p.read_text()) if pie_p.exists() else {}
    gears_p = CONF_DIR / "gears_rpe1_diagnosis.json"
    gears_data = json.loads(gears_p.read_text()) if gears_p.exists() else {}
    presage_off_data = load_official_presage_parity(all_loaded)

    master = {
        "protocol_version": "1.3.0",
        "clustering": "full_graph_complex_portal_connected_components_all_screens",
        "orion_registered_p1_p8_map": orion_p1_p8_map,
        "orion_registered_p1_p8_holm": orion_p1_p8_holm,
        "orion_registered_secondary_map": orion_sec_map,
        "orion_registered_secondary_holm": orion_sec_holm,
        "hct116_registered_h1_h8_map": hct_h1_h8_map,
        "hct116_registered_h1_h8_holm": hct_h1_h8_holm,
        "hct116_registered_secondary_map": hct_sec_map,
        "hct116_registered_secondary_holm": hct_sec_holm,
        "hct116_by_id": hct_by_id,
        "summary": summary_by_ds,
        "contrasts": contrasts_all,
        "contrasts_untouched": contrasts_unt,
        "pie_matched": pie_data,
        "gears_diagnosis": gears_data,
        "presage_official": presage_off_data,
    }
    (CONF_DIR / "master_confirmatory_stats.json").write_text(json.dumps(master, indent=2))

    # 3. Build human-readable Markdown report
    present_all = [d for d in ALL_DATASETS if d in summary_by_ds]
    lines = ["# Master Benchmark Report (v1.3.0)\n"]
    lines.append("All paired confidence intervals and sign-flip p-values use full-graph Complex Portal connected-component clustering across every screen.\n")
    for sl_lbl, sl_key in [
        ("Primary Slice: Non-Development-Overlapping Splits (fold 0 / seed 1, second scoring) + Prospective HEK293T & HCT116", "untouched"),
        ("Full Cross-Validation / All Splits (exploratory) + Prospective HEK293T & HCT116", "all"),
    ]:
        lines.append(f"## {sl_lbl}\n")
        key_models = [
            "train_mean", "shuffled_ckg", "scgpt", "gears",
            "lpm_selftrained_exact", "lpm_selftrained_exact_selfDO",
            "svd_cos_krr", "go_lsa_svd_krr", "go_lsa_svd_krr_selfDO",
            "genepert_ridge", "genepert_ridge_selfDO",
            "untyped_go_krr", "untyped_go_krr_selfDO",
            "complex_only_vi", "complex_only_vi_selfDO",
            "flat_concat_idf", "flat_concat_idf_selfDO",
            "flat_concat_vi", "flat_concat_vi_selfDO",
            "random_7group_mkl_vi", "random_7group_mkl_vi_selfDO",
            "cpx_vs_rest_2block_idf", "cpx_vs_rest_2block_idf_selfDO",
            "cpx_vs_rest_2block_vi", "cpx_vs_rest_2block_vi_selfDO",
            "cpx_plus_direct_go_vi", "cpx_plus_direct_go_vi_selfDO",
            "mkl_go_obo_true_vi", "mkl_go_obo_true_vi_selfDO",
            "mkl_goplus_no_vi", "mkl_goplus_no_vi_selfDO",
            "ckg_pert_no_selfdo", "ckg_pert",
            "ckg_pert_widegrid", "ckg_pert_top1000", "ckg_pert_pre2022_gaf",
            "TxPert_GO_untyped_selfDO", "TxPert_CKG_only_selfDO",
            "TxPert_MG_STRING_untypedGO_selfDO", "TxPert_MG_STRING_CKG_selfDO",
            "PertAdapt_GO_untyped_selfDO", "PertAdapt_CKG_selfDO",
            "NN_PRESAGE_MSigDB_GO_selfDO", "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO",
            "NN_PRESAGE_Knowledge_35_selfDO", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO",
            "NN_PRESAGE_Full_40_selfDO", "NN_PRESAGE_Full_40_plus_CKG_selfDO",
            "KRR_PRESAGE_Knowledge_35_selfDO", "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO",
            "KRR_PRESAGE_Full_40_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO",
            "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
            "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO",
            "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
            "string_plus_untyped_go_selfDO", "string_plus_ckg_pert",
            "track_b_other_only_selfDO", "track_b_other_plus_ckg_pert",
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
        ("Paired Contrasts (Primary Slice: fold 0 / seed 1 + Prospective HEK293T & HCT116)", contrasts_unt),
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

    if pie_data:
        lines.append("## Matched Single-Screen Retrained Official ArcInstitute/PIE\n")
        lines.append("| Model | K562 | RPE1 | HepG2 | Jurkat |")
        lines.append("|---|---:|---:|---:|---:|")
        for mk in (
            "PIE_official_retrained", "PIE_official_retrained_selfDO", "untyped_go_krr_selfDO",
            "cpx_vs_rest_2block_vi_selfDO", "ckg_pert", "KRR_PRESAGE_Full_40_selfDO",
            "KRR_PRESAGE_F40_TierMKL_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO",
        ):
            row = [f"{pie_data['contexts'][c]['summary'][mk]['all']['r_sys']:.4f}" for c in ("k562", "rpe1", "hepg2", "jurkat")]
            lines.append(f"| `{mk}` | " + " | ".join(row) + " |")
        lines.append("")

    if presage_off_data:
        lines.append("## Official Unmodified Genentech/PRESAGE Parity (3-Seed Mean)\n")
        for ds, pe in presage_off_data.items():
            lines.append(f"### {ds}\n")
            lines.append("| Variant | Raw r_sys | +shift r_sys | +shift top20_mse |")
            lines.append("|---|---:|---:|---:|")
            for vtag, vd in pe["variants"].items():
                lines.append(
                    f"| `{vtag}` | {vd['mean_no_shift']['r_sys']:.4f} | {vd['mean_selfDO']['r_sys']:.4f} | {vd['mean_selfDO']['top20_mse']:.4f} |"
                )
            lines.append("")

    (CONF_DIR / "MASTER_CONFIRMATORY_REPORT.md").write_text("\n".join(lines) + "\n")

    # 4. Generate strictly checked LaTeX macros (ZERO hand-typed numbers in results.tex!)
    mlines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.3.0) — DO NOT EDIT BY HAND",
        "\\makeatletter",
        "\\newcommand{\\ckg@lookup}[2]{%",
        "  \\@ifundefined{#1@#2}{\\PackageError{ckg}{Undefined macro #1@#2}{Check gen_confirmatory_macros.tex}}{\\csname #1@#2\\endcsname}%",
        "}",
        "\\newcommand{\\ckgval}[1]{\\ckg@lookup{ckgval}{#1}}",
        "\\newcommand{\\ckgd}[1]{\\ckg@lookup{ckgd}{#1}}",
        "\\newcommand{\\ckgci}[1]{\\ckg@lookup{ckgci}{#1}}",
        "\\newcommand{\\ckgp}[1]{\\ckg@lookup{ckgp}{#1}}",
        "\\newcommand{\\ckgph}[1]{\\ckg@lookup{ckgph}{#1}}",
        "\\newcommand{\\ckgpg}[1]{\\ckg@lookup{ckgpg}{#1}}",
        "\\newcommand{\\ckghct}[1]{\\ckg@lookup{ckghct}{#1}}",
        "\\newcommand{\\ckgpie}[1]{\\ckg@lookup{ckgpie}{#1}}",
        "\\newcommand{\\ckgprsg}[1]{\\ckg@lookup{ckgprsg}{#1}}",
        "\\newcommand{\\ckggears}[1]{\\ckg@lookup{ckggears}{#1}}",
        "\\newcommand{\\ccell}[2]{\\begin{tabular}{@{}c@{}}#1\\\\[-1.8pt]{\\fontsize{5.1}{5.7}\\selectfont #2}\\end{tabular}}",
        "\\makeatother",
    ]
    emitted: set[Tuple[str, str]] = set()

    def add_macro(ns: str, key: str, val: str):
        if (ns, key) in emitted:
            return
        emitted.add((ns, key))
        mlines.append(f"\\expandafter\\newcommand\\csname {ns}@{key}\\endcsname{{{val}}}")

    # 4a. Dataset counts & model metrics
    for ds, dmap in summary_by_ds.items():
        dtag = DS_SHORT[ds]
        tags = [dtag] + (["Orion"] if ds == "orion_hek293t" else [])
        cnt = dmap["_counts"]
        for t in tags:
            for ck in (
                "n_obs", "n_unique_genes", "n_untouched", "n_clusters",
                "n_has_cpx_clusters", "n_untouched_clusters", "n_untouched_has_cpx_clusters",
                "n_no_cpx", "n_has_cpx", "n_untouched_no_cpx", "n_untouched_has_cpx",
            ):
                add_macro("ckgval", f"{t}.{ck}", f"{cnt[ck]:,}".replace(",", "{,}"))
            if "scgpt_covered_untouched" in cnt:
                add_macro("ckgval", f"{t}.scgpt_covered_untouched", f"{cnt['scgpt_covered_untouched']:,}".replace(",", "{,}"))
                add_macro("ckgval", f"{t}.scgpt_covered_all", f"{cnt['scgpt_covered_all']:,}".replace(",", "{,}"))
            if "vi_pruning_frac" in cnt:
                add_macro("ckgval", f"{t}.vi_pruning_pct", f"{cnt['vi_pruning_frac']*100:.1f}\\%")
            for mk_sh in ("mkl_cpx_share", "mkl_dir_share", "mkl_bridge_share", "mkl_dir_plus_bridge_share"):
                if mk_sh in cnt:
                    add_macro("ckgval", f"{t}.{mk_sh}_pct", f"{cnt[mk_sh]*100:.1f}\\%")
            add_macro("ckgval", f"{t}.has_cpx_pct", f"{100.0 * cnt['n_has_cpx'] / cnt['n_obs']:.1f}\\%")
        for mname, md in dmap.items():
            if mname.startswith("_") or mname.endswith("_ens"):
                continue
            for sl in ("all", "untouched", "no_cpx", "has_cpx", "untouched_no_cpx", "untouched_has_cpx"):
                if not md.get(sl):
                    continue
                for mk in METRIC_KEYS:
                    v = md[sl][mk]
                    suffix = "" if sl == "all" else f".{sl}"
                    for t in tags:
                        add_macro("ckgval", f"{t}.{mname}{suffix}.{mk}", f"{v:.3f}")
        # Untouched minus full-CV difference for key models
        for mname in ("ckg_pert", "cpx_vs_rest_2block_vi_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO"):
            if mname in dmap and dmap[mname].get("untouched") and dmap[mname].get("all"):
                diff = dmap[mname]["untouched"]["r_sys"] - dmap[mname]["all"]["r_sys"]
                add_macro("ckgd", f"unt_minus_all.{dtag}.{mname}", fmt_signed(diff))

    # Active-screen aggregate counts & ranges
    act_n_unt = sum(summary_by_ds[d]["_counts"]["n_untouched"] for d in MAIN_DATASETS)
    act_has_cpx = sum(summary_by_ds[d]["_counts"]["n_untouched_has_cpx"] for d in MAIN_DATASETS)
    act_no_cpx = sum(summary_by_ds[d]["_counts"]["n_untouched_no_cpx"] for d in MAIN_DATASETS)
    add_macro("ckgval", "Active.n_untouched", f"{act_n_unt:,}".replace(",", "{,}"))
    add_macro("ckgval", "Active.n_untouched_has_cpx", f"{act_has_cpx:,}".replace(",", "{,}"))
    add_macro("ckgval", "Active.n_untouched_no_cpx", f"{act_no_cpx:,}".replace(",", "{,}"))

    # Shuffled control & train_mean ranges across all 7 primary screens
    shuf_rs = [summary_by_ds[d]["shuffled_ckg"]["untouched"]["r_sys"] for d in PRIMARY_TABLE_DATASETS]
    shuf_ca = [summary_by_ds[d]["shuffled_ckg"]["untouched"]["centroid_acc"] for d in PRIMARY_TABLE_DATASETS]
    add_macro("ckgval", "All7.shuffled.r_sys.min", f"{min(shuf_rs):.3f}")
    add_macro("ckgval", "All7.shuffled.r_sys.max", f"{max(shuf_rs):.3f}")
    add_macro("ckgval", "All7.shuffled.centroid_acc.min", f"{min(shuf_ca):.3f}")
    add_macro("ckgval", "All7.shuffled.centroid_acc.max", f"{max(shuf_ca):.3f}")
    tm_act = [summary_by_ds[d]["train_mean"]["untouched"]["top20_mse"] for d in MAIN_DATASETS]
    add_macro("ckgval", "Active.train_mean.top20_mse.min", f"{min(tm_act):.3f}")
    add_macro("ckgval", "Active.train_mean.top20_mse.max", f"{max(tm_act):.3f}")
    vi_act = [summary_by_ds[d]["_counts"]["vi_pruning_frac"] for d in MAIN_DATASETS if "vi_pruning_frac" in summary_by_ds[d]["_counts"]]
    if vi_act:
        add_macro("ckgval", "Active.vi_pruning_pct.min", f"{min(vi_act)*100:.1f}\\%")
        add_macro("ckgval", "Active.vi_pruning_pct.max", f"{max(vi_act)*100:.1f}\\%")
    mkl_act = [summary_by_ds[d]["_counts"]["mkl_cpx_share"] for d in MAIN_DATASETS if "mkl_cpx_share" in summary_by_ds[d]["_counts"]]
    if mkl_act:
        add_macro("ckgval", "Active.mkl_cpx_share_pct.min", f"{min(mkl_act)*100:.1f}\\%")
        add_macro("ckgval", "Active.mkl_cpx_share_pct.max", f"{max(mkl_act)*100:.1f}\\%")
    for mkey in (
        "svd_cos_krr", "track_b_other_only_selfDO", "track_b_other_plus_ckg_pert",
    ):
        vals_rs = [summary_by_ds[d][mkey]["untouched"]["r_sys"] for d in MAIN_DATASETS if mkey in summary_by_ds[d]]
        vals_mse = [summary_by_ds[d][mkey]["untouched"]["top20_mse"] for d in MAIN_DATASETS if mkey in summary_by_ds[d]]
        if vals_rs:
            add_macro("ckgval", f"Active.{mkey}.r_sys.min", f"{min(vals_rs):.3f}")
            add_macro("ckgval", f"Active.{mkey}.r_sys.max", f"{max(vals_rs):.3f}")
            add_macro("ckgval", f"Active.{mkey}.top20_mse.min", f"{min(vals_mse):.3f}")
            add_macro("ckgval", f"Active.{mkey}.top20_mse.max", f"{max(vals_mse):.3f}")

    # 4b. Paired contrast macros (unt and all slices + active-screen min/max ranges)
    for sl_tag, cdict in (("unt", contrasts_unt), ("all", contrasts_all)):
        for cname, info in cdict.items():
            per_ds = info["per_dataset"]
            act_deltas = []
            for ds, r in per_ds.items():
                dtag = DS_SHORT[ds]
                tags = [dtag] + (["Orion"] if ds == "orion_hek293t" else [])
                for t in tags:
                    key = f"{sl_tag}.{cname}.{t}"
                    add_macro("ckgd", key, fmt_signed(r["delta"]))
                    add_macro("ckgci", key, fmt_ci(r["ci_lo"], r["ci_hi"]))
                    add_macro("ckgp", key, fmt_p_exact_tex(r["p_raw"]))
                    add_macro("ckgph", key, fmt_p_exact_tex(r["p_holm"]))
                    if "p_holm_global" in r:
                        add_macro("ckgpg", key, fmt_p_exact_tex(r["p_holm_global"]))
                    if "seed_deltas" in r:
                        for si, sv in enumerate(r["seed_deltas"]):
                            add_macro("ckgd", f"{key}.s{si}", fmt_signed(sv))
                if ds in MAIN_DATASETS:
                    act_deltas.append(r["delta"])
            if act_deltas:
                add_macro("ckgd", f"{sl_tag}.{cname}.act_min", fmt_signed(min(act_deltas)))
                add_macro("ckgd", f"{sl_tag}.{cname}.act_max", fmt_signed(max(act_deltas)))
                add_macro("ckgval", f"{sl_tag}.{cname}.act_abs_min", f"{min(abs(x) for x in act_deltas):.3f}")
                add_macro("ckgval", f"{sl_tag}.{cname}.act_abs_max", f"{max(abs(x) for x in act_deltas):.3f}")

    # 4c. HCT116 registered contrast macros (H1-H8, S1-S5)
    for cid, r in hct_by_id.items():
        add_macro("ckghct", f"{cid}.d", fmt_signed(r["delta"]))
        add_macro("ckghct", f"{cid}.ci", fmt_ci(r["ci_lo"], r["ci_hi"]))
        add_macro("ckghct", f"{cid}.p", fmt_p_exact_tex(r["p_raw"]))
        add_macro("ckghct", f"{cid}.ph", fmt_p_exact_tex(r["p_holm"]))
        add_macro("ckghct", f"{cid}.n", f"{r['n_obs']:,}".replace(",", "{,}"))
        add_macro("ckghct", f"{cid}.nc", f"{r['n_clusters']:,}".replace(",", "{,}"))

    # 4d. Matched single-screen official PIE macros
    if pie_data and "contexts" in pie_data:
        ctxs = ("k562", "rpe1", "hepg2", "jurkat")
        for ck_name in ("2blk_vs_PIE", "TierMKLCpx_vs_PIE", "TierMKLCpx_vs_PIE_raw", "TierMKLCpx_vs_TierMKL"):
            ds_vals = [pie_data["contexts"][c]["contrasts"][ck_name]["delta"] for c in ctxs]
            ph_vals = [pie_data["contexts"][c]["contrasts"][ck_name]["p_holm"] for c in ctxs]
            add_macro("ckgpie", f"{ck_name}.min", fmt_signed(min(ds_vals)))
            add_macro("ckgpie", f"{ck_name}.max", fmt_signed(max(ds_vals)))
            add_macro("ckgpie", f"{ck_name}.max_ph", fmt_p_exact_tex(max(ph_vals)))
        for c in ctxs:
            cd = pie_data["contexts"][c]
            add_macro("ckgpie", f"{c}.n_tr", f"{cd['n_train_val']:,}".replace(",", "{,}"))
            add_macro("ckgpie", f"{c}.n_te", f"{cd['n_test']:,}".replace(",", "{,}"))
            add_macro("ckgpie", f"{c}.n_cpx", f"{cd['n_has_cpx']:,}".replace(",", "{,}"))
            add_macro("ckgpie", f"{c}.n_cl", f"{cd['n_clusters']:,}".replace(",", "{,}"))
            for mname, md in cd["summary"].items():
                for st in ("all", "has_cpx", "no_cpx"):
                    for mk in ("r_sys", "top20_mse", "r_delta"):
                        suf = "" if st == "all" else f".{st}"
                        add_macro("ckgpie", f"{c}.{mname}{suf}.{mk}", f"{md[st][mk]:.3f}")
            for cname, cr in cd["contrasts"].items():
                add_macro("ckgpie", f"{c}.{cname}.d", fmt_signed(cr["delta"]))
                add_macro("ckgpie", f"{c}.{cname}.ci", fmt_ci(cr["ci_lo"], cr["ci_hi"]))
                add_macro("ckgpie", f"{c}.{cname}.p", fmt_p_exact_tex(cr["p_raw"]))
                add_macro("ckgpie", f"{c}.{cname}.ph", fmt_p_exact_tex(cr["p_holm"]))

    # 4e. Archived GEARS & scGPT diagnosis macros
    if gears_data and "datasets" in gears_data:
        for ds, dtag in (("replogle_k562_essential", "K562"), ("replogle_rpe1_essential", "RPE1")):
            for sd in ("seed1", "seed2"):
                for model in ("gears", "scgpt"):
                    g = gears_data["datasets"][ds][sd][model]
                    pfx = f"{dtag}.{sd}.{model}"
                    add_macro("ckggears", f"{pfx}.r_raw", f"{g['r_raw_covered']:.3f}")
                    add_macro("ckggears", f"{pfx}.r_sys", f"{g['r_sys_covered']:.3f}")
                    add_macro("ckggears", f"{pfx}.r_pred_cent", f"{g['r_sys_pred_centered_covered']:.3f}")
                    add_macro("ckggears", f"{pfx}.norm_bias", f"{g['norm_bias_Pmean_minus_mutr']:.2f}")
                    add_macro("ckggears", f"{pfx}.norm_mutr", f"{g['norm_mutr']:.2f}")
                    add_macro("ckggears", f"{pfx}.bias_pct", f"{g['bias_to_mutr_ratio']*100:.1f}\\%")
                    add_macro("ckggears", f"{pfx}.bias_signal", f"{g['bias_to_signal_ratio']:.2f}")
                    add_macro("ckggears", f"{pfx}.n_cov", f"{g['n_covered']}")
                    add_macro("ckggears", f"{pfx}.n_eval", f"{g['n_eval']}")
            if ds in summary_by_ds and "cpx_vs_rest_2block_vi_selfDO" in summary_by_ds[ds]:
                r2 = summary_by_ds[ds]["cpx_vs_rest_2block_vi_selfDO"]["untouched"]["r_sys"]
                gp = gears_data["datasets"][ds]["seed1"]["gears"]["r_sys_pred_centered_covered"]
                add_macro("ckggears", f"{dtag}.2blk_minus_gears_pred_cent", fmt_signed(r2 - gp))

    # 4f. Official unmodified Genentech/PRESAGE parity macros
    for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
        dtag = DS_SHORT[ds]
        pe = presage_off_data.get(ds)
        if not pe:
            raise FileNotFoundError(
                f"Missing official Genentech/PRESAGE parity outputs for {ds} in {CONF_DIR}. "
                "Download per_pert_metrics_v1.3.0.tar.gz or run scripts/run_official_presage_parity.py."
            )
        for vtag, vd in pe["variants"].items():
            short_v = vtag.replace("Official_PRESAGE_", "")
            for sl_k, sl_t in (("mean_no_shift", "raw"), ("mean_selfDO", "selfDO")):
                for mk in ("r_sys", "top20_mse", "r_delta"):
                    add_macro("ckgprsg", f"{dtag}.{short_v}.{sl_t}.{mk}", f"{vd[sl_k][mk]:.3f}")
        for pname, pr in pe.get("paired_contrasts", {}).items():
            add_macro("ckgprsg", f"{dtag}.{pname}.d", fmt_signed(pr["delta"]))
            add_macro("ckgprsg", f"{dtag}.{pname}.ci", fmt_ci(pr["ci_lo"], pr["ci_hi"]))
            add_macro("ckgprsg", f"{dtag}.{pname}.p", fmt_p_exact_tex(pr["p_raw"]))

    MACRO_OUT.parent.mkdir(parents=True, exist_ok=True)
    MACRO_OUT.write_text("\n".join(mlines) + "\n")

    # 5. Auto-generate Table 1 (7 columns: K562 | RPE1 | HepG2 | Jurkat | GWPS | HEK* | HCT*)
    t1_datasets = [d for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds]
    t1_rows = [
        ("Constant train mean", "train_mean", "null"),
        ("Shuffled CKG (no shift)", "shuffled_ckg", "null"),
        ("scGPT (cov.) / GEARS", "__scgpt_gears__", "null"),
        ("LPM two-sided (+shift)", "lpm_selftrained_exact_selfDO", "single"),
        ("GO-Plus SVD-128 (+shift)", "go_lsa_svd_krr_selfDO", "single"),
        ("GenePert ridge (+shift)", "genepert_ridge_selfDO", "single"),
        ("Untyped GO KRR (+shift)", "untyped_go_krr_selfDO", "single"),
        ("Flat concat GO-Plus (+shift)", "flat_concat_vi_selfDO", "single"),
        ("Random 7-group MKL (+shift)", "random_7group_mkl_vi_selfDO", "single"),
        ("Complex Portal only (+shift)", "complex_only_vi_selfDO", "single"),
        ("Complex $|$ flat GO 2-blk", "cpx_vs_rest_2block_vi_selfDO", "single"),
        ("GO-Plus edge-only MKL", "mkl_go_obo_true_vi_selfDO", "single"),
        ("CKG-Pert 7-block (+shift)", "ckg_pert", "single"),
        ("TxPert$^{\\ddagger}$ GO / CKG (+shift)", "__txpert__", "single"),
        ("PertAdapt$^{\\ddagger}$ GO / CKG", "__pertadapt__", "single"),
        ("PRESAGE KRR K35 (+shift)", "KRR_PRESAGE_Knowledge_35_selfDO", "single"),
        ("PRESAGE KRR K35+CKG", "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO", "single"),
        ("PRESAGE GAT$^{\\ddagger}$ F40", "NN_PRESAGE_Full_40_selfDO", "multi"),
        ("PRESAGE GAT$^{\\ddagger}$ F40+CKG", "NN_PRESAGE_Full_40_plus_CKG_selfDO", "multi"),
        ("PRESAGE KRR F40 (+shift)", "KRR_PRESAGE_Full_40_selfDO", "multi"),
        ("PRESAGE F40 Tier-MKL", "KRR_PRESAGE_F40_TierMKL_selfDO", "multi"),
        ("PRESAGE KRR F40+2-blk", "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "multi"),
        ("PRESAGE KRR F40+CKG", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "multi"),
        ("F40 Tier-MKL+Cpx (+shift)", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "multi"),
        ("STRING + CKG-Pert (+shift)", "string_plus_ckg_pert", "multi"),
        ("Cross-screen / +CKG", "__cross__", "multi"),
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
                col_hdrs.append(f"HEK* ({cnt['n_obs']:,})".replace(",", "{,}"))
            elif ds == "orion_hct116":
                col_hdrs.append(f"HCT* ({cnt['n_obs']:,})".replace(",", "{,}"))
            elif sl_key == "untouched":
                col_hdrs.append(f"{DS_SHORT[ds]} ({cnt['n_untouched']:,})".replace(",", "{,}"))
            else:
                col_hdrs.append(f"{DS_SHORT[ds]} ({cnt['n_obs']:,})".replace(",", "{,}"))

        t1_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.3.0) — DO NOT EDIT BY HAND",
            "\\begin{table*}[t]",
            f"\\caption{{{caption}\\label{{{label}}}}}",
            "\\centering",
            "\\scriptsize",
            "\\renewcommand{\\arraystretch}{0.86}",
            "\\setlength{\\tabcolsep}{1.1pt}",
            "\\begin{tabular}{@{}l" + "c" * len(t1_datasets) + "@{}}",
            "\\toprule",
            "Model & " + " & ".join(col_hdrs) + " \\\\",
            "\\midrule",
        ]
        mid_breaks = {"__scgpt_gears__", "genepert_ridge_selfDO", "ckg_pert", "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO"}
        pair_rows = {
            "__scgpt_gears__": ("scgpt_covered", "gears"),
            "__txpert__": ("TxPert_GO_untyped_selfDO", "TxPert_CKG_only_selfDO"),
            "__pertadapt__": ("PertAdapt_GO_untyped_selfDO", "PertAdapt_CKG_selfDO"),
            "__cross__": ("track_b_other_only_selfDO", "track_b_other_plus_ckg_pert"),
        }
        for lbl, mkey, grp in t1_rows:
            if mkey in pair_rows:
                ka, kb = pair_rows[mkey]
                cells = []
                for ds in t1_datasets:
                    ma_d = summary_by_ds[ds].get(ka, {}).get(sl_key)
                    mb_d = summary_by_ds[ds].get(kb, {}).get(sl_key)
                    if ma_d and mb_d:
                        cells.append(f"{ma_d['r_sys']:.3f} / {mb_d['r_sys']:.3f}")
                    else:
                        cells.append("--")
                t1_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
            else:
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
                        if grp in ("single", "multi"):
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
        "Benchmark across exploratory non-development-overlapping splits (fold~0 Nadig/GWPS, seed~1 K562/RPE1; $n{=}2{,}272$, second scoring) and two prospective X-Atlas/Orion holdouts (HEK* $n{=}4{,}297$, HCT* $n{=}8{,}987$, 5-fold CV, pre-2024 GO-Plus/GAF). Entries show $r_{\\mathrm{sys}}$ ($\\uparrow$) and top-20 MSE ($\\downarrow$, parentheses); paired slash rows show $r_{\\mathrm{sys}}$ only (scGPT covered 107/272 K562, 171/384 RPE1 vs archived GEARS; local adaptations $^{\\ddagger}$TxPert, $^{\\ddagger}$PertAdapt; cross-screen transfer). On HCT*, IDF-only 2-block Complex $|$ flat GO reached 0.068 (0.023). Bold marks column best within single-screen non-wet-lab vs single-screen multi-source PRESAGE tiers (excluding cross-screen transfer).",
        "tab:master",
    )
    write_master_table(
        "all",
        "gen_table1_master.tex",
        "Full cross-validation Perturb-seq benchmark across all folds/seeds plus prospective X-Atlas/Orion HEK293T and HCT116. Format as in Table~\\ref{tab:master}.",
        "tab:master_full",
    )

    # 6. Auto-generate Table 2 (7 columns, EXPLICIT ASYMMETRIC [lo, hi] bounds — ZERO symmetric +/-!)
    def sig_stars(p: float) -> str:
        if p < 0.001:
            return "$^{***}$"
        if p < 0.01:
            return "$^{**}$"
        if p < 0.05:
            return "$^{*}$"
        return ""

    def short_num(x: float) -> str:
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
        ("2-blk Cpx$|$GO vs Untyped GO", "C2blk_vs_UntypedGODO_rsys"),
        ("2-blk Cpx$|$GO vs Flat concat", "C2blk_vs_FlatConcatDO_rsys"),
        ("7-blk CKG vs 2-blk Cpx$|$GO", "CKG_vs_2blkDO_rsys"),
        ("7-blk vs Rand 7-grp (no shift)", "S1a_CKGnoDO_vs_Rand7MKL_rsys"),
        ("GO-Plus vs no-ldef (no shift)", "H2a_GOPlus_vs_NoLdef_rsys"),
        ("Residual-wt vs IDF (no shift)", "H2b_VI_vs_noVI_rsys"),
        ("2-blk Cpx$|$GO vs F40 (all)", "C2blk_vs_F40DO_rsys"),
        ("\\quad $\\ge$2 complex mates", "C2blk_vs_F40DO_hasCPX"),
        ("\\quad $<$2 complex mates", "C2blk_vs_F40DO_noCPX"),
        ("F40+2-blk vs F40", "F2b_F402Blk_vs_F40_rsys"),
        ("F40+CKG vs F40", "H4k_PRESAGE_KRR_F40CKG_vs_F40_DO_rsys"),
        ("Tier-MKL+Cpx vs Tier-MKL", "F3a_TierMKLCpx_vs_TierMKL_rsys"),
        ("Tier-MKL+Cpx$|$GO vs Tier-MKL", "F3b_TierMKLCpxGO_vs_TierMKL_rsys"),
        ("TxPert$^{\\ddagger}$ CKG vs GO ($s_{0/1/2}$)", "H4a_TxPert_CKGDO_vs_GODO_rsys"),
        ("PRESAGE GAT$^{\\ddagger}$ F40+CKG", "H4f_PRESAGE_F40_CKGDO_vs_DO_rsys"),
        ("PertAdapt$^{\\ddagger}$ CKG vs GO", "H4i_PertAdapt_CKGDO_vs_GODO_rsys"),
    ]
    t2_breaks = {"H2b_VI_vs_noVI_rsys", "F3b_TierMKLCpxGO_vs_TierMKL_rsys"}
    t2_datasets = [d for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds]

    for sl_name, csrc, out_tex, cap, lbl in [
        (
            "untouched",
            contrasts_unt,
            "gen_table2_ablations.tex",
            "Paired $\\Delta r_{\\mathrm{sys}}$ with explicit asymmetric 95\\% full-graph Complex Portal component-cluster bootstrap bounds $[\\mathrm{lo},\\mathrm{hi}]$ (5{,}000 draws; leading zeros omitted) across exploratory splits (fold~0 / seed~1) and prospective HEK* and HCT* holdouts. Matched +shift applies unless labeled (no shift). Sign-flip stars ($^{*}p{<}0.05$, $^{**}p{<}0.01$, $^{***}p{<}0.001$; 10{,}000 perms): active screens use 5-screen row Holm; HEK* uses registered 8-test primary Holm (all $p_{\\mathrm{Holm}}{\\ge}0.16$) with $^{\\dagger}$for registered secondary fusion ($p_{\\mathrm{Holm}}{=}0.004$); HCT* uses registered 8-test primary Holm (H4--H8) and 5-test secondary Holm (S3, S4, marked $^{\\dagger}$); unregistered post-hoc prospective cells carry no stars. HCT* registered IDF 2-block primary contrasts H1--H3 appear in Section~\\ref{sec:res-orion}. Neural plug-ins ($^{\\ddagger}$) list individual seeds $s_0/s_1/s_2$.",
            "tab:contrasts",
        ),
        (
            "all",
            contrasts_all,
            "gen_table2_fullcv.tex",
            "Paired contrasts with explicit asymmetric 95\\% cluster-bootstrap intervals on full cross-validation plus prospective HEK293T and HCT116. Format as in Table~\\ref{tab:contrasts}.",
            "tab:contrasts_fullcv",
        ),
    ]:
        hdr_cols = [
            ("HEK*" if d == "orion_hek293t" else ("HCT*" if d == "orion_hct116" else DS_SHORT[d]))
            for d in t2_datasets
        ]
        t2_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.3.0) — DO NOT EDIT BY HAND",
            "\\begin{table*}[t]",
            f"\\caption{{{cap}\\label{{{lbl}}}}}",
            "\\centering",
            "\\scriptsize",
            "\\renewcommand{\\arraystretch}{0.91}",
            "\\setlength{\\tabcolsep}{0.6pt}",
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
                    cells.append("/".join(short_seed(x) for x in r["seed_deltas"]))
                else:
                    if ds == "orion_hek293t":
                        if "p_holm_orion_registered" in r:
                            st = sig_stars(r["p_holm_orion_registered"])
                        elif "p_holm_orion_secondary" in r:
                            st = "$^{\\dagger}$" if r["p_holm_orion_secondary"] < 0.05 else ""
                        else:
                            st = ""
                    elif ds == "orion_hct116":
                        if "p_holm_hct_registered" in r:
                            st = sig_stars(r["p_holm_hct_registered"])
                        elif "p_holm_hct_secondary" in r:
                            st = "$^{\\dagger}$" if r["p_holm_hct_secondary"] < 0.05 else ""
                        else:
                            st = ""
                    else:
                        st = sig_stars(r["p_holm"])
                    ci_txt = f"[{short_num(r['ci_lo'])},{short_num(r['ci_hi'])}]"
                    cells.append(f"\\ccell{{{short_num(r['delta'])}{st}}}{{{ci_txt}}}")
            t2_lines.append(f"{rlbl} & " + " & ".join(cells) + " \\\\")
            if ckey in t2_breaks:
                t2_lines.append("\\midrule")
        t2_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        (MACRO_OUT.parent / out_tex).write_text("\n".join(t2_lines) + "\n")

    # 7. Auto-generate Table 3: Matched Official Upstream Neural Validations (PIE + Genentech/PRESAGE)
    t3_lines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.3.0) — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        "\\caption{Official upstream baseline validations. (a)~Official \\texttt{ArcInstitute/PIE} (79.1M parameters, pinned \\texttt{PIE\\_sources}) retrained from scratch exclusively on single-screen splits of \\texttt{PIE\\_replogle\\_nadig\\_essential} (zero cross-cell-line or Orion exposure) compared against kernels trained on identical PIE rows; entries show $r_{\\mathrm{sys}}$ (top-20 MSE), and bottom rows show paired $\\Delta r_{\\mathrm{sys}}$ with asymmetric 95\\% component-cluster CIs vs PIE (+shift; 4-screen Holm $^{***}p_{\\mathrm{Holm}}{<}0.001$). (b)~Unmodified upstream \\texttt{Genentech/PRESAGE} (\\texttt{train\\_presage.py}, 3-seed mean on our seed-1 splits) vs our local MSE GATPool adaptation and kernel predictors.\\label{tab:upstream}}",
        "\\centering",
        "\\scriptsize",
        "\\renewcommand{\\arraystretch}{0.88}",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "\\multicolumn{5}{@{}l}{\\textbf{(a) Matched single-screen official \\texttt{ArcInstitute/PIE} on PIE arrays ($r_{\\mathrm{sys}}$ and top-20 MSE)}} \\\\",
        "\\midrule",
    ]
    if pie_data and "contexts" in pie_data:
        ctxs = ("k562", "rpe1", "hepg2", "jurkat")
        hdr_pie = [
            f"{lbl} ({pie_data['contexts'][c]['n_train_val']}/{pie_data['contexts'][c]['n_test']})"
            for c, lbl in (("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat"))
        ]
        t3_lines.append("Model (train+val / test) & " + " & ".join(hdr_pie) + " \\\\")
        t3_lines.append("\\midrule")
        pie_rows = [
            ("Official PIE (raw, no shift)", "PIE_official_retrained"),
            ("Official PIE (+shift)", "PIE_official_retrained_selfDO"),
            ("Untyped GO KRR (+shift)", "untyped_go_krr_selfDO"),
            ("Complex $|$ flat GO 2-blk (+shift)", "cpx_vs_rest_2block_vi_selfDO"),
            ("CKG-Pert 7-block (+shift)", "ckg_pert"),
            ("PRESAGE F40 Tier-MKL (+shift)", "KRR_PRESAGE_F40_TierMKL_selfDO"),
            ("PRESAGE F40 Tier-MKL+Cpx (+shift)", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO"),
        ]
        best_pie_r = {c: max(round(pie_data["contexts"][c]["summary"][mk]["all"]["r_sys"], 3) for _, mk in pie_rows) for c in ctxs}
        best_pie_m = {c: min(round(pie_data["contexts"][c]["summary"][mk]["all"]["top20_mse"], 3) for _, mk in pie_rows) for c in ctxs}
        for lbl, mk in pie_rows:
            cells = []
            for c in ctxs:
                m = pie_data["contexts"][c]["summary"][mk]["all"]
                rs = f"{m['r_sys']:.3f}"
                tm = f"({m['top20_mse']:.3f})"
                if round(m["r_sys"], 3) >= best_pie_r[c] - 1e-9:
                    rs = f"\\textbf{{{rs}}}"
                if round(m["top20_mse"], 3) <= best_pie_m[c] + 1e-9:
                    tm = f"\\textbf{{{tm}}}"
                cells.append(f"{rs} {tm}")
            t3_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        t3_lines.append("\\midrule")
        for clbl, ck in (
            ("$\\Delta$ 2-blk Cpx$|$GO vs PIE (+shift)", "2blk_vs_PIE"),
            ("$\\Delta$ Tier-MKL+Cpx vs PIE (+shift)", "TierMKLCpx_vs_PIE"),
            ("$\\Delta$ Tier-MKL+Cpx vs Tier-MKL", "TierMKLCpx_vs_TierMKL"),
        ):
            cells = []
            for c in ctxs:
                cr = pie_data["contexts"][c]["contrasts"][ck]
                st = sig_stars(cr["p_holm"])
                cells.append(f"{short_num(cr['delta'])}{st}\\,[{short_num(cr['ci_lo'])},{short_num(cr['ci_hi'])}]")
            t3_lines.append(f"{clbl} & " + " & ".join(cells) + " \\\\")
    t3_lines += [
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textbf{(b) Official unmodified \\texttt{Genentech/PRESAGE} parity (3-seed mean on seed-1 splits; $r_{\\mathrm{sys}}$ and top-20 MSE)}} \\\\",
        "\\midrule",
        "Predictor (seed-1 split) & K562 raw & K562 (+shift) & RPE1 raw & RPE1 (+shift) \\\\",
        "\\midrule",
    ]
    t3b_specs = [
        ("Official \\texttt{Genentech/PRESAGE} K35", "off", "Official_PRESAGE_K35", None),
        ("Official \\texttt{Genentech/PRESAGE} F40", "off", "Official_PRESAGE_F40", None),
        ("Official \\texttt{Genentech/PRESAGE} F40+Cpx", "off", "Official_PRESAGE_F40_plus_Cpx", None),
        ("Local MSE GATPool$^{\\ddagger}$ K35", "loc", "NN_PRESAGE_Knowledge_35", "NN_PRESAGE_Knowledge_35_selfDO"),
        ("Local MSE GATPool$^{\\ddagger}$ F40", "loc", "NN_PRESAGE_Full_40", "NN_PRESAGE_Full_40_selfDO"),
        ("Complex $|$ flat GO 2-blk (kernel)", "loc", "cpx_vs_rest_2block_vi", "cpx_vs_rest_2block_vi_selfDO"),
        ("PRESAGE F40 Tier-MKL+Cpx (kernel)", "loc", "KRR_PRESAGE_F40_TierMKL_plus_Cpx", "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO"),
    ]
    t3b_grid: List[Tuple[str, List[Optional[Tuple[float, float]]]]] = []
    for lbl, kind, ka, kb in t3b_specs:
        row_vals: List[Optional[Tuple[float, float]]] = []
        for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
            if kind == "off":
                vd = presage_off_data.get(ds, {}).get("variants", {}).get(ka)
                row_vals.append((vd["mean_no_shift"]["r_sys"], vd["mean_no_shift"]["top20_mse"]) if vd else None)
                row_vals.append((vd["mean_selfDO"]["r_sys"], vd["mean_selfDO"]["top20_mse"]) if vd else None)
            else:
                mr = summary_by_ds.get(ds, {}).get(ka, {}).get("untouched")
                md = summary_by_ds.get(ds, {}).get(kb, {}).get("untouched") if kb else None
                row_vals.append((mr["r_sys"], mr["top20_mse"]) if mr else None)
                row_vals.append((md["r_sys"], md["top20_mse"]) if md else None)
        t3b_grid.append((lbl, row_vals))
    best_3b_r = [
        max((round(r[ci][0], 3) for _, r in t3b_grid if r[ci] is not None), default=999.0)
        for ci in range(4)
    ]
    best_3b_m = [
        min((round(r[ci][1], 3) for _, r in t3b_grid if r[ci] is not None), default=-999.0)
        for ci in range(4)
    ]
    for lbl, row_vals in t3b_grid:
        cells = []
        for ci, val in enumerate(row_vals):
            if val is None:
                cells.append("--")
            else:
                rs_s = f"{val[0]:.3f}"
                tm_s = f"({val[1]:.3f})"
                if round(val[0], 3) >= best_3b_r[ci] - 1e-9:
                    rs_s = f"\\textbf{{{rs_s}}}"
                if round(val[1], 3) <= best_3b_m[ci] + 1e-9:
                    tm_s = f"\\textbf{{{tm_s}}}"
                cells.append(f"{rs_s} {tm_s}")
        t3_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
    t3_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (MACRO_OUT.parent / "gen_table3_upstream.tex").write_text("\n".join(t3_lines) + "\n")

    print(
        f"Wrote {CONF_DIR / 'master_confirmatory_stats.json'}, {CONF_DIR / 'MASTER_CONFIRMATORY_REPORT.md'}, "
        f"{MACRO_OUT}, gen_table1_untouched.tex, gen_table1_master.tex, gen_table2_ablations.tex, "
        f"gen_table2_fullcv.tex, and gen_table3_upstream.tex"
    )


if __name__ == "__main__":
    main()
