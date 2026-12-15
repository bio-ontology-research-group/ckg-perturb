"""Compile all Perturb-seq benchmark results (v1.6.0) across mean-orthogonalized evaluation
(r_sys_orth), off-target-masked evaluation (r_sys_orth_offtarget), strictly pre-publication
date-restricted ontology snapshots (pre-June-2022 GO-Plus/GAF on Replogle, pre-2024 on Nadig
and Orion), unified IDF Complex Portal | flat GO separation, OWL-RO 5-block ontology-axiom
and RO-qualifier kernels, parallel-locked DM-OrthMKL (OWL-Orth and Tier-MKL + OWL-Orth),
asserted-only go-basic vs ELK GO-Plus ablation, 20-seed block-size-matched randomized 5-block
null distributions, GWPS Complex-Portal component-disjoint GO-complex overlap stratification,
plain STRING v12 KRR and reimplemented Zo-1 single-screen arm, GEARS/scGPT diagnosis, two-sided
LPM, GenePert, GO-Plus SVD, PRESAGE (KRR, Tier-MKL, local GATPool, and 85% train-only official
Genentech/PRESAGE parity), local TxPert and PertAdapt plug-ins, 85% train-only single-screen
retrained ArcInstitute/PIE, per-complex HCT116 biological recovery, and two pre-registered
single-shot prospective X-Atlas/Orion holdouts (HEK293T n=4,297 and HCT116 n=8,987).

Uses full-graph Complex Portal connected-component cluster inference across every screen,
explicit asymmetric percentile 95% cluster bootstrap intervals, per-seed deltas for neural
plug-ins, contract-locked Holm-Bonferroni correction, and zero-drift registered HCT116
statistics read directly from orion_prospective_hct116.json.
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
PROSPECTIVE_DATASETS = ["orion_hek293t", "orion_hct116", "kolf21j_hipsc_strong"]
PRIMARY_TABLE_DATASETS = MAIN_DATASETS + PROSPECTIVE_DATASETS
ALL_DATASETS = MAIN_DATASETS + ["replogle_k562_gwps_cpx_ood"] + PROSPECTIVE_DATASETS
PERTADAPT_DATASETS = [
    "replogle_k562_essential",
    "replogle_rpe1_essential",
    "nadig_hepg2",
    "nadig_jurkat",
]
METRIC_KEYS = ("r_sys", "r_sys20", "r_delta", "centroid_acc", "retrieval", "l2", "top20_mse")
ALL_METRIC_KEYS = ("r_sys_orth", "r_sys_orth_offtarget") + METRIC_KEYS

DS_SHORT = {
    "replogle_k562_essential": "K562",
    "replogle_rpe1_essential": "RPE1",
    "nadig_hepg2": "HepG2",
    "nadig_jurkat": "Jurkat",
    "replogle_k562_gwps": "GWPS",
    "replogle_k562_gwps_cpx_ood": "GWPSOOD",
    "orion_hek293t": "HEK",
    "orion_hct116": "HCT",
    "kolf21j_hipsc_strong": "KOLF",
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


def _merge_v14_aux_archives(
    ds: str,
    genes: List[str],
    fold_ids: np.ndarray,
    models: Dict[str, Dict[str, np.ndarray]],
    meta: Dict[str, dict],
) -> Optional[np.ndarray]:
    """Attach unified IDF core, OWL-RO / DM-OrthMKL, and endpoint-audit r_sys_orth arrays
    without overwriting any pre-existing v1.3 model predictions or mixing misaligned runs."""
    in_owl_cpx: Optional[np.ndarray] = None

    def _safe_merge(
        path: Path,
        meta_key: Optional[str] = None,
        allow_new_models: bool = True,
        max_rsys_tol: float = 1e-3,
        overwrite: bool = False,
        save_prior_suffix: Optional[str] = None,
    ):
        nonlocal in_owl_cpx
        if not path.exists():
            return
        z = np.load(path, allow_pickle=True)
        gkey = "genes" if "genes" in z.files else "eval_genes"
        g2 = [str(g) for g in z[gkey].tolist()]
        assert g2 == genes, f"Gene mismatch in {path.name}: {len(g2)} vs {len(genes)}"
        assert np.array_equal(z["fold_ids"], fold_ids), f"Fold ID mismatch in {path.name}"
        if "in_owl_cpx_mask" in z.files and (in_owl_cpx is None or overwrite):
            in_owl_cpx = z["in_owl_cpx_mask"].astype(bool)

        by_model: Dict[str, Dict[str, np.ndarray]] = {}
        for k in z.files:
            if "__" not in k:
                continue
            vname, mk = k.rsplit("__", 1)
            if mk in ALL_METRIC_KEYS:
                by_model.setdefault(vname, {})[mk] = z[k].astype(np.float64)

        for vname, mdict in by_model.items():
            if vname not in models:
                if allow_new_models or vname == "no_change":
                    models[vname] = dict(mdict)
            elif overwrite:
                if save_prior_suffix:
                    models[f"{vname}{save_prior_suffix}"] = dict(models[vname])
                # Preserve untouched auxiliary metrics (e.g., r_sys_orth_offtarget) unless replaced
                merged = dict(models[vname])
                merged.update(mdict)
                models[vname] = merged
            else:
                # Attach only missing metrics (especially r_sys_orth / r_sys_orth_offtarget) if r_sys matches
                if "r_sys" in mdict and "r_sys" in models[vname]:
                    mean_diff = abs(float(np.mean(mdict["r_sys"]) - np.mean(models[vname]["r_sys"])))
                    if mean_diff > max_rsys_tol:
                        continue
                for mk, arr in mdict.items():
                    if mk not in models[vname]:
                        models[vname][mk] = arr

        if meta_key:
            jp = path.with_name(path.name.replace("_per_pert.npz", ".json"))
            if jp.exists():
                meta[meta_key] = json.loads(jp.read_text())

    # Precedence: ckg_idf_core -> ckg_owl_dmorth (2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF on Replogle; pre-2024 on Nadig/Orion)
    #   -> pre-June-2022 Replogle override (archiving prior 2025/2026 arrays under __go2025) -> zo1 -> r7_ontarget -> endpoint_audit
    _safe_merge(CONF_DIR / f"ckg_idf_core_{ds}_per_pert.npz", meta_key="idf_core", allow_new_models=True)
    _safe_merge(CONF_DIR / f"ckg_owl_dmorth_{ds}_per_pert.npz", meta_key="owl_dmorth", allow_new_models=True)
    if ds.startswith("replogle_"):
        pre22_p = CONF_DIR / f"ckg_owl_dmorth_pre2022_{ds}_per_pert.npz"
        if pre22_p.exists():
            _safe_merge(
                pre22_p,
                meta_key="owl_dmorth_pre2022",
                allow_new_models=True,
                overwrite=True,
                save_prior_suffix="__go2025",
            )
    _safe_merge(CONF_DIR / f"zo1_single_screen_{ds}_per_pert.npz", meta_key="zo1", allow_new_models=True)
    _safe_merge(CONF_DIR / f"r7_ontarget_audit_{ds}_per_pert.npz", meta_key=None, allow_new_models=True, max_rsys_tol=5e-2)
    _safe_merge(CONF_DIR / f"endpoint_audit_{ds}_per_pert.npz", meta_key=None, allow_new_models=False, max_rsys_tol=2e-3)

    # Analytically exact zero for train_mean under r_sys_orth and off-target-masked train_mean_selfDO
    if "train_mean" in models:
        models["train_mean"]["r_sys_orth"] = np.zeros(len(genes), dtype=np.float64)
        models["train_mean"]["r_sys_orth_offtarget"] = np.zeros(len(genes), dtype=np.float64)
    if "train_mean_selfDO" in models:
        models["train_mean_selfDO"]["r_sys_orth_offtarget"] = np.zeros(len(genes), dtype=np.float64)
    return in_owl_cpx


def load_all_models_for_dataset(ds: str, gene_cpx: Dict[str, set], cpx_mem: Dict[str, set]):
    """Load and verify exact 1-to-1 perturbation alignment across all available model files."""
    if ds == "kolf21j_hipsc_strong":
        p = CONF_DIR / "kolf_prospective_hipsc_per_pert.npz"
        jp = CONF_DIR / "kolf_prospective_hipsc.json"
        z = np.load(p, allow_pickle=True)
        genes = [str(g) for g in z["genes"].tolist()]
        fold_ids = z["fold_ids"]
        no_cpx = z["no_cpx_mask"].astype(bool)
        has_cpx = ~no_cpx
        in_cp = np.array([g in gene_cpx for g in genes], dtype=bool)
        untouched = np.ones(len(genes), dtype=bool)
        clusters = compute_complex_component_ids(genes, gene_cpx, cpx_mem)
        models: Dict[str, Dict[str, np.ndarray]] = {}
        for k in z.files:
            if "__" not in k:
                continue
            vname, mk = k.rsplit("__", 1)
            if mk in ALL_METRIC_KEYS:
                models.setdefault(vname, {})[mk] = z[k].astype(np.float64)
        meta_out: Dict[str, dict] = {"kolf": json.loads(jp.read_text())} if jp.exists() else {}
        return {
            "genes": genes,
            "clusters": clusters,
            "fold_ids": fold_ids,
            "no_cpx": no_cpx,
            "has_cpx": has_cpx,
            "in_cp": in_cp,
            "out_cp": ~in_cp,
            "out_cp_owl": np.zeros(len(genes), dtype=bool),
            "untouched": untouched,
            "models": models,
            "seed_models": {},
            "meta": meta_out,
        }
    if ds in ("orion_hek293t", "orion_hct116"):
        ctx = "hek293t" if ds == "orion_hek293t" else "hct116"
        p = CONF_DIR / f"orion_prospective_{ctx}_per_pert.npz"
        jp = CONF_DIR / f"orion_prospective_{ctx}.json"
        z = np.load(p, allow_pickle=True)
        genes = [str(g) for g in z["eval_genes"].tolist()]
        fold_ids = z["fold_ids"]
        no_cpx = z["no_cpx_mask"].astype(bool)
        has_cpx = ~no_cpx
        in_cp = np.array([g in gene_cpx for g in genes], dtype=bool)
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
            if mk in ALL_METRIC_KEYS:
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
                        if mk in ALL_METRIC_KEYS:
                            models.setdefault(vname, {})[mk] = fz[k].astype(np.float64)
                    ejp = CONF_DIR / f"{extra_prefix}.json"
                    if ejp.exists():
                        meta_out[meta_key] = json.loads(ejp.read_text())
        in_owl_cpx = _merge_v14_aux_archives(ds, genes, fold_ids, models, meta_out)
        # Uniform naming aliases across screens
        if "mkl_go_edge_only_vi" in models and "mkl_go_obo_true_vi" not in models:
            models["mkl_go_obo_true_vi"] = models["mkl_go_edge_only_vi"]
        if "mkl_go_edge_only_vi_selfDO" in models and "mkl_go_obo_true_vi_selfDO" not in models:
            models["mkl_go_obo_true_vi_selfDO"] = models["mkl_go_edge_only_vi_selfDO"]
        if "KRR_PRESAGE_Full_40_plus_2blk_selfDO" in models and "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO" not in models:
            models["KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO"] = models["KRR_PRESAGE_Full_40_plus_2blk_selfDO"]
        if "mkl_goplus_no_vi_selfDO" in models and "ckg_pert_idf_selfDO" not in models:
            models["ckg_pert_idf_selfDO"] = models["mkl_goplus_no_vi_selfDO"]
        return {
            "genes": genes,
            "clusters": clusters,
            "fold_ids": fold_ids,
            "no_cpx": no_cpx,
            "has_cpx": has_cpx,
            "in_cp": in_cp,
            "out_cp": ~in_cp,
            "out_cp_owl": ((~in_cp) & in_owl_cpx) if in_owl_cpx is not None else np.zeros(len(genes), dtype=bool),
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
    in_cp = np.array([g in gene_cpx for g in genes], dtype=bool)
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
                if mk not in ALL_METRIC_KEYS:
                    continue
                sd = int(stag.replace("seed", ""))
                seed_models.setdefault(vname, {}).setdefault(sd, {})[mk] = z[k].astype(np.float64)
            else:
                vname, mk = k.rsplit("__", 1)
                if mk not in ALL_METRIC_KEYS:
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

    in_owl_cpx = _merge_v14_aux_archives(ds, genes, fold_ids, models, meta)

    return {
        "genes": genes,
        "clusters": clusters,
        "fold_ids": fold_ids,
        "no_cpx": no_cpx,
        "has_cpx": has_cpx,
        "in_cp": in_cp,
        "out_cp": ~in_cp,
        "out_cp_owl": ((~in_cp) & in_owl_cpx) if in_owl_cpx is not None else np.zeros(len(genes), dtype=bool),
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
    if metric not in models[model_a] or metric not in models[model_b]:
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
    if abs(x) < 0.5 * (10.0 ** (-nd)):
        return f"{0.0:.{nd}f}"
    return f"{x:+.{nd}f}"


def fmt_ci(lo: float, hi: float, nd: int = 3) -> str:
    return f"[{fmt_signed(lo, nd)}, {fmt_signed(hi, nd)}]"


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
        elif ds == "kolf21j_hipsc_strong":
            p = CONF_DIR / "kolf_prospective_hipsc_per_pert.npz"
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
            + ". Download per_pert_metrics_v1.8.0.tar.gz from GitHub Release v1.8.0 into results/confirmatory/ "
            + "(see REPRODUCE.md)."
        )

    # 1. Summary matrix across every dataset, slice, and model
    summary_by_ds: Dict[str, Dict[str, dict]] = {}
    for ds, b in all_loaded.items():
        genes = b["genes"]
        clusters = b["clusters"]
        no_cpx = b["no_cpx"]
        has_cpx = b["has_cpx"]
        in_cp = b["in_cp"]
        out_cp = b["out_cp"]
        out_cp_owl = b["out_cp_owl"]
        unt = b["untouched"]
        unt_genes = [g for g, u in zip(genes, unt) if u]
        unt_no_cpx = unt & no_cpx
        unt_has_cpx = unt & has_cpx
        unt_in_cp = unt & in_cp
        unt_out_cp = unt & out_cp
        unt_out_cp_owl = unt & out_cp_owl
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
                "n_untouched_in_cp": int(unt_in_cp.sum()),
                "n_untouched_out_cp": int(unt_out_cp.sum()),
                "n_untouched_out_cp_owl": int(unt_out_cp_owl.sum()),
                "n_no_cpx": int(no_cpx.sum()),
                "n_has_cpx": int(has_cpx.sum()),
                "n_in_cp": int(in_cp.sum()),
                "n_out_cp": int(out_cp.sum()),
                "n_out_cp_owl": int(out_cp_owl.sum()),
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
            avail_mks = [mk for mk in ALL_METRIC_KEYS if mk in md]
            entry = {
                "all": {mk: float(np.mean(md[mk])) for mk in avail_mks},
                "untouched": {mk: float(np.mean(md[mk][unt])) for mk in avail_mks} if unt.any() else {},
                "no_cpx": {mk: float(np.mean(md[mk][no_cpx])) for mk in avail_mks} if no_cpx.any() else {},
                "has_cpx": {mk: float(np.mean(md[mk][has_cpx])) for mk in avail_mks} if has_cpx.any() else {},
                "in_cp": {mk: float(np.mean(md[mk][in_cp])) for mk in avail_mks} if in_cp.any() else {},
                "out_cp": {mk: float(np.mean(md[mk][out_cp])) for mk in avail_mks} if out_cp.any() else {},
                "out_cp_owl": {mk: float(np.mean(md[mk][out_cp_owl])) for mk in avail_mks} if out_cp_owl.any() else {},
                "untouched_no_cpx": {mk: float(np.mean(md[mk][unt_no_cpx])) for mk in avail_mks} if unt_no_cpx.any() else {},
                "untouched_has_cpx": {mk: float(np.mean(md[mk][unt_has_cpx])) for mk in avail_mks} if unt_has_cpx.any() else {},
                "untouched_in_cp": {mk: float(np.mean(md[mk][unt_in_cp])) for mk in avail_mks} if unt_in_cp.any() else {},
                "untouched_out_cp": {mk: float(np.mean(md[mk][unt_out_cp])) for mk in avail_mks} if unt_out_cp.any() else {},
                "untouched_out_cp_owl": {mk: float(np.mean(md[mk][unt_out_cp_owl])) for mk in avail_mks} if unt_out_cp_owl.any() else {},
            }
            if mname in b["seed_models"]:
                sm = b["seed_models"][mname]
                seeds = sorted(sm.keys())
                sm_mks = [mk for mk in ALL_METRIC_KEYS if all(mk in sm[sd] for sd in seeds)]
                entry["seed_sd_all"] = {
                    mk: float(np.std([np.mean(sm[sd][mk]) for sd in seeds], ddof=1)) if len(seeds) > 1 else 0.0
                    for mk in sm_mks
                }
                entry["seed_sd_untouched"] = {
                    mk: float(np.std([np.mean(sm[sd][mk][unt]) for sd in seeds], ddof=1)) if len(seeds) > 1 else 0.0
                    for mk in sm_mks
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
        # --- v1.4.0 Unified IDF Core & Mean-Orthogonalized (r_sys_orth) Contrasts across all 8 screens ---
        ("O_2blkIDF_vs_UntypedGO", "cpx_vs_rest_2block_idf_selfDO", "untyped_go_krr_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_2blkIDF_vs_FlatIDF", "cpx_vs_rest_2block_idf_selfDO", "flat_concat_idf_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_2blkIDF_vs_K35", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_2blkIDF_vs_F40", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_2blkIDF_vs_F40_hasCPX", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "has_cpx", main_and_prosp, False),
        ("O_2blkIDF_vs_F40_noCPX", "cpx_vs_rest_2block_idf_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "no_cpx", main_and_prosp, False),
        ("O_7blkIDF_vs_2blkIDF", "ckg_pert_idf_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_TierMKLCpxIDF_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKLCpxIDF_vs_TierMKL_inCP", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "in_cp", main_and_prosp, False),
        ("O_TierMKLCpxIDF_vs_TierMKL_outCP", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "out_cp", main_and_prosp, False),
        ("O_TierMKLCpxIDF_vs_K35", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKLCpxIDF_vs_F40", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_F40MSigDBGO_vs_F40", "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        # --- v1.4.0 Axis 1: OWL-RO 5-block Ontology Axiom & RO-Qualifier Contrasts (r_sys_orth) ---
        ("O_OWL5MSE_vs_2blkIDF", "owl_ro_5blk_mse_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWL5MSE_vs_2blkIDF_outCPowl", "owl_ro_5blk_mse_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys_orth", "out_cp_owl", all_8, False),
        ("O_OWL5MSE_vs_FlatOWLMSE", "owl_ro_5blk_mse_selfDO", "flat_owl_ro_concat_mse_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWL5MSE_vs_UntypedGO", "owl_ro_5blk_mse_selfDO", "untyped_go_krr_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWL5MSE_vs_K35", "owl_ro_5blk_mse_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWL5MSE_vs_F40", "owl_ro_5blk_mse_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWL5MSE_vs_TierMKL", "owl_ro_5blk_mse_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_CpxOWLMSE_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_CpxOWLMSE_vs_TierMKLCpxIDF", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        # --- v1.4.0 Axis 2 (DM-OrthMKL) & Combined (OWL-Orth, Tier-MKL + OWL-Orth) 2x2 Factorial Contrasts ---
        ("O_OWLOrth_vs_2blkIDF", "owl_ro_5blk_dmorth_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_2blkIDF_outCPowl", "owl_ro_5blk_dmorth_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys_orth", "out_cp_owl", all_8, False),
        ("O_OWLOrth_vs_OWL5MSE", "owl_ro_5blk_dmorth_selfDO", "owl_ro_5blk_mse_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_2blkDM", "owl_ro_5blk_dmorth_selfDO", "cpx_vs_rest_2block_dmorth_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_2blkDM_outCPowl", "owl_ro_5blk_dmorth_selfDO", "cpx_vs_rest_2block_dmorth_selfDO", "r_sys_orth", "out_cp_owl", all_8, False),
        ("O_OWLOrth_vs_FlatOWLDM", "owl_ro_5blk_dmorth_selfDO", "flat_owl_ro_concat_dmorth_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_NoBridgeDM", "owl_ro_5blk_dmorth_selfDO", "owl_ro_nobridge_dmorth_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_NoBridgeDM_inCP", "owl_ro_5blk_dmorth_selfDO", "owl_ro_nobridge_dmorth_selfDO", "r_sys_orth", "in_cp", all_8, False),
        ("O_OWLOrth_vs_UntypedGO", "owl_ro_5blk_dmorth_selfDO", "untyped_go_krr_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_K35", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWLOrth_vs_F40", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWLOrth_vs_F40_hasCPX", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "has_cpx", main_and_prosp, False),
        ("O_OWLOrth_vs_F40_noCPX", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "no_cpx", main_and_prosp, False),
        ("O_OWLOrth_vs_TierMKL", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierMKL", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierMKLCpxIDF", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierMKLCpxIDF_retr", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "retrieval", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierMKLCpxOWLMSE", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierMKLDM", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_DMOrth_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierMKLCpxIDFDM", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_DMOrth_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_F40", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        # --- v1.5.0 Surgical isolation controls (R6.6: Rand 5-blk, Eq-norm, Untempered p=0; R6.10: Zo-1 STRING v12) ---
        ("O_OWL5MSE_vs_Rand5MSE", "owl_ro_5blk_mse_selfDO", "rand_5blk_owl_mse_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWL5MSE_vs_EqNormMSE", "owl_ro_5blk_mse_selfDO", "owl_ro_5blk_eqnorm_mse_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_Rand5DM", "owl_ro_5blk_dmorth_selfDO", "rand_5blk_owl_dmorth_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrth_vs_OWLOrthP0", "owl_ro_5blk_dmorth_selfDO", "owl_ro_5blk_dmorth_p0_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWLOrthP0_vs_OWL5MSE", "owl_ro_5blk_dmorth_p0_selfDO", "owl_ro_5blk_mse_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_TierMKL_OWLOrth_vs_P0", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_p0_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrthP0_vs_MSE", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_p0_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWLOrth_vs_Zo1", "owl_ro_5blk_dmorth_selfDO", "zo1_string_v12_op_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWL5MSE_vs_Zo1", "owl_ro_5blk_mse_selfDO", "zo1_string_v12_op_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_TierMKL_OWLOrth_vs_Zo1", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "zo1_string_v12_op_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWLOrth_vs_STRv12KRR", "owl_ro_5blk_dmorth_selfDO", "string_v12_expdb_krr_selfDO", "r_sys_orth", "all", all_8, False),
        # --- v1.6.0 Round 7 transparency & diagnostic contrasts (R7.2, R7.3, R7.4, R7.6) ---
        ("O_OWL5MSE_vs_TrainMeanDO", "owl_ro_5blk_mse_selfDO", "train_mean_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_OWL5MSE_vs_STRv12KRR", "owl_ro_5blk_mse_selfDO", "string_v12_expdb_krr_selfDO", "r_sys_orth", "all", all_8, False),
        ("O_TierMKL_OWLOrth_vs_STRv12KRR", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "string_v12_expdb_krr_selfDO", "r_sys_orth", "all", main_and_prosp, False),
        ("O_OWLOrth_vs_OWL5MSE_retr", "owl_ro_5blk_dmorth_selfDO", "owl_ro_5blk_mse_selfDO", "retrieval", "all", all_8, False),
        ("O_OWLOrth_vs_OWL5MSE_mse", "owl_ro_5blk_dmorth_selfDO", "owl_ro_5blk_mse_selfDO", "top20_mse", "all", all_8, False),
        ("O_TierMKL_OWLOrth_vs_TierOWLMSE_retr", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "retrieval", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_TierOWLMSE_mse", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "top20_mse", "all", main_and_prosp, False),
        ("O_OWL5MSE_vs_Rand5MSE_retr", "owl_ro_5blk_mse_selfDO", "rand_5blk_owl_mse_selfDO", "retrieval", "all", all_8, False),
        ("O_OWL5MSE_vs_FlatOWLMSE_retr", "owl_ro_5blk_mse_selfDO", "flat_owl_ro_concat_mse_selfDO", "retrieval", "all", all_8, False),
        ("O_OWL5MSE_vs_2blkIDF_offtarget", "owl_ro_5blk_mse_selfDO", "cpx_vs_rest_2block_idf_selfDO", "r_sys_orth_offtarget", "all", all_8, False),
        ("O_TierMKL_OWLOrth_vs_TierMKL_offtarget", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO", "r_sys_orth_offtarget", "all", main_and_prosp, False),
        ("O_TierMKL_OWLOrth_vs_F40_offtarget", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "KRR_PRESAGE_Full_40_selfDO", "r_sys_orth_offtarget", "all", main_and_prosp, False),
    ]

    prosp_set = set(PROSPECTIVE_DATASETS)
    non_go_models = {
        "train_mean",
        "train_mean_selfDO",
        "no_change",
        "shuffled_ckg",
        "lpm_selftrained_exact",
        "genepert_ridge_selfDO",
        "complex_only_idf_selfDO",
        "string_v12_expdb_krr_selfDO",
        "zo1_string_v12_op_selfDO",
        "KRR_PRESAGE_Knowledge_35_selfDO",
        "KRR_PRESAGE_Full_40_selfDO",
        "KRR_PRESAGE_F40_TierMKL_selfDO",
        "KRR_PRESAGE_F40_TierMKL_DMOrth_selfDO",
    }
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
                # Prevent cross-epoch pairing on Replogle: if a legacy 2025-GO/2026-GAF ontology model is paired
                # with a pre-June-2022 overwritten model, pair both on the identical __go2025 epoch.
                eff_ma, eff_mb = ma, mb
                if ds.startswith("replogle_"):
                    a_has25 = (f"{ma}__go2025" in b["models"]) and (ma not in non_go_models)
                    b_has25 = (f"{mb}__go2025" in b["models"]) and (mb not in non_go_models)
                    a_leg25 = (ma in b["models"]) and (not a_has25) and (ma not in non_go_models)
                    b_leg25 = (mb in b["models"]) and (not b_has25) and (mb not in non_go_models)
                    if a_has25 and b_leg25:
                        eff_ma = f"{ma}__go2025"
                    elif b_has25 and a_leg25:
                        eff_mb = f"{mb}__go2025"
                eff_slice = "all" if ds in prosp_set else slice_name
                ckey_cache = (ds, eff_ma, eff_mb, metric, f"{eff_slice}:{stratum}")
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
                    elif stratum == "in_cp":
                        mask = b["in_cp"].copy() if mask is None else (mask & b["in_cp"])
                    elif stratum == "out_cp":
                        mask = b["out_cp"].copy() if mask is None else (mask & b["out_cp"])
                    elif stratum == "out_cp_owl":
                        mask = b["out_cp_owl"].copy() if mask is None else (mask & b["out_cp_owl"])
                    if mask is not None and int(mask.sum()) < 5:
                        contrast_cache[ckey_cache] = None
                        continue
                    res = paired_contrast(b, eff_ma, eff_mb, metric=metric, mask=mask)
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

        # Cross-verify exact point-estimate identity & Holm decision agreement against orion_prospective_hct116.json,
        # then adopt the runner's exact registered CI and p_raw / p_holm (zero Monte Carlo drift, R5.4).
        hct_meta = all_loaded["orion_hct116"]["meta"].get("orion", {})
        for fam_key, is_prim_fam in (("primary_contrasts", True), ("secondary_contrasts", False)):
            for cid, ref in hct_meta.get(fam_key, {}).items():
                got = hct_by_id[cid]
                assert abs(got["delta"] - ref["delta"]) < 1e-12, f"HCT116 {cid} delta mismatch: {got['delta']} vs {ref['delta']}"
                assert abs(got["p_holm"] - ref["p_holm"]) < 0.025, f"HCT116 {cid} p_holm drift: {got['p_holm']} vs {ref['p_holm']}"
                assert (got["p_holm"] < 0.05) == (ref["p_holm"] < 0.05), f"HCT116 {cid} Holm decision mismatch"
                ckey = got["contrast_key"]
                for field in ("ci_lo", "ci_hi", "p_raw", "p_holm"):
                    got[field] = float(ref[field])
                    for cdict in (contrasts_unt, contrasts_all):
                        cdict[ckey]["per_dataset"]["orion_hct116"][field] = float(ref[field])
                if is_prim_fam:
                    hct_h1_h8_holm[ckey] = float(ref["p_holm"])
                    for cdict in (contrasts_unt, contrasts_all):
                        cdict[ckey]["per_dataset"]["orion_hct116"]["p_holm_hct_registered"] = float(ref["p_holm"])
                else:
                    hct_sec_holm[ckey] = float(ref["p_holm"])
                    for cdict in (contrasts_unt, contrasts_all):
                        cdict[ckey]["per_dataset"]["orion_hct116"]["p_holm_hct_secondary"] = float(ref["p_holm"])

    # Pre-registered KOLF2.1J confirmatory family (v1.7.0-pre-kolf, K1-K5 primary + KS1-KS6 secondary on r_sys_orth)
    kolf_k1_k5_map = {
        "O_OWL5MSE_vs_Rand5MSE": "K1",
        "O_OWL5MSE_vs_EqNormMSE": "K2",
        "O_TierMKL_OWLOrth_vs_TierMKL": "K3",
        "O_TierMKL_OWLOrth_vs_TierMKLCpxOWLMSE": "K4",
        "O_TierMKL_OWLOrth_vs_STRv12KRR": "K5",
    }
    kolf_sec_map = {
        "O_OWL5MSE_vs_UntypedGO": "KS1",
        "O_OWLOrth_vs_OWL5MSE": "KS3",
        "O_OWL5MSE_vs_STRv12KRR": "KS4",
        "O_TierMKL_OWLOrth_vs_F40": "KS5",
        "O_TierMKL_OWLOrth_vs_Zo1": "KS6",
    }
    kolf_data = all_loaded.get("kolf21j_hipsc_strong", {}).get("meta", {}).get("kolf", {})
    kolf_k1_k5_holm: Dict[str, float] = {}
    kolf_by_id: Dict[str, dict] = {}
    if kolf_data and "kolf21j_hipsc_strong" in all_loaded:
        inv_kolf_p = {v: k for k, v in kolf_k1_k5_map.items()}
        inv_kolf_s = {v: k for k, v in kolf_sec_map.items()}
        for fam_key, inv_m, is_prim_k in (
            ("primary_contrasts", inv_kolf_p, True),
            ("secondary_contrasts", inv_kolf_s, False),
        ):
            for rec in kolf_data.get(fam_key, []):
                cid = rec["id"]
                kolf_by_id[cid] = dict(rec)
                ckey = inv_m.get(cid)
                if ckey and ckey in contrasts_unt and "kolf21j_hipsc_strong" in contrasts_unt[ckey]["per_dataset"]:
                    got_k = contrasts_unt[ckey]["per_dataset"]["kolf21j_hipsc_strong"]
                    assert abs(got_k["delta"] - rec["delta"]) < 1e-5, (
                        f"KOLF {cid} delta mismatch: {got_k['delta']} vs {rec['delta']}"
                    )
                    for field in ("ci_lo", "ci_hi", "p_raw", "p_holm"):
                        for cdict in (contrasts_unt, contrasts_all):
                            cdict[ckey]["per_dataset"]["kolf21j_hipsc_strong"][field] = float(rec[field])
                    if is_prim_k:
                        kolf_k1_k5_holm[ckey] = float(rec["p_holm"])
                        for cdict in (contrasts_unt, contrasts_all):
                            cdict[ckey]["per_dataset"]["kolf21j_hipsc_strong"]["p_holm_kolf_registered"] = float(rec["p_holm"])
                            cdict[ckey]["per_dataset"]["kolf21j_hipsc_strong"]["kolf_registered_id"] = cid
                    else:
                        for cdict in (contrasts_unt, contrasts_all):
                            cdict[ckey]["per_dataset"]["kolf21j_hipsc_strong"]["p_holm_kolf_secondary"] = float(rec["p_holm"])

    # External validation & endpoint-audit artifacts
    pie_comp_p = CONF_DIR / "pie_comprehensive_comparison.json"
    pie_comp_data = json.loads(pie_comp_p.read_text()) if pie_comp_p.exists() else {}
    pie_trainonly_p = CONF_DIR / "pie_matched_comparison_trainonly.json"
    pie_p = CONF_DIR / "pie_matched_comparison.json"
    pie_data = json.loads(pie_trainonly_p.read_text()) if pie_trainonly_p.exists() else (
        json.loads(pie_p.read_text()) if pie_p.exists() else {}
    )
    pie_trainval_data = json.loads(pie_p.read_text()) if pie_p.exists() else {}
    gears_p = CONF_DIR / "gears_rpe1_diagnosis.json"
    gears_data = json.loads(gears_p.read_text()) if gears_p.exists() else {}
    ea_p = CONF_DIR / "endpoint_audit_summary.json"
    endpoint_audit = json.loads(ea_p.read_text()) if ea_p.exists() else {}
    presage_off_data = load_official_presage_parity(all_loaded)
    presage_tronly_p = CONF_DIR / "presage_official_parity_trainonly.json"
    presage_tronly_data = json.loads(presage_tronly_p.read_text()) if presage_tronly_p.exists() else {}
    r7_audit_p = CONF_DIR / "r7_ontarget_and_ood_audit.json"
    r7_audit_data = json.loads(r7_audit_p.read_text()) if r7_audit_p.exists() else {}
    r7_rand5_data: Dict[str, dict] = {}
    for ds in ALL_DATASETS:
        cands = [CONF_DIR / f"r7_rand5_and_asserted_{ds}_pre2022.json", CONF_DIR / f"r7_rand5_and_asserted_{ds}.json"] if ds.startswith("replogle_") else [CONF_DIR / f"r7_rand5_and_asserted_{ds}.json"]
        for cp in cands:
            if cp.exists():
                r7_rand5_data[ds] = json.loads(cp.read_text())
                break
    # Synthesize KOLF2.1J entries into on-target audit and 20-seed Rand 5-blk audit directly from kolf_prospective_hipsc.json
    if kolf_data:
        oa_root = r7_audit_data.setdefault("ontarget_audit", {})
        oa_root["kolf21j_hipsc_strong"] = {
            "n_untouched": int(kolf_data["n_obs"]),
            "n_in_readout_untouched": int(kolf_data["n_in_readout"]),
            "models": {
                mk: {
                    "untouched": {
                        "r_sys_orth": float(md["all"]["r_sys_orth"]),
                        "r_sys_orth_offtarget": float(md["all"]["r_sys_orth_offtarget"]),
                        "r_sys": float(md["all"]["r_sys"]),
                    }
                }
                for mk, md in kolf_data.get("summary", {}).items()
                if "all" in md and "r_sys_orth_offtarget" in md["all"]
            },
        }
        if "rand5_20seed_summary" in kolf_data:
            r7_rand5_data["kolf21j_hipsc_strong"] = {
                "summary_all": kolf_data["rand5_20seed_summary"],
                "summary_untouched": kolf_data["rand5_20seed_summary"],
            }

    master = {
        "protocol_version": "1.7.0",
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
        "kolf_registered_k1_k5_map": kolf_k1_k5_map,
        "kolf_registered_k1_k5_holm": kolf_k1_k5_holm,
        "kolf_by_id": kolf_by_id,
        "summary": summary_by_ds,
        "contrasts": contrasts_all,
        "contrasts_untouched": contrasts_unt,
        "pie_matched": pie_data,
        "pie_matched_trainval": pie_trainval_data,
        "pie_comprehensive": pie_comp_data,
        "gears_diagnosis": gears_data,
        "presage_official": presage_off_data,
        "presage_official_trainonly": presage_tronly_data,
        "endpoint_audit": endpoint_audit,
        "r7_ontarget_and_ood_audit": r7_audit_data,
        "r7_rand5_and_asserted": r7_rand5_data,
    }
    (CONF_DIR / "master_confirmatory_stats.json").write_text(json.dumps(master, indent=2))

    # 3. Build human-readable Markdown report
    present_all = [d for d in ALL_DATASETS if d in summary_by_ds]
    lines = ["# Master Benchmark Report (v1.6.0)\n"]
    lines.append("All paired confidence intervals and sign-flip p-values use full-graph Complex Portal connected-component clustering across every screen.\n")
    key_models = [
        "train_mean", "no_change", "train_mean_selfDO", "shuffled_ckg", "scgpt", "gears",
        "lpm_selftrained_exact", "lpm_selftrained_exact_selfDO",
        "svd_cos_krr", "go_lsa_svd_krr", "go_lsa_svd_krr_selfDO",
        "genepert_ridge", "genepert_ridge_selfDO",
        "untyped_go_krr", "untyped_go_krr_selfDO",
        "complex_only_idf", "complex_only_idf_selfDO",
        "complex_only_vi", "complex_only_vi_selfDO",
        "flat_concat_idf", "flat_concat_idf_selfDO",
        "flat_concat_vi", "flat_concat_vi_selfDO",
        "random_7group_mkl_vi", "random_7group_mkl_vi_selfDO",
        "cpx_vs_rest_2block_idf", "cpx_vs_rest_2block_idf_selfDO",
        "cpx_vs_rest_2block_vi", "cpx_vs_rest_2block_vi_selfDO",
        "cpx_vs_rest_2block_dmorth_selfDO",
        "flat_owl_ro_concat_mse_selfDO", "flat_owl_ro_concat_dmorth_selfDO",
        "owl_ro_5blk_eqnorm_mse_selfDO", "rand_5blk_owl_mse_selfDO",
        "owl_ro_5blk_mse", "owl_ro_5blk_mse_selfDO",
        "rand_5blk_owl_dmorth_selfDO", "owl_ro_5blk_dmorth_p0_selfDO",
        "owl_ro_nobridge_dmorth_selfDO",
        "owl_ro_5blk_dmorth", "owl_ro_5blk_dmorth_selfDO",
        "string_v12_expdb_krr_selfDO", "zo1_string_v12_op_selfDO",
        "cpx_plus_direct_go_vi", "cpx_plus_direct_go_vi_selfDO",
        "mkl_go_obo_true_vi", "mkl_go_obo_true_vi_selfDO",
        "mkl_goplus_no_vi", "mkl_goplus_no_vi_selfDO",
        "ckg_pert_idf_selfDO", "ckg_pert_no_selfdo", "ckg_pert",
        "ckg_pert_widegrid", "ckg_pert_top1000", "ckg_pert_pre2022_gaf",
        "TxPert_GO_untyped_selfDO", "TxPert_CKG_only_selfDO",
        "TxPert_MG_STRING_untypedGO_selfDO", "TxPert_MG_STRING_CKG_selfDO",
        "PertAdapt_GO_untyped_selfDO", "PertAdapt_CKG_selfDO",
        "NN_PRESAGE_MSigDB_GO_selfDO", "NN_PRESAGE_MSigDB_GO_plus_CKG_selfDO",
        "NN_PRESAGE_Knowledge_35_selfDO", "NN_PRESAGE_Knowledge_35_plus_CKG_selfDO",
        "NN_PRESAGE_Full_40_selfDO", "NN_PRESAGE_Full_40_plus_CKG_selfDO",
        "KRR_PRESAGE_Knowledge_35_selfDO", "KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO",
        "KRR_PRESAGE_Full_40_selfDO", "KRR_PRESAGE_F40_TierMKL_selfDO",
        "KRR_PRESAGE_F40_TierMKL_DMOrth_selfDO",
        "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO",
        "KRR_PRESAGE_F40_plus_2blkIDF_selfDO",
        "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_DMOrth_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_p0_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO",
        "string_plus_untyped_go_selfDO", "string_plus_ckg_pert",
        "track_b_other_only_selfDO", "track_b_other_plus_ckg_pert",
    ]
    for mk_rep, mk_title in (("r_sys_orth", "Mean-Orthogonalized r_sys_orth"), ("r_sys", "Standard Systema r_sys")):
        for sl_lbl, sl_key in [
            (f"{mk_title} — Primary Slice (fold 0 / seed 1 + Prospective HEK293T & HCT116)", "untouched"),
            (f"{mk_title} — Full CV + Prospective HEK293T & HCT116", "all"),
        ]:
            lines.append(f"## {sl_lbl}\n")
            lines.append("| Model | " + " | ".join(DS_SHORT[d] for d in present_all) + " |")
            lines.append("|---|" + "|".join(["---:" for _ in present_all]) + "|")
            for km in key_models:
                vals = []
                any_p = False
                for d in present_all:
                    md = summary_by_ds[d].get(km, {}).get(sl_key, {})
                    if mk_rep in md:
                        vals.append(f"{md[mk_rep]:.4f}")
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
        lines.append("## Strict Train-Only Matched Single-Screen Official ArcInstitute/PIE (r_sys_orth / r_sys)\n")
        lines.append("| Model | K562 | RPE1 | HepG2 | Jurkat |")
        lines.append("|---|---:|---:|---:|---:|")
        for mk in (
            "no_change", "PIE_official_retrained", "PIE_official_retrained_selfDO", "untyped_go_krr_selfDO",
            "cpx_vs_rest_2block_idf_selfDO", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_Full_40_selfDO",
            "KRR_PRESAGE_F40_TierMKL_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
            "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO",
        ):
            row = []
            for c in ("k562", "rpe1", "hepg2", "jurkat"):
                s = pie_data["contexts"][c]["summary"].get(mk, {}).get("all")
                if s:
                    ro = s.get("r_sys_orth", float("nan"))
                    row.append(f"{ro:.4f} ({s['r_sys']:.4f})")
                else:
                    row.append("--")
            lines.append(f"| `{mk}` | " + " | ".join(row) + " |")
        lines.append("")

    if presage_off_data:
        lines.append("## Official Unmodified Genentech/PRESAGE Parity (3-Seed Mean)\n")
        ea_op = endpoint_audit.get("official_presage_audit", {})
        for ds, pe in presage_off_data.items():
            lines.append(f"### {ds}\n")
            lines.append("| Variant | Raw r_sys_orth (r_sys) | +shift r_sys_orth (r_sys) | +shift top20_mse |")
            lines.append("|---|---:|---:|---:|")
            for vtag, vd in pe["variants"].items():
                op_v = ea_op.get(ds, {}).get(vtag, {})
                ro_raw = op_v.get("no_shift_r_sys_orth", float("nan"))
                ro_do = op_v.get("selfDO_r_sys_orth", float("nan"))
                lines.append(
                    f"| `{vtag}` | {ro_raw:.4f} ({vd['mean_no_shift']['r_sys']:.4f}) | "
                    f"{ro_do:.4f} ({vd['mean_selfDO']['r_sys']:.4f}) | {vd['mean_selfDO']['top20_mse']:.4f} |"
                )
            lines.append("")

    (CONF_DIR / "MASTER_CONFIRMATORY_REPORT.md").write_text("\n".join(lines) + "\n")

    # 4. Generate strictly checked LaTeX macros (ZERO hand-typed numbers; ZERO \fontsize overrides)
    mlines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.8.0) — DO NOT EDIT BY HAND",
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
        "\\newcommand{\\ckgcpx}[1]{\\ckg@lookup{ckgcpx}{#1}}",
        "\\newcommand{\\ckgrs}[1]{\\ckg@lookup{ckgrs}{#1}}",
        "\\newcommand{\\ckgkolf}[1]{\\ckg@lookup{ckgkolf}{#1}}",
        "\\newcommand{\\ckgpiec}[1]{\\ckg@lookup{ckgpiec}{#1}}",
        "\\newcommand{\\ccell}[2]{\\begin{tabular}{@{}c@{}}#1\\\\{#2}\\end{tabular}}",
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
                "n_no_cpx", "n_has_cpx", "n_in_cp", "n_out_cp", "n_out_cp_owl",
                "n_untouched_no_cpx", "n_untouched_has_cpx",
                "n_untouched_in_cp", "n_untouched_out_cp", "n_untouched_out_cp_owl",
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
            for sl in ("all", "untouched", "in_cp"):
                if not md.get(sl):
                    continue
                for mk in ("r_sys_orth", "r_sys_orth_offtarget", "r_sys", "top20_mse", "retrieval"):
                    if mk not in md[sl]:
                        continue
                    v = md[sl][mk]
                    suffix = "" if sl == "all" else f".{sl}"
                    for t in tags:
                        add_macro("ckgval", f"{t}.{mname}{suffix}.{mk}", f"{v:.3f}")
        # Untouched minus full-CV difference for key models
        for mname in (
            "ckg_pert", "cpx_vs_rest_2block_idf_selfDO", "cpx_vs_rest_2block_vi_selfDO",
            "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
            "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO",
        ):
            if mname in dmap and dmap[mname].get("untouched") and dmap[mname].get("all"):
                if "r_sys" in dmap[mname]["untouched"]:
                    diff = dmap[mname]["untouched"]["r_sys"] - dmap[mname]["all"]["r_sys"]
                    add_macro("ckgd", f"unt_minus_all.{dtag}.{mname}", fmt_signed(diff))
                if "r_sys_orth" in dmap[mname]["untouched"]:
                    diff_o = dmap[mname]["untouched"]["r_sys_orth"] - dmap[mname]["all"]["r_sys_orth"]
                    add_macro("ckgd", f"unt_minus_all_orth.{dtag}.{mname}", fmt_signed(diff_o))

    # Active-screen aggregate counts & ranges
    act_n_unt = sum(summary_by_ds[d]["_counts"]["n_untouched"] for d in MAIN_DATASETS)
    act_has_cpx = sum(summary_by_ds[d]["_counts"]["n_untouched_has_cpx"] for d in MAIN_DATASETS)
    act_no_cpx = sum(summary_by_ds[d]["_counts"]["n_untouched_no_cpx"] for d in MAIN_DATASETS)
    add_macro("ckgval", "Active.n_untouched", f"{act_n_unt:,}".replace(",", "{,}"))
    add_macro("ckgval", "Active.n_untouched_has_cpx", f"{act_has_cpx:,}".replace(",", "{,}"))
    add_macro("ckgval", "Active.n_untouched_no_cpx", f"{act_no_cpx:,}".replace(",", "{,}"))

    # No-change, shuffled control & train_mean ranges across primary screens
    nc_act = [summary_by_ds[d]["no_change"]["untouched"]["r_sys"] for d in MAIN_DATASETS if "no_change" in summary_by_ds[d]]
    first7 = MAIN_DATASETS + ["orion_hek293t", "orion_hct116"]
    nc_all7 = [summary_by_ds[d]["no_change"]["untouched"]["r_sys"] for d in first7 if d in summary_by_ds and "no_change" in summary_by_ds[d]]
    nc_all8 = [summary_by_ds[d]["no_change"]["untouched"]["r_sys"] for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds and "no_change" in summary_by_ds[d]]
    if nc_act:
        add_macro("ckgval", "Active.no_change.r_sys.min", f"{min(nc_act):.3f}")
        add_macro("ckgval", "Active.no_change.r_sys.max", f"{max(nc_act):.3f}")
    if nc_all7:
        add_macro("ckgval", "All7.no_change.r_sys.min", f"{min(nc_all7):.3f}")
        add_macro("ckgval", "All7.no_change.r_sys.max", f"{max(nc_all7):.3f}")
    if nc_all8:
        add_macro("ckgval", "All8.no_change.r_sys.min", f"{min(nc_all8):.3f}")
        add_macro("ckgval", "All8.no_change.r_sys.max", f"{max(nc_all8):.3f}")
    shuf_rs = [summary_by_ds[d]["shuffled_ckg"]["untouched"]["r_sys"] for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds and "shuffled_ckg" in summary_by_ds[d]]
    shuf_ca = [summary_by_ds[d]["shuffled_ckg"]["untouched"]["centroid_acc"] for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds and "shuffled_ckg" in summary_by_ds[d]]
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
        "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO",
    ):
        vals_rs = [summary_by_ds[d][mkey]["untouched"]["r_sys"] for d in MAIN_DATASETS if mkey in summary_by_ds[d] and "r_sys" in summary_by_ds[d][mkey].get("untouched", {})]
        vals_ro = [summary_by_ds[d][mkey]["untouched"]["r_sys_orth"] for d in MAIN_DATASETS if mkey in summary_by_ds[d] and "r_sys_orth" in summary_by_ds[d][mkey].get("untouched", {})]
        vals_mse = [summary_by_ds[d][mkey]["untouched"]["top20_mse"] for d in MAIN_DATASETS if mkey in summary_by_ds[d] and "top20_mse" in summary_by_ds[d][mkey].get("untouched", {})]
        if vals_rs:
            add_macro("ckgval", f"Active.{mkey}.r_sys.min", f"{min(vals_rs):.3f}")
            add_macro("ckgval", f"Active.{mkey}.r_sys.max", f"{max(vals_rs):.3f}")
        if vals_ro:
            add_macro("ckgval", f"Active.{mkey}.r_sys_orth.min", f"{min(vals_ro):.3f}")
            add_macro("ckgval", f"Active.{mkey}.r_sys_orth.max", f"{max(vals_ro):.3f}")
        if vals_mse:
            add_macro("ckgval", f"Active.{mkey}.top20_mse.min", f"{min(vals_mse):.3f}")
            add_macro("ckgval", f"Active.{mkey}.top20_mse.max", f"{max(vals_mse):.3f}")

    # 4b. Paired contrast macros (unt and all slices + active-screen min/max ranges + seed ranges R5.8)
    for sl_tag, cdict in (("unt", contrasts_unt), ("all", contrasts_all)):
        for cname, info in cdict.items():
            per_ds = info["per_dataset"]
            act_deltas = []
            act_seeds = []
            act_seeds_no_hepg2 = []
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
                    if "seed_deltas" in r:
                        act_seeds.extend(r["seed_deltas"])
                        if ds != "nadig_hepg2":
                            act_seeds_no_hepg2.extend(r["seed_deltas"])
            if act_deltas:
                add_macro("ckgd", f"{sl_tag}.{cname}.act_min", fmt_signed(min(act_deltas)))
                add_macro("ckgd", f"{sl_tag}.{cname}.act_max", fmt_signed(max(act_deltas)))
                add_macro("ckgval", f"{sl_tag}.{cname}.act_abs_min", f"{min(abs(x) for x in act_deltas):.3f}")
                add_macro("ckgval", f"{sl_tag}.{cname}.act_abs_max", f"{max(abs(x) for x in act_deltas):.3f}")
            if act_seeds:
                add_macro("ckgd", f"{sl_tag}.{cname}.seed_min", fmt_signed(min(act_seeds), nd=2))
                add_macro("ckgd", f"{sl_tag}.{cname}.seed_max", fmt_signed(max(act_seeds), nd=2))
            if act_seeds_no_hepg2:
                add_macro("ckgd", f"{sl_tag}.{cname}.seed_min_nohepg2", fmt_signed(min(act_seeds_no_hepg2), nd=2))
                add_macro("ckgd", f"{sl_tag}.{cname}.seed_max_nohepg2", fmt_signed(max(act_seeds_no_hepg2), nd=2))

    # 4c. HCT116 registered contrast macros (H1-H8, S1-S5: exact zero-drift r_sys + endpoint_audit r_sys_orth & membership splits)
    for cid, r in hct_by_id.items():
        add_macro("ckghct", f"{cid}.d", fmt_signed(r["delta"]))
        add_macro("ckghct", f"{cid}.ci", fmt_ci(r["ci_lo"], r["ci_hi"]))
        add_macro("ckghct", f"{cid}.p", fmt_p_exact_tex(r["p_raw"]))
        add_macro("ckghct", f"{cid}.ph", fmt_p_exact_tex(r["p_holm"]))
        add_macro("ckghct", f"{cid}.n", f"{r['n_obs']:,}".replace(",", "{,}"))
        add_macro("ckghct", f"{cid}.nc", f"{r['n_clusters']:,}".replace(",", "{,}"))
    ea_hct = endpoint_audit.get("hct116_registered_audit", {})
    for fam in ("primary", "secondary"):
        for cid, rd in ea_hct.get(fam, {}).items():
            ro = rd["registered_r_sys_orth"]
            add_macro("ckghct", f"{cid}.orth.d", fmt_signed(ro["delta"]))
            add_macro("ckghct", f"{cid}.orth.ci", fmt_ci(ro["ci_lo"], ro["ci_hi"]))
            add_macro("ckghct", f"{cid}.orth.p", fmt_p_exact_tex(ro["p_raw"]))
            add_macro("ckghct", f"{cid}.orth.ph", fmt_p_exact_tex(ro.get("p_holm", ro["p_raw"])))
            for sub_k, tag in (
                ("in_cp_r_sys", "in_cp.sys"), ("out_cp_r_sys", "out_cp.sys"),
                ("in_cp_r_sys_orth", "in_cp.orth"), ("out_cp_r_sys_orth", "out_cp.orth"),
            ):
                if sub_k in rd:
                    s = rd[sub_k]
                    add_macro("ckghct", f"{cid}.{tag}.d", fmt_signed(s["delta"]))
                    add_macro("ckghct", f"{cid}.{tag}.ci", fmt_ci(s["ci_lo"], s["ci_hi"]))
                    add_macro("ckghct", f"{cid}.{tag}.p", fmt_p_exact_tex(s["p_raw"]))
            if "out_cp_share_r_sys" in rd:
                add_macro("ckghct", f"{cid}.out_share_sys", f"{rd['out_cp_share_r_sys']*100:.0f}\\%")
            if "out_cp_share_r_sys_orth" in rd:
                add_macro("ckghct", f"{cid}.out_share_orth", f"{rd['out_cp_share_r_sys_orth']*100:.0f}\\%")

    # 4c2. HCT116 per-complex biological consequence macros (from endpoint_audit_summary.json)
    pc_hct = endpoint_audit.get("per_complex", {}).get("orion_hct116", {})
    if pc_hct:
        n_cpx_tot = int(pc_hct["n_complexes"])
        n_imp_tier = int(pc_hct["n_improved_tierCpxIDF_vs_tier_orth"])
        n_imp_2blk = int(pc_hct["n_improved_2blkIDF_vs_go_orth"])
        add_macro("ckgcpx", "HCT.n_complexes", f"{n_cpx_tot}")
        add_macro("ckgcpx", "HCT.n_improved_tier", f"{n_imp_tier}")
        add_macro("ckgcpx", "HCT.pct_improved_tier", f"{100.0 * n_imp_tier / max(n_cpx_tot, 1):.0f}\\%")
        add_macro("ckgcpx", "HCT.median_d_tier", fmt_signed(pc_hct["median_delta_tierCpxIDF_orth"]))
        add_macro("ckgcpx", "HCT.n_improved_2blk", f"{n_imp_2blk}")
        add_macro("ckgcpx", "HCT.median_d_2blk", fmt_signed(pc_hct["median_delta_2blk_vs_go_orth"]))
        for rec in pc_hct.get("top20_by_tierCpxIDF_orth", []) + pc_hct.get("bottom5_by_tierCpxIDF_orth", []):
            short_id = rec["complex_id"].replace("CPX:", "")
            mt = rec["models"].get("KRR_PRESAGE_F40_TierMKL_selfDO", {})
            mc = rec["models"].get("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", {})
            add_macro("ckgcpx", f"{short_id}.n", f"{rec['n_subunits_tested']}")
            add_macro("ckgcpx", f"{short_id}.d_orth", fmt_signed(rec["delta_tierCpxIDF_vs_tier_orth"]))
            if mt and mc:
                add_macro("ckgcpx", f"{short_id}.orth_base", f"{mt['r_sys_orth']:.3f}")
                add_macro("ckgcpx", f"{short_id}.orth_cpx", f"{mc['r_sys_orth']:.3f}")
                add_macro("ckgcpx", f"{short_id}.retr_base", f"{mt['retrieval']:.3f}")
                add_macro("ckgcpx", f"{short_id}.retr_cpx", f"{mc['retrieval']:.3f}")
                add_macro("ckgcpx", f"{short_id}.sign_base", f"{mt['top20_sign_acc']*100:.0f}\\%")
                add_macro("ckgcpx", f"{short_id}.sign_cpx", f"{mc['top20_sign_acc']*100:.0f}\\%")

    # 4d. Matched single-screen official PIE macros (strict train_only 85% parity)
    if pie_data and "contexts" in pie_data:
        ctxs = ("k562", "rpe1", "hepg2", "jurkat")
        pie_ck_list = [
            "2blk_vs_PIE", "TierMKLCpx_vs_PIE", "TierMKLCpx_vs_PIE_raw", "TierMKLCpx_vs_TierMKL",
            "2blkIDF_vs_PIE_orth", "CKGOrth_vs_PIE_orth", "CKGOrth_vs_2blkIDF_orth",
            "TierMKL_CKGOrth_vs_PIE_orth", "TierMKL_CKGOrth_vs_TierMKL_orth", "TierMKL_CKGOrth_vs_TierMKLCpxIDF_orth",
        ]
        for ck_name in pie_ck_list:
            if not all(ck_name in pie_data["contexts"][c]["contrasts"] for c in ctxs):
                continue
            ds_vals = [pie_data["contexts"][c]["contrasts"][ck_name]["delta"] for c in ctxs]
            ph_vals = [pie_data["contexts"][c]["contrasts"][ck_name]["p_holm"] for c in ctxs]
            add_macro("ckgpie", f"{ck_name}.min", fmt_signed(min(ds_vals)))
            add_macro("ckgpie", f"{ck_name}.max", fmt_signed(max(ds_vals)))
            add_macro("ckgpie", f"{ck_name}.max_ph", fmt_p_exact_tex(max(ph_vals)))
        nc_pie = [pie_data["contexts"][c]["summary"]["no_change"]["all"]["r_sys"] for c in ctxs if "no_change" in pie_data["contexts"][c]["summary"]]
        if nc_pie:
            add_macro("ckgpie", "no_change.r_sys.min", f"{min(nc_pie):.3f}")
            add_macro("ckgpie", "no_change.r_sys.max", f"{max(nc_pie):.3f}")
        for c in ctxs:
            cd = pie_data["contexts"][c]
            add_macro("ckgpie", f"{c}.n_tr", f"{cd['n_train_val']:,}".replace(",", "{,}"))
            add_macro("ckgpie", f"{c}.n_te", f"{cd['n_test']:,}".replace(",", "{,}"))
            add_macro("ckgpie", f"{c}.n_cpx", f"{cd['n_has_cpx']:,}".replace(",", "{,}"))
            add_macro("ckgpie", f"{c}.n_cl", f"{cd['n_clusters']:,}".replace(",", "{,}"))
            for mname, md in cd["summary"].items():
                for st in ("all", "has_cpx", "no_cpx"):
                    if st not in md:
                        continue
                    for mk in ("r_sys_orth", "r_sys", "top20_mse", "r_delta"):
                        if mk not in md[st]:
                            continue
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
            if ds in summary_by_ds and "owl_ro_5blk_dmorth_selfDO" in summary_by_ds[ds]:
                r_owl = summary_by_ds[ds]["owl_ro_5blk_dmorth_selfDO"]["untouched"]["r_sys_orth"]
                gp = gears_data["datasets"][ds]["seed1"]["gears"]["r_sys_pred_centered_covered"]
                add_macro("ckggears", f"{dtag}.owlorth_minus_gears_pred_cent", fmt_signed(r_owl - gp))
            if ds in summary_by_ds and "cpx_vs_rest_2block_idf_selfDO" in summary_by_ds[ds]:
                r2 = summary_by_ds[ds]["cpx_vs_rest_2block_idf_selfDO"]["untouched"]["r_sys"]
                gp = gears_data["datasets"][ds]["seed1"]["gears"]["r_sys_pred_centered_covered"]
                add_macro("ckggears", f"{dtag}.2blk_minus_gears_pred_cent", fmt_signed(r2 - gp))

    # 4f. Official unmodified Genentech/PRESAGE parity macros (r_sys + r_sys_orth)
    ea_op = endpoint_audit.get("official_presage_audit", {})
    for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
        dtag = DS_SHORT[ds]
        pe = presage_off_data.get(ds)
        if not pe:
            raise FileNotFoundError(
                f"Missing official Genentech/PRESAGE parity outputs for {ds} in {CONF_DIR}. "
                "Download per_pert_metrics_v1.5.0.tar.gz or run scripts/run_official_presage_parity.py."
            )
        for vtag, vd in pe["variants"].items():
            short_v = vtag.replace("Official_PRESAGE_", "")
            for sl_k, sl_t in (("mean_no_shift", "raw"), ("mean_selfDO", "selfDO")):
                for mk in ("r_sys", "top20_mse", "r_delta"):
                    add_macro("ckgprsg", f"{dtag}.{short_v}.{sl_t}.{mk}", f"{vd[sl_k][mk]:.3f}")
            op_v = ea_op.get(ds, {}).get(vtag, {})
            if "no_shift_r_sys_orth" in op_v:
                add_macro("ckgprsg", f"{dtag}.{short_v}.raw.r_sys_orth", f"{op_v['no_shift_r_sys_orth']:.3f}")
            if "selfDO_r_sys_orth" in op_v:
                add_macro("ckgprsg", f"{dtag}.{short_v}.selfDO.r_sys_orth", f"{op_v['selfDO_r_sys_orth']:.3f}")
        for pname, pr in pe.get("paired_contrasts", {}).items():
            add_macro("ckgprsg", f"{dtag}.{pname}.d", fmt_signed(pr["delta"]))
            add_macro("ckgprsg", f"{dtag}.{pname}.ci", fmt_ci(pr["ci_lo"], pr["ci_hi"]))
            add_macro("ckgprsg", f"{dtag}.{pname}.p", fmt_p_exact_tex(pr["p_raw"]))
        if ds in ea_op and "contrast_F40Cpx_vs_F40_r_sys_orth" in ea_op[ds]:
            cr_o = ea_op[ds]["contrast_F40Cpx_vs_F40_r_sys_orth"]
            add_macro("ckgprsg", f"{dtag}.OffF40Cpx_vs_OffF40_orth.d", fmt_signed(cr_o["delta"]))
            add_macro("ckgprsg", f"{dtag}.OffF40Cpx_vs_OffF40_orth.p", fmt_p_exact_tex(cr_o["p_raw"]))
        # Point-estimate margins of OWL-Orth and Tier-MKL+OWL-Orth vs Official F40 on r_sys_orth
        off_f40_o = ea_op.get(ds, {}).get("Official_PRESAGE_F40", {}).get("selfDO_r_sys_orth")
        off_k35_o = ea_op.get(ds, {}).get("Official_PRESAGE_K35", {}).get("selfDO_r_sys_orth")
        if off_f40_o is not None and "owl_ro_5blk_dmorth_selfDO" in summary_by_ds[ds]:
            add_macro("ckgprsg", f"{dtag}.OWLOrth_vs_OffF40_orth.d", fmt_signed(summary_by_ds[ds]["owl_ro_5blk_dmorth_selfDO"]["untouched"]["r_sys_orth"] - off_f40_o))
        if off_k35_o is not None and "owl_ro_5blk_dmorth_selfDO" in summary_by_ds[ds]:
            add_macro("ckgprsg", f"{dtag}.OWLOrth_vs_OffK35_orth.d", fmt_signed(summary_by_ds[ds]["owl_ro_5blk_dmorth_selfDO"]["untouched"]["r_sys_orth"] - off_k35_o))
        if off_f40_o is not None and "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO" in summary_by_ds[ds]:
            add_macro("ckgprsg", f"{dtag}.TierMKL_OWLOrth_vs_OffF40_orth.d", fmt_signed(summary_by_ds[ds]["KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"]["untouched"]["r_sys_orth"] - off_f40_o))

    # 4f2. Exact 85% train-only Official Genentech/PRESAGE parity macros (R6.5)
    if presage_tronly_data and "datasets" in presage_tronly_data:
        for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
            dtag = DS_SHORT[ds]
            pt = presage_tronly_data["datasets"].get(ds)
            if not pt:
                continue
            add_macro("ckgprsg", f"{dtag}.tronly.n_tr", f"{pt['n_train_only']}")
            add_macro("ckgprsg", f"{dtag}.tronly.n_te", f"{pt['n_test']}")
            for mname, md in pt["summary"].items():
                for mk in ("r_sys_orth", "r_sys", "top20_mse", "r_delta", "retrieval"):
                    if mk in md:
                        add_macro("ckgprsg", f"{dtag}.tronly.{mname}.{mk}", f"{md[mk]:.3f}")
            for cname, cr in pt["contrasts"].items():
                add_macro("ckgprsg", f"{dtag}.tronly.{cname}.d", fmt_signed(cr["delta"]))
                add_macro("ckgprsg", f"{dtag}.tronly.{cname}.ci", fmt_ci(cr["ci_lo"], cr["ci_hi"]))
                add_macro("ckgprsg", f"{dtag}.tronly.{cname}.p", fmt_p_exact_tex(cr["p_raw"]))

    # 4g. Helper summary macros so manuscript prose & captions hold zero typed benchmark literals
    if orion_p1_p8_holm:
        add_macro("ckgval", "HEK.min_primary_ph", f"{min(orion_p1_p8_holm.values()):.2f}")
    if "orion_hek293t" in summary_by_ds:
        hek_shifted_orth = [
            v["all"]["r_sys_orth"]
            for m, v in summary_by_ds["orion_hek293t"].items()
            if not m.startswith("_") and m.endswith("_selfDO") and "r_sys_orth" in v.get("all", {})
        ]
        if hek_shifted_orth:
            add_macro("ckgval", "HEK.shifted_orth_min", f"{min(hek_shifted_orth):.3f}")
            add_macro("ckgval", "HEK.shifted_orth_max", f"{max(hek_shifted_orth):.3f}")
    if "orion_hct116" in summary_by_ds:
        sh = summary_by_ds["orion_hct116"]
        if "cpx_vs_rest_2block_idf_selfDO" in sh and "KRR_PRESAGE_Knowledge_35_selfDO" in sh:
            d_hct_k35 = sh["cpx_vs_rest_2block_idf_selfDO"]["all"]["r_sys"] - sh["KRR_PRESAGE_Knowledge_35_selfDO"]["all"]["r_sys"]
            add_macro("ckgval", "HCT.d_2blkIDF_K35_rsys", fmt_signed(d_hct_k35))
    pre22_d = [
        abs(contrasts_all["S2c_Pre2022GAF_vs_2025GAF_rsys"]["per_dataset"][ds]["delta"])
        for ds in ("replogle_k562_essential", "replogle_rpe1_essential")
        if ds in contrasts_all.get("S2c_Pre2022GAF_vs_2025GAF_rsys", {}).get("per_dataset", {})
    ]
    if pre22_d:
        add_macro("ckgval", "Pre2022.abs_min", f"{min(pre22_d):.3f}")
        add_macro("ckgval", "Pre2022.abs_max", f"{max(pre22_d):.3f}")
    # Active-screen Zo-1 single-screen arm range (R6.10)
    zo1_act = [summary_by_ds[d]["zo1_string_v12_op_selfDO"]["untouched"]["r_sys_orth"] for d in MAIN_DATASETS if "zo1_string_v12_op_selfDO" in summary_by_ds[d]]
    if zo1_act:
        add_macro("ckgval", "Active.zo1.r_sys_orth.min", f"{min(zo1_act):.3f}")
        add_macro("ckgval", "Active.zo1.r_sys_orth.max", f"{max(zo1_act):.3f}")
    # HCT116 empirical mean-axis diagnostics & tie-corrected retrieval (R6.3, R6.9)
    hct_diag_aliases = {
        "no_change": "no_change",
        "const_off_axis": "const_off_axis",
        "2blkIDF": "cpx_vs_rest_2block_idf_selfDO",
        "K35": "KRR_PRESAGE_Knowledge_35_selfDO",
        "F40": "KRR_PRESAGE_Full_40_selfDO",
        "TierMKL": "KRR_PRESAGE_F40_TierMKL_selfDO",
        "TierCpxIDF": "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
        "OWL5MSE": "owl_ro_5blk_mse_selfDO",
        "OWLOrth": "owl_ro_5blk_dmorth_selfDO",
        "TierOWLMSE": "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO",
        "TierOWLOrth": "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO",
    }
    hct_ea_m = endpoint_audit.get("screens", {}).get("orion_hct116", {}).get("models", {})
    for alias, mk in hct_diag_aliases.items():
        md = hct_ea_m.get(mk, {}).get("full_all")
        if not md:
            continue
        add_macro("ckgval", f"HCT.diag.{alias}.orth", f"{md['r_sys_orth']:.3f}")
        add_macro("ckgval", f"HCT.diag.{alias}.rsys", f"{md['r_sys']:.3f}")
        add_macro("ckgval", f"HCT.diag.{alias}.rdel", f"{md.get('r_delta', 0.0):.3f}")
        add_macro("ckgval", f"HCT.diag.{alias}.mse", f"{md['top20_mse']:.4f}")
        add_macro("ckgval", f"HCT.diag.{alias}.retr", f"{md.get('retrieval', 0.5):.3f}")
        add_macro("ckgval", f"HCT.diag.{alias}.mean_a", fmt_signed(md.get("mean_a_hat", 0.0)))
        add_macro("ckgval", f"HCT.diag.{alias}.corr_a", fmt_signed(md.get("corr_a_hat_a_obs", 0.0)))

    # 4h. Round 7 audit macros (\ckgrs{...}: R7.2 on-target/off-target, R7.5 asserted vs ELK,
    #     R7.6 20-seed Rand 5-blk distribution, R7.7 GWPS OOD GO-complex overlap, R7.8 pre-2022 drift)
    if r7_audit_data:
        oa = r7_audit_data.get("ontarget_audit", {})
        tm_act_vals = []
        for ds in ALL_DATASETS:
            if ds not in oa:
                continue
            dtag = DS_SHORT[ds]
            v = oa[ds]
            n_u = int(v["n_untouched"])
            n_ro = int(v["n_in_readout_untouched"])
            pct_ro = 100.0 * n_ro / max(n_u, 1)
            add_macro("ckgrs", f"{dtag}.in_ro", f"{n_ro:,}".replace(",", "{,}"))
            add_macro("ckgrs", f"{dtag}.n_unt", f"{n_u:,}".replace(",", "{,}"))
            add_macro("ckgrs", f"{dtag}.in_ro_pct", f"{pct_ro:.1f}\\%")
            tm_u = v.get("models", {}).get("train_mean_selfDO", {}).get("untouched", {})
            if "r_sys_orth" in tm_u:
                add_macro("ckgrs", f"{dtag}.tm_shift.orth", f"{tm_u['r_sys_orth']:.3f}")
                if ds in MAIN_DATASETS:
                    tm_act_vals.append(tm_u["r_sys_orth"])
            for mk_a, alias in (
                ("owl_ro_5blk_mse_selfDO", "owl_mse"),
                ("owl_ro_5blk_dmorth_selfDO", "owl_orth"),
                ("KRR_PRESAGE_Full_40_selfDO", "f40"),
                ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "tier_owlorth"),
            ):
                mu_d = v.get("models", {}).get(mk_a, {}).get("untouched", {})
                if "r_sys_orth_offtarget" in mu_d:
                    add_macro("ckgrs", f"{dtag}.{alias}.off", f"{mu_d['r_sys_orth_offtarget']:.3f}")
                    add_macro("ckgrs", f"{dtag}.{alias}.orth", f"{mu_d['r_sys_orth']:.3f}")
        if tm_act_vals:
            add_macro("ckgrs", "Active.tm_shift.min", f"{min(tm_act_vals):.3f}")
            add_macro("ckgrs", "Active.tm_shift.max", f"{max(tm_act_vals):.3f}")

        ood_a = r7_audit_data.get("gwps_ood_overlap_audit", {})
        if ood_a:
            cnts = ood_a.get("counts", {})
            fracs = ood_a.get("fractions_of_in_cp", {})
            for k_c in ("in_cp_all", "in_cp_shared_direct_go_cpx", "in_cp_zero_direct_go_cpx", "in_cp_zero_blk2_ge07", "in_cp_zero_blk2_any", "out_cp"):
                if k_c in cnts:
                    add_macro("ckgrs", f"OOD.{k_c}.n", f"{int(cnts[k_c]):,}".replace(",", "{,}"))
            for k_f in ("shared_direct_go_cpx", "shared_blk2_ge07", "shared_blk2_any"):
                if k_f in fracs:
                    add_macro("ckgrs", f"OOD.{k_f}.pct", f"{100.0 * fracs[k_f]:.1f}\\%")
            for st_k, st_d in ood_a.get("strata", {}).items():
                mm = st_d.get("means_r_sys_orth", {})
                for mk_s, alias in (
                    ("cpx_vs_rest_2block_idf_selfDO", "2blk"),
                    ("owl_ro_5blk_mse_selfDO", "owl_mse"),
                    ("owl_ro_5blk_dmorth_selfDO", "owl_orth"),
                    ("string_v12_expdb_krr_selfDO", "str12"),
                ):
                    if mk_s in mm:
                        add_macro("ckgrs", f"OOD.{st_k}.{alias}", f"{mm[mk_s]:.3f}")
                for ck_s, cv_s in st_d.get("contrasts", {}).items():
                    add_macro("ckgrs", f"OOD.{st_k}.{ck_s}.d", fmt_signed(cv_s["delta"]))
                    add_macro("ckgrs", f"OOD.{st_k}.{ck_s}.ci", fmt_ci(cv_s["ci_lo"], cv_s["ci_hi"]))
                    add_macro("ckgrs", f"OOD.{st_k}.{ck_s}.p", fmt_p_exact_tex(cv_s["p_raw"]))

    if r7_rand5_data:
        elk_deltas_act = []
        rand_deltas_act = []
        for ds, rd in r7_rand5_data.items():
            dtag = DS_SHORT[ds]
            for sl_key, sl_tag in (("summary_untouched", "unt"), ("summary_all", "all")):
                sd = rd.get(sl_key, {})
                for mk, mtag in (("r_sys_orth", "orth"), ("retrieval", "retr"), ("top20_mse", "mse")):
                    m = sd.get(mk)
                    if not m:
                        continue
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.owl", f"{m['owl_ro']:.3f}")
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.rmean", f"{m['rand_mean']:.3f}")
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.rsd", f"{m['rand_sd']:.3f}")
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.rmin", f"{m['rand_min']:.3f}")
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.rmax", f"{m['rand_max']:.3f}")
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.beat", f"{int(m['n_seeds_beaten'])}/{int(m['n_seeds'])}")
                    add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.dmean", fmt_signed(m["delta_vs_rand_mean"]))
                    if m.get("asserted_go_basic") is not None:
                        ab = float(m["asserted_go_basic"])
                        ed = float(m["owl_ro"]) - ab
                        add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.asserted", f"{ab:.3f}")
                        add_macro("ckgrs", f"R5.{dtag}.{sl_tag}.{mtag}.elk_minus_asserted", fmt_signed(ed))
                        if sl_tag == "unt" and mtag == "orth" and ds in MAIN_DATASETS:
                            elk_deltas_act.append(ed)
                    if sl_tag == "unt" and mtag == "orth" and ds in MAIN_DATASETS:
                        rand_deltas_act.append(float(m["delta_vs_rand_mean"]))
        if elk_deltas_act:
            add_macro("ckgrs", "R5.Active.elk_minus_asserted.min", fmt_signed(min(elk_deltas_act)))
            add_macro("ckgrs", "R5.Active.elk_minus_asserted.max", fmt_signed(max(elk_deltas_act)))
        if rand_deltas_act:
            add_macro("ckgrs", "R5.Active.dmean.min", fmt_signed(min(rand_deltas_act)))
            add_macro("ckgrs", "R5.Active.dmean.max", fmt_signed(max(rand_deltas_act)))

    # R7.8 pre-June-2022 vs 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF Replogle drift macros (standalone vs multi-source)
    pre22_drifts, pre22_sa_drifts, pre22_ms_drifts = [], [], []
    for ds in ("replogle_k562_essential", "replogle_rpe1_essential", "replogle_k562_gwps", "replogle_k562_gwps_cpx_ood"):
        dmap = summary_by_ds.get(ds, {})
        dtag = DS_SHORT[ds]
        for mk_base, alias, is_ms in (
            ("owl_ro_5blk_mse_selfDO", "owl_mse", False),
            ("owl_ro_5blk_dmorth_selfDO", "owl_orth", False),
            ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "tier_owlorth", True),
        ):
            prior_k = f"{mk_base}__go2025"
            if mk_base in dmap and prior_k in dmap:
                v22 = dmap[mk_base]["untouched"].get("r_sys_orth")
                v24 = dmap[prior_k]["untouched"].get("r_sys_orth")
                if v22 is not None and v24 is not None:
                    diff = v22 - v24
                    add_macro("ckgrs", f"Pre22.{dtag}.{alias}.d24", fmt_signed(diff))
                    pre22_drifts.append(abs(diff))
                    (pre22_ms_drifts if is_ms else pre22_sa_drifts).append(abs(diff))
    if pre22_drifts:
        add_macro("ckgrs", "Pre22.max_abs_drift", f"{max(pre22_drifts):.3f}")
    if pre22_sa_drifts:
        add_macro("ckgrs", "Pre22.sa.min_abs_drift", f"{min(pre22_sa_drifts):.3f}")
        add_macro("ckgrs", "Pre22.sa.max_abs_drift", f"{max(pre22_sa_drifts):.3f}")
    if pre22_ms_drifts:
        add_macro("ckgrs", "Pre22.ms.max_abs_drift", f"{max(pre22_ms_drifts):.3f}")

    # 4i. Pre-registered KOLF2.1J confirmatory holdout macros (\ckgkolf{...})
    if kolf_data:
        add_macro("ckgkolf", "n_obs", f"{int(kolf_data['n_obs']):,}".replace(",", "{,}"))
        add_macro("ckgkolf", "n_in_cp", f"{int(kolf_data['n_in_cp']):,}".replace(",", "{,}"))
        add_macro("ckgkolf", "n_has_cpx", f"{int(kolf_data['n_has_cpx']):,}".replace(",", "{,}"))
        add_macro("ckgkolf", "n_in_readout", f"{int(kolf_data['n_in_readout']):,}".replace(",", "{,}"))
        add_macro("ckgkolf", "n_clusters", f"{int(kolf_data['n_clusters']):,}".replace(",", "{,}"))
        add_macro("ckgkolf", "in_ro_pct", f"{100.0 * kolf_data['n_in_readout'] / max(kolf_data['n_obs'], 1):.1f}\\%")
        prep_k = kolf_data.get("preprocessing", {})
        if "n_obs_total" in prep_k:
            add_macro("ckgkolf", "n_cells", f"{int(prep_k['n_obs_total']):,}".replace(",", "{,}"))
        if "n_ntc_cells" in prep_k:
            add_macro("ckgkolf", "n_ntc", f"{int(prep_k['n_ntc_cells']):,}".replace(",", "{,}"))
        n_pass = sum(1 for r in kolf_data.get("primary_contrasts", []) if r.get("passed_alpha05"))
        add_macro("ckgkolf", "n_primary_pass", f"{n_pass}/{len(kolf_data.get('primary_contrasts', []))}")
        for cid, rec in kolf_by_id.items():
            add_macro("ckgkolf", f"{cid}.d", fmt_signed(rec["delta"]))
            add_macro("ckgkolf", f"{cid}.ci", fmt_ci(rec["ci_lo"], rec["ci_hi"]))
            add_macro("ckgkolf", f"{cid}.p", fmt_p_exact_tex(rec["p_raw"]))
            add_macro("ckgkolf", f"{cid}.ph", fmt_p_exact_tex(rec["p_holm"]))
            if "offtarget_delta" in rec:
                add_macro("ckgkolf", f"{cid}.off", fmt_signed(rec["offtarget_delta"]))
                add_macro("ckgkolf", f"{cid}.off_p", fmt_p_exact_tex(rec["offtarget_p_raw"]))
        pc_k = kolf_data.get("per_complex", {})
        if pc_k:
            n_ck = int(pc_k.get("n_complexes", 0))
            n_io = int(pc_k.get("n_improved_tier_owlorth", 0))
            n_ic = int(pc_k.get("n_improved_tier_cpxidf", 0))
            add_macro("ckgkolf", "pc.n_complexes", f"{n_ck}")
            add_macro("ckgkolf", "pc.n_imp_owlorth", f"{n_io}")
            add_macro("ckgkolf", "pc.n_imp_cpxidf", f"{n_ic}")
            add_macro("ckgkolf", "pc.pct_imp_owlorth", f"{100.0 * n_io / max(n_ck, 1):.1f}\\%")
            add_macro("ckgkolf", "pc.med_owlorth", fmt_signed(pc_k.get("median_delta_tier_owlorth", 0.0)))
            add_macro("ckgkolf", "pc.med_cpxidf", fmt_signed(pc_k.get("median_delta_tier_cpxidf", 0.0)))
        tr_k = kolf_data.get("standalone_dm_tradeoffs", {})
        for tk, alias in (("OWLOrth_vs_OWLRO_retrieval", "dm_retr"), ("OWLOrth_vs_OWLRO_top20_mse", "dm_mse")):
            if tk in tr_k:
                add_macro("ckgkolf", f"{alias}.d", fmt_signed(tr_k[tk]["delta"]))
                add_macro("ckgkolf", f"{alias}.p", fmt_p_exact_tex(tr_k[tk]["p_raw"]))

    # 4i-ext. KOLF2.1J multi-metric audit (R8.1-R8.3): MSE, retrieval, r_sys for K1-K5/KS1-KS6,
    #         OWL-RO vs 2-blk, Tier+Cpx2 vs Tier+CpxIDF, and K4 by Complex Portal membership
    kolf_extra_metrics: Dict[str, Dict[str, dict]] = {}
    if kolf_data and "kolf21j_hipsc_strong" in all_loaded:
        kd = all_loaded["kolf21j_hipsc_strong"]
        k_cl = kd["clusters"]
        k_in_cp = kd["in_cp"]
        k_models = kd["models"]
        c_kolf_spec = json.loads((PKG_DIR / "PROSPECTIVE_KOLF_CONTRACT.json").read_text())
        k_items_all = list(c_kolf_spec.get("primary_contrasts", [])) + list(c_kolf_spec.get("secondary_contrasts", []))
        for mk_aud in ("top20_mse", "retrieval", "r_sys"):
            prim_ps_m, prim_ids_m = [], []
            for idx_k, item in enumerate(k_items_all):
                cid = item["id"]
                ma, mb = item["model_a"], item["model_b"]
                if ma not in k_models or mb not in k_models or mk_aud not in k_models[ma] or mk_aud not in k_models[mb]:
                    continue
                va, vb = k_models[ma][mk_aud], k_models[mb][mk_aud]
                b = paired_gene_bootstrap(va, vb, k_cl, n_boot=5000, seed=20268000 + idx_k)
                p = paired_gene_signflip_p(va, vb, k_cl, n_perm=10000, seed=20269000 + idx_k)
                kolf_extra_metrics.setdefault(cid, {})[mk_aud] = {
                    "delta": float(b["delta"]),
                    "ci_lo": float(b["ci_lo"]),
                    "ci_hi": float(b["ci_hi"]),
                    "p_raw": float(p),
                }
                if cid.startswith("K") and not cid.startswith("KS"):
                    prim_ps_m.append(float(p))
                    prim_ids_m.append(cid)
            if prim_ps_m:
                ph_m = holm_bonferroni(prim_ps_m)
                for cid, phv in zip(prim_ids_m, ph_m):
                    kolf_extra_metrics[cid][mk_aud]["p_holm"] = float(phv)
                if mk_aud == "top20_mse":
                    add_macro("ckgkolf", "K_mse.ph_min", fmt_p(min(ph_m)))
        for cid_m, mk_aud, al in (
            ("K4", "top20_mse", "K4.mse"),
            ("K4", "retrieval", "K4.retr"),
            ("K2", "retrieval", "K2.retr"),
        ):
            rec_m = kolf_extra_metrics.get(cid_m, {}).get(mk_aud)
            if rec_m:
                add_macro("ckgkolf", f"{al}.d", fmt_signed(rec_m["delta"], 4 if mk_aud == "top20_mse" else 3))
                add_macro("ckgkolf", f"{al}.p", fmt_p_exact_tex(rec_m["p_raw"]))
        for al, ma, mb in (
            ("OWL_vs_2blk", "owl_ro_5blk_mse_selfDO", "cpx_vs_rest_2block_idf_selfDO"),
            ("TierCpx2_vs_TierCpxIDF", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"),
        ):
            if ma in k_models and mb in k_models:
                va, vb = k_models[ma]["r_sys_orth"], k_models[mb]["r_sys_orth"]
                b = paired_gene_bootstrap(va, vb, k_cl, n_boot=5000, seed=20269500)
                p = paired_gene_signflip_p(va, vb, k_cl, n_perm=10000, seed=20269600)
                add_macro("ckgkolf", f"{al}.d", fmt_signed(b["delta"], 4))
                add_macro("ckgkolf", f"{al}.d3", fmt_signed(b["delta"], 3))
                add_macro("ckgkolf", f"{al}.ci", fmt_ci(b["ci_lo"], b["ci_hi"]))
                add_macro("ckgkolf", f"{al}.p", fmt_p_exact_tex(p))
        # K4 split by Complex Portal membership (in_cp vs out_cp)
        ma_k4 = "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"
        mb_k4 = "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO"
        if ma_k4 in k_models and mb_k4 in k_models:
            for al, msk in (("K4.in_cp", k_in_cp), ("K4.out_cp", ~k_in_cp)):
                cl_sub = [k_cl[i] for i in range(len(k_cl)) if msk[i]]
                b = paired_gene_bootstrap(k_models[ma_k4]["r_sys_orth"][msk], k_models[mb_k4]["r_sys_orth"][msk], cl_sub, n_boot=5000, seed=20269700)
                p = paired_gene_signflip_p(k_models[ma_k4]["r_sys_orth"][msk], k_models[mb_k4]["r_sys_orth"][msk], cl_sub, n_perm=10000, seed=20269800)
                add_macro("ckgkolf", f"{al}.d", fmt_signed(b["delta"]))
                add_macro("ckgkolf", f"{al}.ci", fmt_ci(b["ci_lo"], b["ci_hi"]))
                add_macro("ckgkolf", f"{al}.p", fmt_p_exact_tex(p))

    # 4j. Comprehensive ArcInstitute/PIE macros (\ckgpiec{...}: 3-seed, 4k-step, official wdataset & xdataset)
    if pie_comp_data:
        ss_all = pie_comp_data.get("single_screen_3seed_and_4k", {})
        wds_all = pie_comp_data.get("official_wdataset_unseen_ctx_pert", {})
        xds_all = pie_comp_data.get("official_xdataset_test_unseen", {})
        xov_all = pie_comp_data.get("official_xdataset_single_screen_overlap", {})
        s3_means, s3_sds, d4k_vs_s42, dtier_vs_ens, dtier_vs_4klast, s4klast_vals = [], [], [], [], [], []
        dowl_vs_ens, powl_vs_ens, dowl_vs_4klast, powl_vs_4klast = [], [], [], []
        wds_raw_vals, xds_raw_vals, wds_xctx_tier_vals, wds_xctx_owl_vals = [], [], [], []
        pie_npz_path = CONF_DIR / "pie_comprehensive_comparison_per_pert.npz"
        pie_npz = np.load(pie_npz_path, allow_pickle=True) if pie_npz_path.exists() else None
        for c in ("k562", "rpe1", "hepg2", "jurkat"):
            if c in ss_all:
                s3 = ss_all[c].get("seed3_mean_sd", {}).get("PIE_3seed_selfDO", {})
                if "r_sys_orth" in s3:
                    add_macro("ckgpiec", f"ss.{c}.s3.orth.mean", f"{s3['r_sys_orth']['mean']:.3f}")
                    add_macro("ckgpiec", f"ss.{c}.s3.orth.sd", f"{s3['r_sys_orth']['sd']:.3f}")
                    add_macro("ckgpiec", f"ss.{c}.s3.rsys.mean", f"{s3['r_sys']['mean']:.3f}")
                    add_macro("ckgpiec", f"ss.{c}.s3.off.mean", f"{s3['r_sys_orth_offtarget']['mean']:.3f}")
                    s3_means.append(s3["r_sys_orth"]["mean"])
                    s3_sds.append(s3["r_sys_orth"]["sd"])
                for mk_s, alias in (
                    ("PIE_3seed_ens_selfDO", "ens"),
                    ("PIE_4k_best_selfDO", "4k_best"),
                    ("PIE_4k_last_selfDO", "4k_last"),
                    ("owl_ro_5blk_mse_selfDO", "owl_ro"),
                    ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "tier_owlorth"),
                ):
                    ms_d = ss_all[c].get("summary", {}).get(mk_s, {}).get("all")
                    if ms_d:
                        add_macro("ckgpiec", f"ss.{c}.{alias}.orth", f"{ms_d['r_sys_orth']:.3f}")
                        add_macro("ckgpiec", f"ss.{c}.{alias}.off", f"{ms_d['r_sys_orth_offtarget']:.3f}")
                        add_macro("ckgpiec", f"ss.{c}.{alias}.rsys", f"{ms_d['r_sys']:.3f}")
                        if alias == "4k_last":
                            s4klast_vals.append(ms_d["r_sys_orth"])
                for ck_s, calias in (
                    ("TierOWLOrth_vs_PIE_3seed_ens", "tier_vs_ens"),
                    ("TierOWLOrth_vs_PIE_4k_best", "tier_vs_4k"),
                    ("TierOWLOrth_vs_PIE_4k_last", "tier_vs_4k_last"),
                    ("PIE_4k_best_vs_s42", "4k_vs_s42"),
                    ("OWLRO_vs_PIE_3seed_ens", "owlro_vs_ens"),
                ):
                    cr_s = ss_all[c].get("contrasts", {}).get(ck_s)
                    if cr_s:
                        add_macro("ckgpiec", f"ss.{c}.{calias}.d", fmt_signed(cr_s["delta"]))
                        add_macro("ckgpiec", f"ss.{c}.{calias}.ci", fmt_ci(cr_s["ci_lo"], cr_s["ci_hi"]))
                        add_macro("ckgpiec", f"ss.{c}.{calias}.p", fmt_p_exact_tex(cr_s["p_raw"]))
                        if calias == "4k_vs_s42":
                            d4k_vs_s42.append(cr_s["delta"])
                        if calias == "tier_vs_ens":
                            dtier_vs_ens.append(cr_s["delta"])
                        if calias == "tier_vs_4k_last":
                            dtier_vs_4klast.append(cr_s["delta"])
                        if calias == "owlro_vs_ens":
                            dowl_vs_ens.append(cr_s["delta"])
                            powl_vs_ens.append(cr_s["p_raw"])
                if pie_npz is not None and f"ss_{c}__owl_ro_5blk_mse_selfDO__r_sys_orth" in pie_npz.files and f"ss_{c}__PIE_4k_last_selfDO__r_sys_orth" in pie_npz.files:
                    _cl = pie_npz[f"ss_{c}__comp_ids"]
                    _va = pie_npz[f"ss_{c}__owl_ro_5blk_mse_selfDO__r_sys_orth"]
                    _vb = pie_npz[f"ss_{c}__PIE_4k_last_selfDO__r_sys_orth"]
                    _rb = paired_gene_bootstrap(_va, _vb, _cl, n_boot=5000, seed=20261215)
                    _pv = paired_gene_signflip_p(_va, _vb, _cl, n_perm=10000, seed=20261215)
                    add_macro("ckgpiec", f"ss.{c}.owlro_vs_4k_last.d", fmt_signed(_rb["delta"]))
                    add_macro("ckgpiec", f"ss.{c}.owlro_vs_4k_last.ci", fmt_ci(_rb["ci_lo"], _rb["ci_hi"]))
                    add_macro("ckgpiec", f"ss.{c}.owlro_vs_4k_last.p", fmt_p_exact_tex(_pv))
                    dowl_vs_4klast.append(_rb["delta"])
                    powl_vs_4klast.append(_pv)
            if c in wds_all:
                add_macro("ckgpiec", f"wds.{c}.n_test", f"{int(wds_all[c]['n_test'])}")
                for mk_w, alias in (
                    ("PIE_official_wdataset_raw", "pie_raw"),
                    ("PIE_official_wdataset_selfDO", "pie_do"),
                    ("owl_ro_5blk_mse_selfDO", "owl_ro"),
                    ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "tier_owlorth"),
                    ("xctx_owl_ro_mse_raw", "xctx_owl_raw"),
                    ("xctx_tier_cpxidf_raw", "xctx_tier_cpxidf_raw"),
                    ("xctx_tier_cpxowl_dmorth_raw", "xctx_tier_raw"),
                    ("xctx_tier_cpxowl_dmorth_xshift", "xctx_tier_xshift"),
                ):
                    mw = wds_all[c].get("summary", {}).get(mk_w, {}).get("all")
                    if mw:
                        add_macro("ckgpiec", f"wds.{c}.{alias}.orth", f"{mw['r_sys_orth']:.3f}")
                        add_macro("ckgpiec", f"wds.{c}.{alias}.off", f"{mw['r_sys_orth_offtarget']:.3f}")
                        add_macro("ckgpiec", f"wds.{c}.{alias}.rsys", f"{mw['r_sys']:.3f}")
                        if alias == "pie_raw":
                            wds_raw_vals.append(mw["r_sys_orth"])
                        if alias == "xctx_tier_raw":
                            wds_xctx_tier_vals.append(mw["r_sys_orth"])
                        if alias == "xctx_owl_raw":
                            wds_xctx_owl_vals.append(mw["r_sys_orth"])
                for ck_w, calias in (
                    ("TierOWLOrth_vs_PIE_wds_raw", "tier_vs_raw"),
                    ("TierOWLOrth_vs_PIE_wds_selfDO", "tier_vs_do"),
                    ("OWLRO_vs_PIE_wds_raw", "owlro_vs_raw"),
                    ("xctx_TierOWLOrth_raw_vs_PIE_wds_raw", "xctx_tier_vs_raw"),
                    ("xctx_OWLRO_raw_vs_PIE_wds_raw", "xctx_owl_vs_raw"),
                ):
                    cw = wds_all[c].get("contrasts", {}).get(ck_w)
                    if cw:
                        add_macro("ckgpiec", f"wds.{c}.{calias}.d", fmt_signed(cw["delta"]))
                        add_macro("ckgpiec", f"wds.{c}.{calias}.ci", fmt_ci(cw["ci_lo"], cw["ci_hi"]))
                        add_macro("ckgpiec", f"wds.{c}.{calias}.p", fmt_p_exact_tex(cw["p_raw"]))
            if c in xds_all:
                add_macro("ckgpiec", f"xds.{c}.n_test", f"{int(xds_all[c]['n_test'])}")
                for mk_x, alias in (
                    ("PIE_official_xdataset_raw", "pie_raw"),
                    ("PIE_official_xdataset_selfDO", "pie_do"),
                    ("owl_ro_5blk_mse_selfDO", "owl_ro"),
                    ("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "tier_owlorth"),
                ):
                    mx = xds_all[c].get("summary", {}).get(mk_x, {}).get("all")
                    if mx:
                        add_macro("ckgpiec", f"xds.{c}.{alias}.orth", f"{mx['r_sys_orth']:.3f}")
                        add_macro("ckgpiec", f"xds.{c}.{alias}.off", f"{mx['r_sys_orth_offtarget']:.3f}")
                        add_macro("ckgpiec", f"xds.{c}.{alias}.rsys", f"{mx['r_sys']:.3f}")
                        if alias == "pie_raw":
                            xds_raw_vals.append(mx["r_sys_orth"])
                for ck_x, calias in (
                    ("TierOWLOrth_vs_PIE_xds_raw", "tier_vs_raw"),
                    ("TierOWLOrth_vs_PIE_xds_selfDO", "tier_vs_do"),
                    ("OWLRO_vs_PIE_xds_raw", "owlro_vs_raw"),
                ):
                    cx = xds_all[c].get("contrasts", {}).get(ck_x)
                    if cx:
                        add_macro("ckgpiec", f"xds.{c}.{calias}.d", fmt_signed(cx["delta"]))
                        add_macro("ckgpiec", f"xds.{c}.{calias}.ci", fmt_ci(cx["ci_lo"], cx["ci_hi"]))
                        add_macro("ckgpiec", f"xds.{c}.{calias}.p", fmt_p_exact_tex(cx["p_raw"]))
        if s3_sds:
            add_macro("ckgpiec", "ss.s3.sd.max", f"{max(s3_sds):.3f}")
            add_macro("ckgpiec", "ss.s3.orth.min", f"{min(s3_means):.3f}")
            add_macro("ckgpiec", "ss.s3.orth.max", f"{max(s3_means):.3f}")
        if d4k_vs_s42:
            add_macro("ckgpiec", "ss.4k_vs_s42.min", fmt_signed(min(d4k_vs_s42)))
            add_macro("ckgpiec", "ss.4k_vs_s42.max", fmt_signed(max(d4k_vs_s42)))
        if dtier_vs_ens:
            add_macro("ckgpiec", "ss.tier_vs_ens.min", fmt_signed(min(dtier_vs_ens)))
            add_macro("ckgpiec", "ss.tier_vs_ens.max", fmt_signed(max(dtier_vs_ens)))
        if dtier_vs_4klast:
            add_macro("ckgpiec", "ss.tier_vs_4klast.min", fmt_signed(min(dtier_vs_4klast)))
            add_macro("ckgpiec", "ss.tier_vs_4klast.max", fmt_signed(max(dtier_vs_4klast)))
        if dowl_vs_ens:
            add_macro("ckgpiec", "ss.owl_vs_ens.min", fmt_signed(min(dowl_vs_ens)))
            add_macro("ckgpiec", "ss.owl_vs_ens.max", fmt_signed(max(dowl_vs_ens)))
            add_macro("ckgpiec", "ss.owl_vs_ens.pmax", f"{max(powl_vs_ens):.3f}")
        if dowl_vs_4klast:
            add_macro("ckgpiec", "ss.owl_vs_4klast.min", fmt_signed(min(dowl_vs_4klast)))
            add_macro("ckgpiec", "ss.owl_vs_4klast.max", fmt_signed(max(dowl_vs_4klast)))
            add_macro("ckgpiec", "ss.owl_vs_4klast.pmax", f"{max(powl_vs_4klast):.4f}")
        if s4klast_vals:
            add_macro("ckgpiec", "ss.4klast.min", f"{min(s4klast_vals):.3f}")
            add_macro("ckgpiec", "ss.4klast.max", f"{max(s4klast_vals):.3f}")
        if wds_raw_vals:
            add_macro("ckgpiec", "wds.pie_raw.orth.min", f"{min(wds_raw_vals):.3f}")
            add_macro("ckgpiec", "wds.pie_raw.orth.max", f"{max(wds_raw_vals):.3f}")
        if wds_xctx_tier_vals:
            add_macro("ckgpiec", "wds.xctx_tier.orth.min", f"{min(wds_xctx_tier_vals):.3f}")
            add_macro("ckgpiec", "wds.xctx_tier.orth.max", f"{max(wds_xctx_tier_vals):.3f}")
        if wds_xctx_owl_vals:
            add_macro("ckgpiec", "wds.xctx_owl.orth.min", f"{min(wds_xctx_owl_vals):.3f}")
            add_macro("ckgpiec", "wds.xctx_owl.orth.max", f"{max(wds_xctx_owl_vals):.3f}")
        if xds_raw_vals:
            add_macro("ckgpiec", "xds.pie_raw.orth.min", f"{min(xds_raw_vals):.3f}")
            add_macro("ckgpiec", "xds.pie_raw.orth.max", f"{max(xds_raw_vals):.3f}")

    MACRO_OUT.parent.mkdir(parents=True, exist_ok=True)
    MACRO_OUT.write_text("\n".join(mlines) + "\n")

    # 5. Auto-generate Table 1 (7 columns: K562 | RPE1 | HepG2 | Jurkat | GWPS | HEK* | HCT*)
    # Main Table 1 uses 100% template body size (ZERO \scriptsize/\fontsize/\arraystretch/\tabcolsep overrides)
    t1_datasets = [d for d in PRIMARY_TABLE_DATASETS if d in summary_by_ds]
    t1_rows_main = [
        ("Train mean", "train_mean", "null"),
        ("No-change ($p{=}0$)", "no_change", "null"),
        ("Train mean + shift", "train_mean_selfDO", "null"),
        ("Untyped GO KRR", "untyped_go_krr_selfDO", "single"),
        ("Cpx $|$ GO 2-blk", "cpx_vs_rest_2block_idf_selfDO", "single"),
        ("STRING v12 KRR", "string_v12_expdb_krr_selfDO", "single"),
        ("Reimpl. Zo-1 arm", "zo1_string_v12_op_selfDO", "single"),
        ("Rand 5-blk (MSE)", "rand_5blk_owl_mse_selfDO", "single"),
        ("OWL-RO (MSE)", "owl_ro_5blk_mse_selfDO", "single"),
        ("OWL-Orth", "owl_ro_5blk_dmorth_selfDO", "single"),
        ("PRESAGE K35", "KRR_PRESAGE_Knowledge_35_selfDO", "single"),
        ("PRESAGE F40", "KRR_PRESAGE_Full_40_selfDO", "multi"),
        ("F40 Tier-MKL", "KRR_PRESAGE_F40_TierMKL_selfDO", "multi"),
        ("Tier+CpxIDF", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "multi"),
        ("Tier+Cpx2", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "multi"),
        ("Tier+Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "multi"),
    ]
    t1_rows_full = [
        ("Train mean", "train_mean", "null"),
        ("No-change ($p{=}0$)", "no_change", "null"),
        ("Train mean + shift", "train_mean_selfDO", "null"),
        ("Shuffled (no shift)", "shuffled_ckg", "null"),
        ("LPM two-sided", "lpm_selftrained_exact", "single"),
        ("GO-Plus SVD-128$^{\\dagger}$", "go_lsa_svd_krr_selfDO", "single"),
        ("GenePert ridge", "genepert_ridge_selfDO", "single"),
        ("Untyped GO KRR", "untyped_go_krr_selfDO", "single"),
        ("Flat concat IDF$^{\\dagger}$", "flat_concat_idf_selfDO", "single"),
        ("Complex Portal IDF", "complex_only_idf_selfDO", "single"),
        ("Cpx $|$ GO 2-blk IDF", "cpx_vs_rest_2block_idf_selfDO", "single"),
        ("7-blk ontology IDF$^{\\dagger}$", "ckg_pert_idf_selfDO", "single"),
        ("STRING v12 KRR", "string_v12_expdb_krr_selfDO", "single"),
        ("Reimpl. Zo-1 arm", "zo1_string_v12_op_selfDO", "single"),
        ("Flat OWL-RO (MSE)", "flat_owl_ro_concat_mse_selfDO", "single"),
        ("Rand 5-blk (MSE)", "rand_5blk_owl_mse_selfDO", "single"),
        ("OWL-RO Eq-norm", "owl_ro_5blk_eqnorm_mse_selfDO", "single"),
        ("OWL-RO (MSE)", "owl_ro_5blk_mse_selfDO", "single"),
        ("Flat OWL-RO (DM)", "flat_owl_ro_concat_dmorth_selfDO", "single"),
        ("Rand 5-blk (DM)", "rand_5blk_owl_dmorth_selfDO", "single"),
        ("OWL-RO DM ($p{=}0$)", "owl_ro_5blk_dmorth_p0_selfDO", "single"),
        ("OWL-Orth", "owl_ro_5blk_dmorth_selfDO", "single"),
        ("PRESAGE K35", "KRR_PRESAGE_Knowledge_35_selfDO", "single"),
        ("PRESAGE F40", "KRR_PRESAGE_Full_40_selfDO", "multi"),
        ("F40 Tier-MKL", "KRR_PRESAGE_F40_TierMKL_selfDO", "multi"),
        ("Tier+CpxIDF", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "multi"),
        ("Tier+Cpx2", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", "multi"),
        ("Tier+DM (no Cpx)", "KRR_PRESAGE_F40_TierMKL_DMOrth_selfDO", "multi"),
        ("Tier+Cpx2 ($p{=}0$)", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_p0_selfDO", "multi"),
        ("Tier+Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "multi"),
        ("F40 + 7-blk$^{\\dagger}$", "KRR_PRESAGE_Full_40_plus_CKG_selfDO", "multi"),
        ("TxPert$^{\\ddagger\\dagger}$/PertAdapt$^{\\ddagger\\dagger}$", "__neural_slash__", "ref"),
        ("Cross-scr / +7-blk$^{\\dagger}$", "__cross__", "ref"),
    ]
    legacy_go2025_keys = {
        "go_lsa_svd_krr_selfDO",
        "flat_concat_idf_selfDO",
        "ckg_pert_idf_selfDO",
        "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
    }

    def write_master_table(
        sl_key: str,
        out_name: str,
        caption: str,
        label: str,
        rows_spec: List[Tuple[str, str, str]],
        metric_mode: str = "orth_and_sys",
        font_cmd: Optional[str] = None,
    ):
        best_p: Dict[Tuple[str, str], float] = {}
        best_s: Dict[Tuple[str, str], float] = {}
        for grp in ("single", "multi"):
            grp_keys = [mk for _, mk, g in rows_spec if g == grp and not mk.startswith("__")]
            for ds in t1_datasets:
                eff_keys = [mk for mk in grp_keys if not (ds.startswith("replogle_") and mk in legacy_go2025_keys)]
                if metric_mode in ("orth_only", "orth_and_sys"):
                    p_vals = [round(summary_by_ds[ds][mk][sl_key]["r_sys_orth"], 3) for mk in eff_keys if mk in summary_by_ds.get(ds, {}) and "r_sys_orth" in summary_by_ds[ds][mk].get(sl_key, {})]
                    s_vals = [round(summary_by_ds[ds][mk][sl_key]["r_sys"], 3) for mk in eff_keys if mk in summary_by_ds.get(ds, {}) and "r_sys" in summary_by_ds[ds][mk].get(sl_key, {})]
                else:
                    p_vals = [round(summary_by_ds[ds][mk][sl_key]["r_sys"], 3) for mk in eff_keys if mk in summary_by_ds.get(ds, {}) and "r_sys" in summary_by_ds[ds][mk].get(sl_key, {})]
                    s_vals = [round(summary_by_ds[ds][mk][sl_key]["top20_mse"], 3) for mk in eff_keys if mk in summary_by_ds.get(ds, {}) and "top20_mse" in summary_by_ds[ds][mk].get(sl_key, {})]
                if p_vals:
                    best_p[(grp, ds)] = max(p_vals)
                if s_vals:
                    best_s[(grp, ds)] = max(s_vals) if metric_mode in ("orth_only", "orth_and_sys") else min(s_vals)

        col_hdrs = []
        for ds in t1_datasets:
            cnt = summary_by_ds[ds]["_counts"]
            n_val = cnt["n_obs"] if (ds in PROSPECTIVE_DATASETS or sl_key != "untouched") else cnt["n_untouched"]
            n_s = f"({n_val:,})".replace(",", "{,}")
            d_lbl = (
                "HEK*" if ds == "orion_hek293t"
                else ("HCT*" if ds == "orion_hct116"
                else ("KOLF$^{\\mathrm{R}}$" if ds == "kolf21j_hipsc_strong" else DS_SHORT[ds]))
            )
            col_hdrs.append(f"\\ccell{{{d_lbl}}}{{{n_s}}}" if metric_mode == "orth_only" else f"{d_lbl} {n_s}")

        t1_env = "sidewaystable*" if out_name in ("gen_table1_master.tex", "gen_table1_mse.tex") else "table*"
        t1_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.8.0) — DO NOT EDIT BY HAND",
            f"\\begin{{{t1_env}}}[t]",
            f"\\caption{{{caption}\\label{{{label}}}}}",
            "\\centering",
        ]
        if font_cmd:
            t1_lines.append(font_cmd)
        t1_lines += [
            "\\begin{tabular}{@{}l" + "c" * len(t1_datasets) + "@{}}",
            "\\toprule",
            "Model & " + " & ".join(col_hdrs) + " \\\\",
            "\\midrule",
        ]
        mid_breaks = {"train_mean_selfDO", "shuffled_ckg", "owl_ro_5blk_dmorth_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO", "KRR_PRESAGE_Full_40_plus_CKG_selfDO"}
        pair_rows = {
            "__neural_slash__": ("TxPert_GO_untyped_selfDO", "PertAdapt_GO_untyped_selfDO"),
            "__cross__": ("track_b_other_only_selfDO", "track_b_other_plus_ckg_pert"),
        }
        for lbl, mkey, grp in rows_spec:
            if mkey in pair_rows:
                ka, kb = pair_rows[mkey]
                cells = []
                for ds in t1_datasets:
                    ma_d = summary_by_ds[ds].get(ka, {}).get(sl_key)
                    mb_d = summary_by_ds[ds].get(kb, {}).get(sl_key)
                    if ma_d and mb_d:
                        cells.append(f"{ma_d['r_sys']:.3f}/{mb_d['r_sys']:.3f}")
                    elif ma_d:
                        cells.append(f"{ma_d['r_sys']:.3f}/--")
                    else:
                        cells.append("--")
                t1_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
            else:
                cells = []
                for ds in t1_datasets:
                    md = summary_by_ds.get(ds, {}).get(mkey, {}).get(sl_key)
                    if not md:
                        cells.append("--")
                    elif metric_mode == "orth_only":
                        ro = md.get("r_sys_orth")
                        if ro is None:
                            cells.append("--")
                            continue
                        ro_s = f"{ro:.3f}"
                        can_bold = grp in ("single", "multi") and not (ds.startswith("replogle_") and mkey in legacy_go2025_keys)
                        if can_bold and round(ro, 3) >= best_p.get((grp, ds), 999.0) - 1e-9:
                            ro_s = f"\\textbf{{{ro_s}}}"
                        cells.append(ro_s)
                    elif metric_mode == "orth_and_sys":
                        ro = md.get("r_sys_orth")
                        rs = md.get("r_sys")
                        if ro is None and rs is not None:
                            cells.append(f"-- ({rs:.3f})")
                            continue
                        ro_s = f"{ro:.3f}"
                        rs_s = f"({rs:.3f})"
                        can_bold = grp in ("single", "multi") and not (ds.startswith("replogle_") and mkey in legacy_go2025_keys)
                        if can_bold:
                            if round(ro, 3) >= best_p.get((grp, ds), 999.0) - 1e-9:
                                ro_s = f"\\textbf{{{ro_s}}}"
                            if round(rs, 3) >= best_s.get((grp, ds), 999.0) - 1e-9:
                                rs_s = f"\\textbf{{{rs_s}}}"
                        cells.append(f"{ro_s} {rs_s}")
                    else:
                        rs = md.get("r_sys")
                        tm = md.get("top20_mse")
                        if rs is None or tm is None:
                            cells.append("--")
                            continue
                        rs_s = f"{rs:.3f}"
                        tm_s = f"({tm:.3f})"
                        can_bold = grp in ("single", "multi") and not (ds.startswith("replogle_") and mkey in legacy_go2025_keys)
                        if can_bold:
                            if round(rs, 3) >= best_p.get((grp, ds), 999.0) - 1e-9:
                                rs_s = f"\\textbf{{{rs_s}}}"
                            if round(tm, 3) <= best_s.get((grp, ds), -999.0) + 1e-9:
                                tm_s = f"\\textbf{{{tm_s}}}"
                        cells.append(f"{rs_s} {tm_s}")
                t1_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
            if mkey in mid_breaks:
                t1_lines.append("\\midrule")
        t1_lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{t1_env}}}"]
        (MACRO_OUT.parent / out_name).write_text("\n".join(t1_lines) + "\n")

    n_hek_str = f"{summary_by_ds['orion_hek293t']['_counts']['n_obs']:,}".replace(",", "{,}")
    n_hct_str = f"{summary_by_ds['orion_hct116']['_counts']['n_obs']:,}".replace(",", "{,}")
    n_kolf_str = f"{summary_by_ds['kolf21j_hipsc_strong']['_counts']['n_obs']:,}".replace(",", "{,}") if "kolf21j_hipsc_strong" in summary_by_ds else "1{,}642"
    n_act_str = f"{act_n_unt:,}".replace(",", "{,}")
    cap_t1 = (
        f"Mean-orthogonalized $r_{{\\mathrm{{sys}}}}^{{\\perp}}$ ($\\uparrow$) on non-dev active splits ($n{{=}}{n_act_str}$), "
        f"exploratory Orion holdouts (HEK* $n{{=}}{n_hek_str}$, HCT* $n{{=}}{n_hct_str}$), and the frozen strong-perturbation "
        f"KOLF2.1J hiPSC subset (KOLF$^{{\\mathrm{{R}}}}$ $n{{=}}{n_kolf_str}$ of 11{{,}}739 atlas genes, 5-fold CV). "
        f"Pre-June-2022 (Replogle) and pre-2024 (Nadig/Orion/KOLF$^{{\\mathrm{{R}}}}$) GO-Plus/GAF apply to OWL-RO and Complex/GO "
        f"blocks; PRESAGE tiers use pinned 2023--2025 releases including MSigDB GO v2023.2. Tier+Cpx2 adds blocks~1--2 (Complex Portal "
        f"and GO complex) to PRESAGE Tier-MKL. Rows below No-change use +shift and IDF. Full 33-row CV ($r_{{\\mathrm{{sys}}}}$, MSE) "
        f"and off-target-masked scores appear in Tables~S1--S2 and S8. Bold marks column best per tier (ties bolded)."
    )
    write_master_table("untouched", "gen_table1_untouched.tex", cap_t1, "tab:master", t1_rows_main, metric_mode="orth_only", font_cmd=None)
    write_master_table(
        "all",
        "gen_table1_master.tex",
        "Full cross-validation Perturb-seq benchmark ($r_{\\mathrm{sys}}^{\\perp}$ and standard $r_{\\mathrm{sys}}$) across all folds/seeds plus Orion HEK*/HCT* and frozen KOLF2.1J strong-perturbation subset (KOLF$^{\\mathrm{R}}$, 1{,}642 of 11{,}739 genes). Pre-June-2022 (Replogle) and pre-2024 (Nadig/Orion/KOLF$^{\\mathrm{R}}$) GO-Plus/GAF apply to OWL-RO and Complex/GO blocks; PRESAGE tiers use pinned 2023--2025 releases including GO v2023.2. $^{\\ddagger}$Local 3-seed pseudobulk neural plug-ins. $^{\\dagger}$Legacy 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF rows on Replogle (including neural plug-ins on Replogle); excluded from pre-June-2022 Replogle bolding.",
        "tab:master_full",
        t1_rows_full,
        metric_mode="orth_and_sys",
        font_cmd="\\scriptsize",
    )
    write_master_table(
        "untouched",
        "gen_table1_mse.tex",
        "Standard $r_{\\mathrm{sys}}$ and whole-profile top-20 control-delta MSE (parentheses) on the Table~1 splits across all 33 predictor rows ($^{\\ddagger}$local 3-seed pseudobulk neural plug-ins; $^{\\dagger}$legacy 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF rows on Replogle, including neural plug-ins, excluded from pre-June-2022 Replogle bolding; PRESAGE tiers use pinned 2023--2025 releases).",
        "tab:master_mse",
        t1_rows_full,
        metric_mode="sys_and_mse",
        font_cmd="\\scriptsize",
    )

    # 6. Auto-generate Main Table 2 (6 columns at 100% template body size) + Supplementary Table S3 & S4
    def sig_stars(p: float) -> str:
        if p < 0.001:
            return "$^{***}$"
        if p < 0.01:
            return "$^{**}$"
        if p < 0.05:
            return "$^{*}$"
        return ""

    def short_num(x: float) -> str:
        if abs(x) < 0.0005:
            return ".000"
        s = f"{x:+.3f}"
        return s.replace("+0.", "+.").replace("-0.", "-.")

    def short_ci_num(x: float) -> str:
        s = f"{x:.3f}"
        if s == "-0.000":
            s = "0.000"
        return s.replace("-0.", "-.").lstrip("0") if s.startswith("0.") else s.replace("-0.", "-.")

    def short_seed(x: float) -> str:
        s = f"{x:+.2f}"
        return s.replace("+0.", "+.").replace("-0.", "-.")

    neural_ckeys = {
        "H4a_TxPert_CKGDO_vs_GODO_rsys",
        "H4f_PRESAGE_F40_CKGDO_vs_DO_rsys",
        "H4i_PertAdapt_CKGDO_vs_GODO_rsys",
    }

    t2_rows_main = [
        ("OWL-RO vs Rand 5", "O_OWL5MSE_vs_Rand5MSE"),
        ("OWL-RO vs Eq-norm", "O_OWL5MSE_vs_EqNormMSE"),
        ("OWL-RO vs 2-blk", "O_OWL5MSE_vs_2blkIDF"),
        ("OWL-RO vs STRING", "O_OWL5MSE_vs_STRv12KRR"),
        ("OWL-Orth vs -RO", "O_OWLOrth_vs_OWL5MSE"),
        ("OWL-Orth vs -RO (retr)", "O_OWLOrth_vs_OWL5MSE_retr"),
        ("OWL-Orth vs -RO (MSE)", "O_OWLOrth_vs_OWL5MSE_mse"),
        ("OWL-Orth vs STRING", "O_OWLOrth_vs_STRv12KRR"),
        ("Tier+Cpx2-O vs Tier", "O_TierMKL_OWLOrth_vs_TierMKL"),
        ("Tier+Cpx2-O vs +Cpx2", "O_TierMKL_OWLOrth_vs_TierMKLCpxOWLMSE"),
        ("Tier+Cpx2-O vs STRING", "O_TierMKL_OWLOrth_vs_STRv12KRR"),
    ]
    t2_rows_supp = [
        ("2-blk vs Untyped GO", "O_2blkIDF_vs_UntypedGO"),
        ("2-blk vs Flat IDF$^{\\dagger}$", "O_2blkIDF_vs_FlatIDF"),
        ("OWL-RO vs Flat (MSE)", "O_OWL5MSE_vs_FlatOWLMSE"),
        ("OWL-RO vs Rand5 (MSE)", "O_OWL5MSE_vs_Rand5MSE"),
        ("OWL-RO vs Eq-norm", "O_OWL5MSE_vs_EqNormMSE"),
        ("OWL-RO vs 2-blk (MSE)", "O_OWL5MSE_vs_2blkIDF"),
        ("OWL-RO vs STRING", "O_OWL5MSE_vs_STRv12KRR"),
        ("OWL-Orth vs Flat (DM)", "O_OWLOrth_vs_FlatOWLDM"),
        ("OWL-Orth vs Rand5 (DM)", "O_OWLOrth_vs_Rand5DM"),
        ("OWL-Orth vs $p{=}0$", "O_OWLOrth_vs_OWLOrthP0"),
        ("OWL ($p{=}0$) vs MSE", "O_OWLOrthP0_vs_OWL5MSE"),
        ("OWL-Orth vs -RO (MSE)", "O_OWLOrth_vs_OWL5MSE"),
        ("OWL-Orth vs -RO (retr)", "O_OWLOrth_vs_OWL5MSE_retr"),
        ("OWL-Orth vs -RO (MSE$\\downarrow$)", "O_OWLOrth_vs_OWL5MSE_mse"),
        ("OWL-Orth vs 2-blk", "O_OWLOrth_vs_2blkIDF"),
        ("OWL-Orth vs No-Bridge", "O_OWLOrth_vs_NoBridgeDM"),
        ("OWL-Orth vs STRING", "O_OWLOrth_vs_STRv12KRR"),
        ("OWL-Orth vs Zo-1", "O_OWLOrth_vs_Zo1"),
        ("OWL-Orth vs F40 (all)", "O_OWLOrth_vs_F40"),
        ("\\quad $\\ge$2 cpx mates", "O_OWLOrth_vs_F40_hasCPX"),
        ("\\quad $<$2 cpx mates", "O_OWLOrth_vs_F40_noCPX"),
        ("Tier+CpxIDF vs Tier", "O_TierMKLCpxIDF_vs_TierMKL"),
        ("Tier+Cpx2 vs Tier (MSE)", "O_TierMKL_CpxOWLMSE_vs_TierMKL"),
        ("Tier+Cpx2 vs +CpxIDF", "O_TierMKL_CpxOWLMSE_vs_TierMKLCpxIDF"),
        ("Tier+Cpx2 ($p{=}0$) vs MSE", "O_TierMKL_OWLOrthP0_vs_MSE"),
        ("Tier+Cpx2-O vs Tier", "O_TierMKL_OWLOrth_vs_TierMKL"),
        ("Tier+Cpx2-O vs +Cpx2", "O_TierMKL_OWLOrth_vs_TierMKLCpxOWLMSE"),
        ("Tier+Cpx2-O vs +CpxIDF", "O_TierMKL_OWLOrth_vs_TierMKLCpxIDF"),
        ("Tier+Cpx2-O vs $p{=}0$", "O_TierMKL_OWLOrth_vs_P0"),
        ("Tier+Cpx2-O vs STRING", "O_TierMKL_OWLOrth_vs_STRv12KRR"),
        ("Tier+Cpx2-O vs Zo-1", "O_TierMKL_OWLOrth_vs_Zo1"),
        ("TxPert$^{\\ddagger\\dagger}$ 7-blk vs GO", "H4a_TxPert_CKGDO_vs_GODO_rsys"),
        ("GATPool$^{\\ddagger\\dagger}$ F40+7-blk", "H4f_PRESAGE_F40_CKGDO_vs_DO_rsys"),
        ("PertAdapt$^{\\ddagger\\dagger}$ 7-blk vs GO", "H4i_PertAdapt_CKGDO_vs_GODO_rsys"),
    ]
    t2_breaks = {"O_OWLOrth_vs_STRv12KRR", "O_OWLOrth_vs_F40_noCPX", "O_TierMKL_OWLOrth_vs_Zo1"}
    t2_datasets_main = [d for d in MAIN_DATASETS + ["orion_hct116", "kolf21j_hipsc_strong"] if d in summary_by_ds]
    t2_datasets_all = [d for d in ALL_DATASETS if d in summary_by_ds]

    hek_min_p = min(orion_p1_p8_holm.values()) if orion_p1_p8_holm else 1.0
    cap_t2 = (
        f"Ablations and network comparisons (+shift): paired $\\Delta r_{{\\mathrm{{sys}}}}^{{\\perp}}$ "
        f"(plus tie-corrected retrieval `(retr)' and top-20 MSE `(MSE$\\downarrow$)', negative favors first model) with "
        f"asymmetric 95\\% cluster-bootstrap bounds $[\\mathrm{{lo}},\\mathrm{{hi}}]$ (5{{,}}000 draws; leading zeros omitted) "
        f"across exploratory non-dev splits, exploratory HCT*, and the frozen KOLF2.1J strong-perturbation subset KOLF$^{{\\mathrm{{R}}}}$ "
        f"(date-restricted GO-Plus/GAF applies to OWL-RO and Complex/GO blocks; PRESAGE tiers use pinned 2023--2025 releases). "
        f"Stars ($^{{*}}p{{<}}0.05$, $^{{**}}p{{<}}0.01$, $^{{***}}p{{<}}0.001$; 10{{,}}000 sign-flips): exploratory row-wise "
        f"Holm on active screens; exploratory HCT* unstarred; on KOLF$^{{\\mathrm{{R}}}}$, stars mark only the five "
        f"frozen primary contrasts K1--K5 on $r_{{\\mathrm{{sys}}}}^{{\\perp}}$ (within-screen Holm $p_{{\\mathrm{{Holm}}}}{{=}}0.0005$; "
        f"MSE, retrieval, and KS1--KS6 in Table~S7c). Tier+Cpx2-O denotes Tier+Cpx2-Orth (blocks~1--2 + DM-OrthMKL). "
        f"GWPS OOD, HEK* (P1--P8 $p_{{\\mathrm{{Holm}}}}{{\\ge}}{hek_min_p:.2f}$), $p{{=}}0$, full CV, and neural plug-ins appear in Tables~S3--S4 and S7--S8."
    )

    for sl_name, csrc, out_tex, cap, lbl, rspec, dlist, font_cmd in [
        ("untouched", contrasts_unt, "gen_table2_ablations.tex", cap_t2, "tab:contrasts", t2_rows_main, t2_datasets_main, None),
        (
            "untouched",
            contrasts_unt,
            "gen_table2_supp.tex",
            "Extended exploratory ablations across all eight screens (plus GWPS OOD), complex-mate stratification, STRING v12 KRR, reimplemented Zo-1, retrieval/MSE trade-offs, and three-seed local pseudobulk neural plug-ins ($^{\\ddagger}$, per-seed $\\Delta r_{\\mathrm{sys}}$ $s_0/s_1/s_2$; $^{\\dagger}$same-epoch 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF on Replogle). Format as in Table~2.",
            "tab:supp_ablations",
            t2_rows_supp,
            t2_datasets_all,
            "\\scriptsize",
        ),
        (
            "all",
            contrasts_all,
            "gen_table2_fullcv.tex",
            "Full cross-validation paired $\\Delta r_{\\mathrm{sys}}^{\\perp}$ contrasts (plus retrieval/MSE rows) with asymmetric 95\\% cluster-bootstrap intervals across all eight screens (plus GWPS OOD; $^{\\dagger}$same-epoch 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF on Replogle; $^{\\ddagger}$three-seed local neural plug-ins). Format as in Table~2.",
            "tab:contrasts_fullcv",
            t2_rows_supp,
            t2_datasets_all,
            "\\scriptsize",
        ),
    ]:
        hdr_cols = [
            (
                "HEK*" if d == "orion_hek293t"
                else ("HCT*" if d == "orion_hct116"
                else ("KOLF$^{\\mathrm{R}}$" if d == "kolf21j_hipsc_strong"
                else ("OOD" if d == "replogle_k562_gwps_cpx_ood" else DS_SHORT[d])))
            )
            for d in dlist
        ]
        is_supp_sw = out_tex in ("gen_table2_supp.tex", "gen_table2_fullcv.tex")
        t2_env = "sidewaystable*" if is_supp_sw else "table*"
        # Split wide 32-row rotated supplementary tables into two non-clipping pages (Standalone vs Multi-source+Neural)
        if is_supp_sw:
            split_idx = next((i + 1 for i, (_rl, ck) in enumerate(rspec) if ck == "O_OWLOrth_vs_STRv12KRR"), len(rspec) // 2)
            chunks = [
                (rspec[:split_idx], f"{cap} (Part~1: standalone ontology controls and STRING v12 KRR.)", lbl, False),
                (rspec[split_idx:], f"{cap} (Part~2, continued: reimplemented Zo-1, F40 complex-mate stratification, multi-source Tier-MKL, and local neural plug-ins.)", None, True),
            ]
        else:
            chunks = [(rspec, cap, lbl, False)]

        t2_lines = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.6.1) — DO NOT EDIT BY HAND",
        ]
        for chunk_rows, chunk_cap, chunk_lbl, is_cont in chunks:
            t2_lines.append(f"\\begin{{{t2_env}}}[t]")
            if is_cont:
                t2_lines.append("\\addtocounter{table}{-1}")
            lbl_tex = f"\\label{{{chunk_lbl}}}" if chunk_lbl else ""
            t2_lines += [
                f"\\caption{{{chunk_cap}{lbl_tex}}}",
                "\\centering",
            ]
            if font_cmd:
                t2_lines.append(font_cmd)
            t2_hdr0 = "Contrast"
            t2_lines += [
                "\\begin{tabular}{@{}l" + "c" * len(dlist) + "@{}}",
                "\\toprule",
                f"{t2_hdr0} & " + " & ".join(hdr_cols) + " \\\\",
                "\\midrule",
            ]
            for ridx, (rlbl, ckey) in enumerate(chunk_rows):
                per_ds = csrc.get(ckey, {}).get("per_dataset", {})
                per_ds_all = contrasts_all.get(ckey, {}).get("per_dataset", {})
                cells = []
                for ds in dlist:
                    r = per_ds_all.get(ds) if (sl_name == "untouched" and ds == "replogle_k562_gwps_cpx_ood") else per_ds.get(ds)
                    if r is None:
                        cells.append("--")
                    elif ckey in neural_ckeys and r.get("seed_deltas"):
                        cells.append("/".join(short_seed(x) for x in r["seed_deltas"]))
                    else:
                        if ds in ("orion_hek293t", "orion_hct116"):
                            st = ""
                        elif ds == "kolf21j_hipsc_strong":
                            st = sig_stars(r["p_holm_kolf_registered"]) if "p_holm_kolf_registered" in r else ""
                        else:
                            st = sig_stars(r["p_holm"])
                        ci_txt = f"[{short_ci_num(r['ci_lo'])},{short_ci_num(r['ci_hi'])}]"
                        cells.append(f"\\ccell{{{short_num(r['delta'])}{st}}}{{{ci_txt}}}")
                t2_lines.append(f"{rlbl} & " + " & ".join(cells) + " \\\\")
                if ckey in t2_breaks and ridx < len(chunk_rows) - 1:
                    t2_lines.append("\\midrule")
            t2_lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{t2_env}}}"]
        (MACRO_OUT.parent / out_tex).write_text("\n".join(t2_lines) + "\n")

    # 7. Auto-generate Table 3: Upstream Neural Validations (100% template body size, ZERO \scriptsize)
    has_pie_comp = bool(pie_comp_data and pie_comp_data.get("single_screen_3seed_and_4k"))
    t3_cap = (
        "Matched 85\\% train-only upstream neural validations (excluding 15\\% validation splits from kernel fitting, "
        "$\\mu_{\\mathrm{tr}}$, and +shift; pre-June-2022 GO-Plus/GAF on Replogle applies to OWL-RO and Complex/GO blocks; "
        "PRESAGE tiers use pinned 2023--2025 releases). "
        "(a)~Single-screen retrained \\texttt{ArcInstitute/PIE} (79.1M params, 3 seeds 42--44 mean$\\pm$SD and 3-seed ensemble at 2{,}000 steps "
        "plus seed~42 at 4{,}000 steps \\texttt{best\\_auprc} and stronger \\texttt{last} checkpoint; +shift; raw cluster sign-flip $^{***}p{<}0.001$; "
        "official released \\texttt{wdataset}/\\texttt{xdataset} checkpoints and zero-target-line cross-screen kernels in Table~S9). "
        "(b)~Unmodified \\texttt{Genentech/PRESAGE} (3-seed mean, seed~1; K562 623/272, RPE1 880/384; $^{***}p{<}0.001$)."
    ) if has_pie_comp else (
        "Matched 85\\% train-only upstream neural parity (excluding each neural model's 15\\% validation split from "
        "kernel fitting, $\\mu_{\\mathrm{tr}}$, and +shift; pre-June-2022 GO-Plus/GAF on Replogle, pre-2024 on Nadig). "
        "(a)~Single-screen retrained \\texttt{ArcInstitute/PIE} (79.1M params, 1 seed, 2{,}000 steps, no cross-context pretraining; "
        "4-screen Holm $^{***}p{<}0.001$). (b)~Unmodified \\texttt{Genentech/PRESAGE} (3-seed mean, seed~1; K562 623/272, "
        "RPE1 880/384; raw cluster sign-flip $^{***}p{<}0.001$)."
    )
    t3_lines = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.8.0) — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        f"\\caption{{{t3_cap}\\label{{tab:upstream}}}}",
        "\\centering",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "\\multicolumn{5}{@{}l}{\\textbf{(a) Matched 85\\% train-only single-screen retrained \\texttt{ArcInstitute/PIE}: $r_{\\mathrm{sys}}^{\\perp}$ ($r_{\\mathrm{sys}}$)}} \\\\",
        "\\midrule",
    ]
    ctxs = ("k562", "rpe1", "hepg2", "jurkat")
    if has_pie_comp:
        ss_d = pie_comp_data["single_screen_3seed_and_4k"]
        hdr_pie = [
            f"{lbl} ({ss_d[c]['n_train_kernel']}/{ss_d[c]['n_test']})"
            for c, lbl in (("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat"))
        ]
        t3_lines.append("Model (train / test) & " + " & ".join(hdr_pie) + " \\\\")
        t3_lines.append("\\midrule")
        s3_cells = []
        for c in ctxs:
            s3m = ss_d[c].get("seed3_mean_sd", {}).get("PIE_3seed_selfDO", {})
            if "r_sys_orth" in s3m:
                s3_cells.append(f"{s3m['r_sys_orth']['mean']:.3f}$\\pm${s3m['r_sys_orth']['sd']:.3f} ({s3m['r_sys']['mean']:.3f})")
            else:
                s3_cells.append("--")
        t3_lines.append("PIE 3-seed (+shift) & " + " & ".join(s3_cells) + " \\\\")
        pie_rows_c = [
            ("PIE 3-seed ens (+shift)", "PIE_3seed_ens_selfDO", "m"),
            ("PIE 4k best (+shift)", "PIE_4k_best_selfDO", "m"),
            ("PIE 4k last (+shift)", "PIE_4k_last_selfDO", "m"),
            ("OWL-RO (MSE)", "owl_ro_5blk_mse_selfDO", "m"),
            ("OWL-Orth", "owl_ro_5blk_dmorth_selfDO", "m"),
            ("Tier+CpxIDF (MSE)", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "m"),
            ("Tier+Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "m"),
        ]
        all_cmp_keys = [mk for _, mk, _ in pie_rows_c]
        best_pie_o = {c: max(round(ss_d[c]["summary"][mk]["all"]["r_sys_orth"], 3) for mk in all_cmp_keys if mk in ss_d[c]["summary"]) for c in ctxs}
        best_pie_s = {c: max(round(ss_d[c]["summary"][mk]["all"]["r_sys"], 3) for mk in all_cmp_keys if mk in ss_d[c]["summary"]) for c in ctxs}
        for lbl, mk, g in pie_rows_c:
            cells = []
            for c in ctxs:
                m = ss_d[c]["summary"].get(mk, {}).get("all")
                if not m:
                    cells.append("--")
                    continue
                ro, rs = f"{m['r_sys_orth']:.3f}", f"({m['r_sys']:.3f})"
                if round(m["r_sys_orth"], 3) >= best_pie_o[c] - 1e-9:
                    ro = f"\\textbf{{{ro}}}"
                if round(m["r_sys"], 3) >= best_pie_s[c] - 1e-9:
                    rs = f"\\textbf{{{rs}}}"
                cells.append(f"{ro} {rs}")
            t3_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        t3_lines.append("\\midrule")
        for clbl, ck in (
            ("$\\Delta$ Tier+Cpx2-O vs PIE ens", "TierOWLOrth_vs_PIE_3seed_ens"),
            ("$\\Delta$ Tier+Cpx2-O vs PIE 4k last", "TierOWLOrth_vs_PIE_4k_last"),
        ):
            cells = []
            for c in ctxs:
                cr = ss_d[c]["contrasts"].get(ck)
                if not cr:
                    cells.append("--")
                else:
                    st = sig_stars(cr["p_raw"])
                    cells.append(f"\\ccell{{{short_num(cr['delta'])}{st}}}{{[{short_ci_num(cr['ci_lo'])},{short_ci_num(cr['ci_hi'])}]}}")
            t3_lines.append(f"{clbl} & " + " & ".join(cells) + " \\\\")
    elif pie_data and "contexts" in pie_data:
        hdr_pie = [
            f"{lbl} ({pie_data['contexts'][c]['n_train_val']}/{pie_data['contexts'][c]['n_test']})"
            for c, lbl in (("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat"))
        ]
        t3_lines.append("Model (train-only / test) & " + " & ".join(hdr_pie) + " \\\\")
        t3_lines.append("\\midrule")
        pie_rows = [
            ("Retrained PIE (+shift)", "PIE_official_retrained_selfDO", "m"),
            ("OWL-RO 5-block (MSE)", "owl_ro_5blk_mse_selfDO", "m"),
            ("OWL-Orth (OWL-RO + DM)", "owl_ro_5blk_dmorth_selfDO", "m"),
            ("Tier-MKL + CpxIDF (MSE)", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "m"),
            ("Tier-MKL + OWL-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "m"),
        ]
        best_pie_o = {c: max(round(pie_data["contexts"][c]["summary"][mk]["all"]["r_sys_orth"], 3) for _, mk, g in pie_rows if g == "m" and mk in pie_data["contexts"][c]["summary"]) for c in ctxs}
        best_pie_s = {c: max(round(pie_data["contexts"][c]["summary"][mk]["all"]["r_sys"], 3) for _, mk, g in pie_rows if g == "m" and mk in pie_data["contexts"][c]["summary"]) for c in ctxs}
        for lbl, mk, g in pie_rows:
            cells = []
            for c in ctxs:
                m = pie_data["contexts"][c]["summary"].get(mk, {}).get("all")
                if not m:
                    cells.append("--")
                    continue
                ro = f"{m['r_sys_orth']:.3f}"
                rs = f"({m['r_sys']:.3f})"
                if g == "m":
                    if round(m["r_sys_orth"], 3) >= best_pie_o[c] - 1e-9:
                        ro = f"\\textbf{{{ro}}}"
                    if round(m["r_sys"], 3) >= best_pie_s[c] - 1e-9:
                        rs = f"\\textbf{{{rs}}}"
                cells.append(f"{ro} {rs}")
            t3_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        t3_lines.append("\\midrule")
        for clbl, ck in (
            ("$\\Delta$ OWL-Orth vs PIE", "CKGOrth_vs_PIE_orth"),
            ("$\\Delta$ Tier+OWL-Orth vs PIE", "TierMKL_CKGOrth_vs_PIE_orth"),
            ("$\\Delta$ Tier+OWL-Orth vs +CpxIDF", "TierMKL_CKGOrth_vs_TierMKLCpxIDF_orth"),
        ):
            cells = []
            for c in ctxs:
                cr = pie_data["contexts"][c]["contrasts"].get(ck)
                if not cr:
                    cells.append("--")
                else:
                    st = sig_stars(cr["p_holm"])
                    cells.append(f"\\ccell{{{short_num(cr['delta'])}{st}}}{{[{short_num(cr['ci_lo'])},{short_num(cr['ci_hi'])}]}}")
            t3_lines.append(f"{clbl} & " + " & ".join(cells) + " \\\\")

    presage_panel_lbl = "(b)"
    t3_lines += [
        "\\midrule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{{presage_panel_lbl} Matched 85\\% train-only unmodified \\texttt{{Genentech/PRESAGE}} parity (3-seed mean, seed~1, +shift)}}}} \\\\",
        "\\midrule",
        "Predictor (train / test) & K562 $r_{\\mathrm{sys}}^{\\perp}$ ($r_{\\mathrm{sys}}$) & K562 MSE & RPE1 $r_{\\mathrm{sys}}^{\\perp}$ ($r_{\\mathrm{sys}}$) & RPE1 MSE \\\\",
        "\\midrule",
    ]
    t3b_specs = [
        ("Official PRESAGE K35", "Official_PRESAGE_K35", "m"),
        ("Official PRESAGE F40", "Official_PRESAGE_F40", "m"),
        ("Official PRESAGE F40+Cpx", "Official_PRESAGE_F40_plus_Cpx", "m"),
        ("OWL-RO 5-block (MSE)", "owl_ro_5blk_mse_selfDO", "m"),
        ("OWL-Orth (OWL-RO + DM)", "owl_ro_5blk_dmorth_selfDO", "m"),
        ("Tier-MKL + CpxIDF (MSE)", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", "m"),
        ("Tier-MKL + Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", "m"),
    ]
    pt_ds = presage_tronly_data.get("datasets", {})
    t3b_rows = []
    for lbl, ka, grp in t3b_specs:
        rv = []
        for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
            md = pt_ds.get(ds, {}).get("summary", {}).get(ka)
            rv.append((md["r_sys_orth"], md["r_sys"], md["top20_mse"]) if md else None)
        t3b_rows.append((lbl, grp, rv))
    best_3b_o = [max((round(r[di][0], 3) for _, g, r in t3b_rows if g == "m" and r[di]), default=999.0) for di in range(2)]
    best_3b_s = [max((round(r[di][1], 3) for _, g, r in t3b_rows if g == "m" and r[di]), default=999.0) for di in range(2)]
    best_3b_m = [min((round(r[di][2], 3) for _, g, r in t3b_rows if g == "m" and r[di]), default=-999.0) for di in range(2)]
    for lbl, grp, rv in t3b_rows:
        cells = []
        for di in range(2):
            v = rv[di]
            if v is None:
                cells.extend(["--", "--"])
            else:
                ro, rs, tm = v
                ro_s = f"\\textbf{{{ro:.3f}}}" if (grp == "m" and round(ro, 3) >= best_3b_o[di] - 1e-9) else f"{ro:.3f}"
                rs_s = f"\\textbf{{({rs:.3f})}}" if (grp == "m" and round(rs, 3) >= best_3b_s[di] - 1e-9) else f"({rs:.3f})"
                tm_s = f"\\textbf{{{tm:.3f}}}" if (grp == "m" and round(tm, 3) <= best_3b_m[di] + 1e-9) else f"{tm:.3f}"
                cells.extend([f"{ro_s} {rs_s}", tm_s])
        t3_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
    if pt_ds:
        t3_lines.append("\\midrule")
        for clbl, ck_o, ck_m in (
            ("$\\Delta$ OWL-Orth vs Off. F40", "OWLOrth_vs_OffF40_orth", "OWLOrth_vs_OffF40_mse"),
            ("$\\Delta$ Tier+Cpx2-O vs Off. F40", "TierMKL_OWLOrth_vs_OffF40_orth", "TierMKL_OWLOrth_vs_OffF40_mse"),
        ):
            cells = []
            for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
                co = pt_ds.get(ds, {}).get("contrasts", {}).get(ck_o)
                cm = pt_ds.get(ds, {}).get("contrasts", {}).get(ck_m)
                if co:
                    st = sig_stars(co["p_raw"])
                    cells.append(f"\\ccell{{{short_num(co['delta'])}{st}}}{{[{short_num(co['ci_lo'])},{short_num(co['ci_hi'])}]}}")
                else:
                    cells.append("--")
                cells.append(f"{cm['delta']:+.3f}" if cm else "--")
            t3_lines.append(f"{clbl} & " + " & ".join(cells) + " \\\\")
    t3_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (MACRO_OUT.parent / "gen_table3_upstream.tex").write_text("\n".join(t3_lines) + "\n")

    # 8. Supplementary Table S5: HCT116 parallel-axis vs orthogonal diagnostic & constant off-axis control (R6.3, R6.9)
    hct_diag_models = [
        ("No-change ($p = 0$)", "no_change"),
        ("Constant off-axis control", "const_off_axis"),
        ("Untyped GO KRR (+shift)", "untyped_go_krr_selfDO"),
        ("Complex $|$ GO 2-blk IDF", "cpx_vs_rest_2block_idf_selfDO"),
        ("OWL-RO 5-block (MSE)", "owl_ro_5blk_mse_selfDO"),
        ("OWL-Orth (OWL-RO + DM)", "owl_ro_5blk_dmorth_selfDO"),
        ("PRESAGE KRR K35 (+shift)", "KRR_PRESAGE_Knowledge_35_selfDO"),
        ("PRESAGE KRR F40 (+shift)", "KRR_PRESAGE_Full_40_selfDO"),
        ("PRESAGE F40 Tier-MKL", "KRR_PRESAGE_F40_TierMKL_selfDO"),
        ("Tier-MKL + CpxIDF (MSE)", "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"),
        ("Tier-MKL + Cpx2 (MSE)", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO"),
        ("Tier-MKL + Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"),
        ("PRESAGE KRR F40 + 7-blk", "KRR_PRESAGE_Full_40_plus_CKG_selfDO"),
    ]
    hct_scr_m = endpoint_audit.get("screens", {}).get("orion_hct116", {}).get("models", {})
    ts5 = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.7.0) — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        "\\caption{HCT116 ($n{=}8{,}987$) mean-axis projection diagnostics, whole-profile skill, constant off-axis control, and tie-corrected retrieval (chance score $0.500$ for no-change). $\\mathrm{mean}(\\hat{a}_i)$ measures average projection along unit centered training mean $\\hat{u}$ (negative indicates shrinkage toward zero); $\\mathrm{corr}(\\hat{a}_i, a_i)$ measures target-dependent agreement along $\\hat{u}$.\\label{tab:supp_hct_diag}}",
        "\\centering",
        "\\scriptsize",
        "\\begin{tabular}{@{}lccccccc@{}}",
        "\\toprule",
        "Model & $r_{\\mathrm{sys}}^{\\perp}$ & $r_{\\mathrm{sys}}$ & $r_{\\Delta}$ & Top-20 MSE & Retrieval & $\\mathrm{mean}(\\hat{a}_i)$ & $\\mathrm{corr}(\\hat{a}_i, a_i)$ \\\\",
        "\\midrule",
    ]
    for lbl, mk in hct_diag_models:
        md = hct_scr_m.get(mk, {}).get("full_all")
        if not md:
            continue
        ts5.append(
            f"{lbl} & {md['r_sys_orth']:.3f} & {md['r_sys']:.3f} & {md.get('r_delta', 0.0):.3f} & "
            f"{md['top20_mse']:.4f} & {md.get('retrieval', 0.5):.3f} & "
            f"{fmt_signed(md.get('mean_a_hat', 0.0))} & {fmt_signed(md.get('corr_a_hat_a_obs', 0.0))} \\\\"
        )
    ts5 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (MACRO_OUT.parent / "gen_tableS5_hct_diag.tex").write_text("\n".join(ts5) + "\n")

    # 9. Supplementary Table S6: HCT116 top-15 and bottom-5 complexes (>= 5 subunits)
    pc_hct = endpoint_audit.get("per_complex", {}).get("orion_hct116", {})
    ts6 = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.7.0) — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        "\\caption{Per-complex HCT116 recovery across assemblies with $\\ge 5$ tested subunits: top-15 and bottom-5 complexes ordered by $\\Delta r_{\\mathrm{sys}}^{\\perp}$ (\\texttt{Tier-MKL+CpxIDF} minus \\texttt{Tier-MKL}), alongside tie-corrected retrieval and top-20 DE sign accuracy.\\label{tab:supp_hct_cpx}}",
        "\\centering",
        "\\scriptsize",
        "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{7.0cm}ccccc@{}}",
        "\\toprule",
        "Complex ID & Recommended Name & $n$ & Tier $r_{\\mathrm{sys}}^{\\perp}$ & +CpxIDF $r_{\\mathrm{sys}}^{\\perp}$ & $\\Delta r_{\\mathrm{sys}}^{\\perp}$ & Retrieval / Sign \\\\",
        "\\midrule",
    ]
    def _tex_esc(s: str) -> str:
        return s.replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")
    top_rows = pc_hct.get("top20_by_tierCpxIDF_orth", [])[:15]
    bot_rows = pc_hct.get("bottom5_by_tierCpxIDF_orth", [])
    for idx_grp, grp_rows in enumerate((top_rows, bot_rows)):
        if idx_grp == 1 and grp_rows:
            ts6.append("\\midrule")
        for r in grp_rows:
            cid = _tex_esc(r["complex_id"].replace("CPX:", ""))
            nm = _tex_esc(r["name"])
            mt = r.get("models", {}).get("KRR_PRESAGE_F40_TierMKL_selfDO", {})
            mc = r.get("models", {}).get("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", {})
            t_o = mt.get("r_sys_orth", 0.0)
            c_o = mc.get("r_sys_orth", 0.0)
            d_o = r.get("delta_tierCpxIDF_vs_tier_orth", 0.0)
            rb, rc = mt.get("retrieval", 0.5), mc.get("retrieval", 0.5)
            sb, sc = mt.get("top20_sign_acc", 0.5), mc.get("top20_sign_acc", 0.5)
            ts6.append(
                f"{cid} & {nm} & {r['n_subunits_tested']} & {t_o:.3f} & {c_o:.3f} & {d_o:+.3f} & "
                f"{rb:.2f}$\\to${rc:.2f} / {sb*100:.0f}\\%$\\to${sc*100:.0f}\\% \\\\"
            )
    ts6 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (MACRO_OUT.parent / "gen_tableS6_hct_complexes.tex").write_text("\n".join(ts6) + "\n")

    # 10. Supplementary Table S7: Complete Registered Prospective Holdout Contracts (HEK293T P1-P8, S; HCT116 H1-H8, S1-S5)
    c_hek = json.loads((PKG_DIR / "PROSPECTIVE_ORION_CONTRACT.json").read_text())
    c_hct = json.loads((PKG_DIR / "PROSPECTIVE_HCT116_CONTRACT.json").read_text())
    inv_hek_p = {v: k for k, v in orion_p1_p8_map.items()}
    inv_hek_s = {v: k for k, v in orion_sec_map.items()}
    ts7 = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.8.0) — DO NOT EDIT BY HAND",
        "\\begin{table*}[t]",
        "\\caption{Complete frozen prospective holdout contrasts on X-Atlas/Orion HEK293T ($n{=}4{,}297$, P1--P8 primary and P8b/P9/P10 secondary; tag \\texttt{v1.2.0-pre-orion}) and HCT116 ($n{=}8{,}987$, H1--H8 primary and S1--S5 secondary; tag \\texttt{v1.3.0-pre-hct116}). Primary frozen endpoint is $r_{\\mathrm{sys}}$; HCT116 also lists post-hoc $r_{\\mathrm{sys}}^{\\perp}$ audit.\\label{tab:supp_registered}}",
        "\\centering",
        "\\scriptsize",
        "\\begin{tabular}{@{}lp{7.6cm}ccccc@{}}",
        "\\toprule",
        "ID & Registered contrast (verbatim from frozen contract) & $n$ (cl.) & $\\Delta r_{\\mathrm{sys}}$ [95\\% CI] & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & $\\Delta r_{\\mathrm{sys}}^{\\perp}$ \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textbf{(a) Registered HEK293T holdout (\\texttt{PROSPECTIVE\\_ORION\\_CONTRACT.json}, 4{,}297 perturbations)}} \\\\",
        "\\midrule",
    ]
    for fam_key, inv_map in (("primary_contrasts", inv_hek_p), ("secondary_contrasts", inv_hek_s)):
        if fam_key == "secondary_contrasts":
            ts7.append("\\midrule")
        for item in c_hek.get(fam_key, []):
            cid = item["id"]
            ckey = inv_map.get(cid)
            r = contrasts_unt.get(ckey, {}).get("per_dataset", {}).get("orion_hek293t") if ckey else None
            desc = _tex_esc(item["description"]).replace("<=", "$\\le$").replace(">=", "$\\ge$").replace(" | ", " $|$ ")
            if not r:
                ts7.append(f"{cid} & {desc} & -- & -- & -- & -- & -- \\\\")
                continue
            ci_s = f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]"
            n_str = f"{r['n_obs']:,} ({r['n_clusters']:,})".replace(",", "{,}")
            p_raw_s = "$<10^{-4}$" if r["p_raw"] < 1e-4 else fmt_p(r["p_raw"])
            p_holm_s = "$<10^{-4}$" if r["p_holm"] < 1e-4 else fmt_p(r["p_holm"])
            ts7.append(
                f"{cid} & {desc} & {n_str} & {r['delta']:+.3f}\\,{ci_s} & "
                f"{p_raw_s} & {p_holm_s} & -- \\\\"
            )
    ts7 += [
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textbf{(b) Registered HCT116 holdout (\\texttt{PROSPECTIVE\\_HCT116\\_CONTRACT.json}, 8{,}987 perturbations)}} \\\\",
        "\\midrule",
    ]
    for fam_key, ea_fam in (("primary_contrasts", "primary"), ("secondary_contrasts", "secondary")):
        if fam_key == "secondary_contrasts":
            ts7.append("\\midrule")
        for item in c_hct.get(fam_key, []):
            cid = item["id"]
            r = hct_by_id.get(cid)
            desc = _tex_esc(item["description"]).replace("<=", "$\\le$").replace(">=", "$\\ge$").replace(" | ", " $|$ ")
            ro_d = ea_hct.get(ea_fam, {}).get(cid, {}).get("registered_r_sys_orth")
            ro_s = f"{ro_d['delta']:+.3f}" if ro_d else "--"
            if not r:
                ts7.append(f"{cid} & {desc} & -- & -- & -- & -- & {ro_s} \\\\")
                continue
            ci_s = f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]"
            n_str = f"{r['n_obs']:,} ({r['n_clusters']:,})".replace(",", "{,}")
            p_raw_s = "$<10^{-4}$" if r["p_raw"] < 1e-4 else fmt_p(r["p_raw"])
            p_holm_s = "$<10^{-4}$" if r["p_holm"] < 1e-4 else fmt_p(r["p_holm"])
            ts7.append(
                f"{cid} & {desc} & {n_str} & {r['delta']:+.3f}\\,{ci_s} & "
                f"{p_raw_s} & {p_holm_s} & {ro_s} \\\\"
            )
    ts7 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    if kolf_data:
        c_kolf = json.loads((PKG_DIR / "PROSPECTIVE_KOLF_CONTRACT.json").read_text())
        ts7 += [
            "",
            "\\begin{sidewaystable*}[t]",
            "\\addtocounter{table}{-1}",
            "\\caption{Complete frozen holdout contrasts (Part~2, continued): KOLF2.1J human hiPSC strong-perturbation subset ($n{=}1{,}642$ of 11{,}739 atlas targets, 1{,}303 clusters; frozen in public tag \\texttt{v1.7.0-pre-kolf} prior to download on the day of the run; primary endpoint $r_{\\mathrm{sys}}^{\\perp}$; 5 primary contrasts K1--K5 with within-screen Holm--Bonferroni correction plus 6 secondary contrasts KS1--KS6, off-target-masked $\\Delta r_{\\mathrm{sys}}^{\\perp}$, top-20 MSE $\\Delta$ [negative favors model A], and tie-corrected retrieval $\\Delta$).}",
            "\\centering",
            "\\scriptsize",
            "\\begin{tabular}{@{}lp{7.6cm}ccccccc@{}}",
            "\\toprule",
            "ID & Frozen contrast (verbatim from contract) & $n$ (cl.) & $\\Delta r_{\\mathrm{sys}}^{\\perp}$ [95\\% CI] & $p_{\\mathrm{raw}}$ & $p_{\\mathrm{Holm}}$ & Off-tgt $\\Delta$ & MSE $\\Delta$ ($p$) & Retr $\\Delta$ ($p$) \\\\",
            "\\midrule",
            "\\multicolumn{9}{@{}l}{\\textbf{(c) Frozen KOLF2.1J hiPSC strong-perturbation subset (\\texttt{PROSPECTIVE\\_KOLF\\_CONTRACT.json}, 1{,}642 of 11{,}739 genes)}} \\\\",
            "\\midrule",
        ]
        for fam_key in ("primary_contrasts", "secondary_contrasts"):
            if fam_key == "secondary_contrasts":
                ts7.append("\\midrule")
            for item in c_kolf.get(fam_key, []):
                cid = item["id"]
                r = kolf_by_id.get(cid)
                desc = _tex_esc(item["description"]).replace("<=", "$\\le$").replace(">=", "$\\ge$").replace(" | ", " $|$ ")
                if not r:
                    ts7.append(f"{cid} & {desc} & -- & -- & -- & -- & -- & -- & -- \\\\")
                    continue
                ci_s = f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]"
                n_str = f"{r['n_obs']:,} ({r['n_clusters']:,})".replace(",", "{,}")
                p_raw_s = "$<10^{-4}$" if r["p_raw"] < 1e-4 else fmt_p(r["p_raw"])
                p_holm_s = "$<10^{-4}$" if r["p_holm"] < 1e-4 else fmt_p(r["p_holm"])
                off_s = f"{r['offtarget_delta']:+.3f}" if "offtarget_delta" in r else "--"
                em_m = kolf_extra_metrics.get(cid, {}).get("top20_mse")
                em_r = kolf_extra_metrics.get(cid, {}).get("retrieval")
                def _fmt_p_cell(pv: float) -> str:
                    return "$<10^{-4}$" if pv < 1e-4 else fmt_p(pv)
                mse_s = f"{fmt_signed(em_m['delta'], 4)} ({_fmt_p_cell(em_m['p_raw'])})" if em_m else "--"
                ret_s = f"{fmt_signed(em_r['delta'], 3)} ({_fmt_p_cell(em_r['p_raw'])})" if em_r else "--"
                ts7.append(
                    f"{cid} & {desc} & {n_str} & {r['delta']:+.3f}\\,{ci_s} & "
                    f"{p_raw_s} & {p_holm_s} & {off_s} & {mse_s} & {ret_s} \\\\"
                )
        ts7 += ["\\bottomrule", "\\end{tabular}", "\\end{sidewaystable*}"]
    (MACRO_OUT.parent / "gen_tableS7_registered.tex").write_text("\n".join(ts7) + "\n")

    # 11. Supplementary Table S8: Targeted audits (off-target for all Table 1 models, asserted go-basic, 20-seed Rand 5-blk, GWPS OOD overlap)
    oa = r7_audit_data.get("ontarget_audit", {}) if r7_audit_data else {}
    s8_ds = [d for d in PRIMARY_TABLE_DATASETS if d in oa]
    s8_hdrs = [
        ("HEK*" if d == "orion_hek293t" else ("HCT*" if d == "orion_hct116" else ("KOLF$^{\\mathrm{R}}$" if d == "kolf21j_hipsc_strong" else DS_SHORT[d])))
        for d in s8_ds
    ]
    ts8 = [
        "% Auto-generated by scripts/compile_confirmatory_results.py (v1.8.0) — DO NOT EDIT BY HAND",
        "\\begin{sidewaystable*}[t]",
        "\\caption{Targeted methodological audits (Part~1). (a)~On-target readout share and off-target-masked $r_{\\mathrm{sys}}^{\\perp}$ (excluding each perturbed target's own readout coordinate whenever present in the top-1{,}000 readouts) for every Table~1 model on non-dev active splits, Orion holdouts, and the frozen KOLF2.1J strong-perturbation subset. (b)~Asserted-only \\texttt{go-basic} vs ELK \\texttt{GO-Plus} 5-block ablation and 20-seed block-size-matched randomized 5-block null distributions (non-dev K562--GWPS; full 5-fold CV for GWPS OOD, HCT*, and KOLF$^{\\mathrm{R}}$; mean $\\pm$ SD and OWL-RO win count out of 20 seeds on $r_{\\mathrm{sys}}^{\\perp}$, tie-corrected retrieval, and top-20 MSE).\\label{tab:supp_r7_audits}}",
        "\\centering",
        "\\scriptsize",
        "\\begin{tabular}{@{}l" + "c" * len(s8_ds) + "@{}}",
        "\\toprule",
        f"\\multicolumn{{{1 + len(s8_ds)}}}{{@{{}}l}}{{\\textbf{{(a) Off-target-masked $r_{{\\mathrm{{sys}}}}^{{\\perp}}$ for all Table~1 models (non-dev active / full Orion \\& KOLF$^{{\\mathrm{{R}}}}$)}}}} \\\\",
        "\\midrule",
        "Model & " + " & ".join(s8_hdrs) + " \\\\",
        "\\midrule",
    ]
    in_ro_cells = []
    for ds in s8_ds:
        v = oa[ds]
        n_ro, n_u = int(v["n_in_readout_untouched"]), int(v["n_untouched"])
        in_ro_cells.append(f"{n_ro}/{n_u} ({100.0*n_ro/max(n_u,1):.0f}\\%)")
    ts8.append("Target in top-1k & " + " & ".join(in_ro_cells) + " \\\\")
    ts8.append("\\midrule")
    for lbl, mk, _grp in t1_rows_main:
        cells = []
        for ds in s8_ds:
            dm = oa[ds].get("models", {}).get(mk, {}).get("untouched", {})
            if "r_sys_orth_offtarget" in dm:
                cells.append(f"{dm['r_sys_orth_offtarget']:.3f}")
            else:
                cells.append("--")
        ts8.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
        if mk in ("train_mean_selfDO", "KRR_PRESAGE_Knowledge_35_selfDO"):
            ts8.append("\\midrule")
    ts8 += [
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\medskip",
        "",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "\\multicolumn{6}{@{}l}{\\textbf{(b) Asserted \\texttt{go-basic} vs ELK \\texttt{GO-Plus} and 20-seed randomized 5-block nulls (non-dev K562--GWPS; full CV OOD/HCT*/KOLF$^{\\mathrm{R}}$)}} \\\\",
        "\\midrule",
        "Screen & Asserted & ELK ($\\Delta$) & Rand $r_{\\mathrm{sys}}^{\\perp}$ (win) & Retr OWL/Rand (win) & MSE OWL/Rand (win) \\\\",
        "\\midrule",
    ]
    for ds in MAIN_DATASETS + ["replogle_k562_gwps_cpx_ood", "orion_hct116", "kolf21j_hipsc_strong"]:
        if ds not in r7_rand5_data:
            continue
        rd = r7_rand5_data[ds]
        sl_k = "summary_all" if ds in ("replogle_k562_gwps_cpx_ood", "orion_hct116", "kolf21j_hipsc_strong") else "summary_untouched"
        sd = rd.get(sl_k, {})
        mo, mr, mm = sd.get("r_sys_orth"), sd.get("retrieval"), sd.get("top20_mse")
        if not (mo and mr and mm):
            continue
        d_lbl = (
            "GWPS OOD" if ds == "replogle_k562_gwps_cpx_ood"
            else ("HCT*" if ds == "orion_hct116"
            else ("KOLF$^{\\mathrm{R}}$" if ds == "kolf21j_hipsc_strong" else DS_SHORT[ds]))
        )
        ab_s = f"{mo['asserted_go_basic']:.3f}" if mo.get("asserted_go_basic") is not None else "--"
        ed_s = fmt_signed(mo['owl_ro'] - mo['asserted_go_basic']) if mo.get("asserted_go_basic") is not None else "--"
        ts8.append(
            f"{d_lbl} & {ab_s} & {mo['owl_ro']:.3f} ({ed_s}) & "
            f"{mo['rand_mean']:.3f}$\\pm${mo['rand_sd']:.3f} ({mo['n_seeds_beaten']}/{mo['n_seeds']}) & "
            f"{mr['owl_ro']:.3f}/{mr['rand_mean']:.3f} ({mr['n_seeds_beaten']}/{mr['n_seeds']}) & "
            f"{mm['owl_ro']:.3f}/{mm['rand_mean']:.3f} ({mm['n_seeds_beaten']}/{mm['n_seeds']}) \\\\"
        )
    ts8 += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{sidewaystable*}",
        "",
        "\\begin{table*}[t]",
        "\\addtocounter{table}{-1}",
        "\\caption{Targeted methodological audits (Part~2, continued): Complex-Portal component-disjoint GWPS stratification by training overlap in direct \\texttt{GO:0032991} protein-containing complex annotations and OWL block-2 features ($n{=}3{,}646$, full 5-fold CV, pre-June-2022 GO-Plus/GAF).}",
        "\\centering",
        "\\scriptsize",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "\\multicolumn{7}{@{}l}{\\textbf{(c) Complex-Portal component-disjoint GWPS overlap audit ($n{=}3{,}646$, full 5-fold CV, $r_{\\mathrm{sys}}^{\\perp}$)}} \\\\",
        "\\midrule",
        "Stratum & $n$ & 2-blk IDF & OWL-RO & OWL-Orth & STRING KRR & $\\Delta$ OWL-Orth vs 2-blk ($p$) \\\\",
        "\\midrule",
    ]
    ood_a = r7_audit_data.get("gwps_ood_overlap_audit", {}) if r7_audit_data else {}
    ood_rows = [
        ("All GWPS OOD perturbations", "all"),
        ("In Complex Portal (held-out complexes)", "in_cp_all"),
        ("\\quad Shared direct \\texttt{GO:0032991} with train", "in_cp_shared_direct_go_cpx"),
        ("\\quad Zero shared direct \\texttt{GO:0032991}", "in_cp_zero_direct_go_cpx"),
        ("\\quad Zero shared OWL blk-2 ($w{\\ge}0.7$)", "in_cp_zero_blk2_ge07"),
        ("\\quad Zero shared OWL blk-2 (any depth)", "in_cp_zero_blk2_any"),
        ("Outside Complex Portal", "out_cp"),
    ]
    for rlbl, sk in ood_rows:
        st_d = ood_a.get("strata", {}).get(sk)
        if not st_d:
            continue
        mm = st_d["means_r_sys_orth"]
        c2 = st_d["contrasts"]["OWLOrth_vs_2blkIDF"]
        n_s = f"{int(st_d['n']):,}".replace(",", "{,}")
        ts8.append(
            f"{rlbl} & {n_s} & {mm['cpx_vs_rest_2block_idf_selfDO']:.3f} & {mm['owl_ro_5blk_mse_selfDO']:.3f} & "
            f"{mm['owl_ro_5blk_dmorth_selfDO']:.3f} & {mm['string_v12_expdb_krr_selfDO']:.3f} & "
            f"{c2['delta']:+.3f} ({fmt_p(c2['p_raw'])}) \\\\"
        )
    ts8 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (MACRO_OUT.parent / "gen_tableS8_r7_audits.tex").write_text("\n".join(ts8) + "\n")

    # 12. Supplementary Table S9: Comprehensive ArcInstitute/PIE audit (3-seed, 4k convergence, official wdataset & xdataset)
    if has_pie_comp:
        ss_d = pie_comp_data["single_screen_3seed_and_4k"]
        wds_d = pie_comp_data.get("official_wdataset_unseen_ctx_pert", {})
        xds_d = pie_comp_data.get("official_xdataset_test_unseen", {})
        xov_d = pie_comp_data.get("official_xdataset_single_screen_overlap", {})
        ts9 = [
            "% Auto-generated by scripts/compile_confirmatory_results.py (v1.8.0) — DO NOT EDIT BY HAND",
            "\\begin{sidewaystable*}[t]",
            "\\caption{Comprehensive \\texttt{ArcInstitute/PIE} audit across single-screen multi-seed / step-budget stability and official released Arc Institute multi-context and cross-dataset checkpoints (scored on identical PIE preprocessed $\\Delta_p$ top-1{,}000 readouts; pre-June-2022 Replogle and pre-2024 Nadig GO-Plus/GAF for OWL-RO/Complex blocks; PRESAGE tiers use pinned 2023--2025 releases). (a)~Single-screen 85\\% train-only splits: No-change ($r_{\\mathrm{sys}}^{\\perp}$ / $r_{\\mathrm{sys}}$), seeds 42--44 at 2{,}000 steps (with \\texttt{best\\_auprc} peak step), 3-seed ensemble, and 4{,}000-step check (\\texttt{best\\_auprc} and stronger \\texttt{last} checkpoint; showing $r_{\\mathrm{sys}}^{\\perp}$ / off-target-masked $r_{\\mathrm{sys}}^{\\perp}$). (b)~Official released \\texttt{PIE\\_replogle\\_wdataset} checkpoints (trained on the other 3 cell lines; zero target-line exposure) on canonical \\texttt{unseen\\_ctx\\_pert} splits (430/470/386/461) vs strictly like-for-like zero-target-line cross-screen kernels (trained solely on the same other-3-lines \\texttt{train.json}) and in-context single-screen kernels. (c)~Official released \\texttt{PIE\\_replogle\\_xdataset} checkpoint (trained on Tahoe+Jiang+ARC VCC~25+Orion; zero Replogle labels) on canonical \\texttt{test\\_unseen} (741/856/763/813) and its zero-leakage intersection with our single-screen test splits.\\label{tab:supp_pie_comp}}",
            "\\centering",
            "\\scriptsize",
            "\\begin{tabular}{@{}lcccc@{}}",
            "\\toprule",
            "\\multicolumn{5}{@{}l}{\\textbf{(a) Single-screen 85\\% train-only PIE 3-seed stability \\& 4{,}000-step check: $r_{\\mathrm{sys}}^{\\perp}$ / off-target $r_{\\mathrm{sys}}^{\\perp}$ (+shift; No-change shows $r_{\\mathrm{sys}}^{\\perp}$ / $r_{\\mathrm{sys}}$)}} \\\\",
            "\\midrule",
            "Model / run & K562 (472/196) & RPE1 (639/301) & HepG2 (853/250) & Jurkat (973/294) \\\\",
            "\\midrule",
        ]
        def _fmt_orth_off(src: dict, ctx: str, mk: str) -> str:
            m = src.get(ctx, {}).get("summary", {}).get(mk, {}).get("all")
            if not m:
                return "--"
            return f"{m['r_sys_orth']:.3f} / {m['r_sys_orth_offtarget']:.3f}"

        nc_cells = []
        for c in ctxs:
            m_nc = ss_d.get(c, {}).get("summary", {}).get("no_change", {}).get("all")
            nc_cells.append(f"{m_nc['r_sys_orth']:.3f} / {m_nc['r_sys']:.3f}" if m_nc else "--")
        ts9.append("No-change ($p{=}0$, $r_{\\mathrm{sys}}^{\\perp}$ / $r_{\\mathrm{sys}}$) & " + " & ".join(nc_cells) + " \\\\")
        ts9.append("\\midrule")
        for lbl_r, mk_r, step_tag in (
            ("PIE seed 42 (2k, best\\_auprc)", "PIE_s42_selfDO", "s42"),
            ("PIE seed 43 (2k, best\\_auprc)", "PIE_s43_selfDO", "s43"),
            ("PIE seed 44 (2k, best\\_auprc)", "PIE_s44_selfDO", "s44"),
            ("PIE 3-seed ensemble (2k)", "PIE_3seed_ens_selfDO", None),
            ("PIE seed 42 (4k, best\\_auprc)", "PIE_4k_best_selfDO", "4k"),
            ("PIE seed 42 (4k, last)", "PIE_4k_last_selfDO", None),
            ("Train mean + shift", "train_mean_selfDO", None),
            ("STRING v12 KRR", "string_v12_expdb_krr_selfDO", None),
            ("OWL-RO (MSE)", "owl_ro_5blk_mse_selfDO", None),
            ("Tier-MKL + Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", None),
        ):
            cells = []
            for c in ctxs:
                val_s = _fmt_orth_off(ss_d, c, mk_r)
                if step_tag:
                    st_info = ss_d.get(c, {}).get("ckpt_steps", {}).get(f"{c}_{step_tag}")
                    if st_info and st_info.get("global_step", -1) >= 0:
                        val_s += f" (s{st_info['global_step']})"
                cells.append(val_s)
            ts9.append(f"{lbl_r} & " + " & ".join(cells) + " \\\\")
            if mk_r in ("PIE_4k_last_selfDO",):
                ts9.append("\\midrule")
        ts9 += [
            "\\midrule",
            "\\multicolumn{5}{@{}l}{\\textbf{(b) Official \\texttt{PIE\\_replogle\\_wdataset} vs like-for-like zero-target-line cross-screen kernels \\& in-context kernels on \\texttt{unseen\\_ctx\\_pert}: $r_{\\mathrm{sys}}^{\\perp}$ / off-target}} \\\\",
            "\\midrule",
            "Model & K562 (430) & RPE1 (470) & HepG2 (386) & Jurkat (461) \\\\",
            "\\midrule",
        ]
        for lbl_w, mk_w in (
            ("Official PIE wdataset (raw, 3 other lines)", "PIE_official_wdataset_raw"),
            ("Official PIE wdataset (+target shift)", "PIE_official_wdataset_selfDO"),
            ("Cross-screen STRING v12 KRR (raw, 3 other lines)", "xctx_string_v12_krr_raw"),
            ("Cross-screen OWL-RO (raw, 3 other lines)", "xctx_owl_ro_mse_raw"),
            ("Cross-screen Tier+CpxIDF (raw, 3 other lines)", "xctx_tier_cpxidf_raw"),
            ("Cross-screen Tier+Cpx2-Orth (raw, 3 other lines)", "xctx_tier_cpxowl_dmorth_raw"),
            ("Cross-screen Tier+Cpx2-Orth (+other-lines shift)", "xctx_tier_cpxowl_dmorth_xshift"),
            ("In-context Train mean + shift (disjoint target line)", "train_mean_selfDO"),
            ("In-context Tier+Cpx2-Orth (disjoint target line)", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"),
        ):
            ts9.append(f"{lbl_w} & " + " & ".join(_fmt_orth_off(wds_d, c, mk_w) for c in ctxs) + " \\\\")
        ts9 += [
            "\\midrule",
            "\\multicolumn{5}{@{}l}{\\textbf{(c) Official released \\texttt{PIE\\_replogle\\_xdataset} (Tahoe+Jiang+ARC VCC~25+Orion) vs in-context single-screen kernels on \\texttt{test\\_unseen}: $r_{\\mathrm{sys}}^{\\perp}$ / off-target}} \\\\",
            "\\midrule",
            "Model & K562 (741) & RPE1 (856) & HepG2 (763) & Jurkat (813) \\\\",
            "\\midrule",
        ]
        for lbl_x, mk_x in (
            ("Official PIE xdataset (raw)", "PIE_official_xdataset_raw"),
            ("Official PIE xdataset (+shift)", "PIE_official_xdataset_selfDO"),
            ("In-context Train mean + shift (disjoint target line)", "train_mean_selfDO"),
            ("In-context STRING v12 KRR (disjoint target line)", "string_v12_expdb_krr_selfDO"),
            ("In-context OWL-RO (MSE, disjoint target line)", "owl_ro_5blk_mse_selfDO"),
            ("In-context Tier+Cpx2-Orth (disjoint target line)", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"),
        ):
            ts9.append(f"{lbl_x} & " + " & ".join(_fmt_orth_off(xds_d, c, mk_x) for c in ctxs) + " \\\\")
        if xov_d:
            ts9.append("\\midrule")
            ov_hdr = [f"{lbl} ({xov_d[c]['n_test']})" if c in xov_d else f"{lbl} (--)" for c, lbl in (("k562", "K562"), ("rpe1", "RPE1"), ("hepg2", "HepG2"), ("jurkat", "Jurkat"))]
            ts9.append("Overlap with 85\\% single-screen test & " + " & ".join(ov_hdr) + " \\\\")
            for lbl_o, mk_o in (
                ("\\quad Official PIE xdataset (raw)", "PIE_official_xdataset_raw"),
                ("\\quad Single-screen PIE 3-seed ens. (+shift)", "PIE_3seed_ens_selfDO"),
                ("\\quad Single-screen Tier+Cpx2-Orth", "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"),
            ):
                ts9.append(f"{lbl_o} & " + " & ".join(_fmt_orth_off(xov_d, c, mk_o) for c in ctxs) + " \\\\")
        ts9 += ["\\bottomrule", "\\end{tabular}", "\\end{sidewaystable*}"]
        (MACRO_OUT.parent / "gen_tableS9_pie_comprehensive.tex").write_text("\n".join(ts9) + "\n")

    print(
        f"Wrote {CONF_DIR / 'master_confirmatory_stats.json'}, {CONF_DIR / 'MASTER_CONFIRMATORY_REPORT.md'}, "
        f"{MACRO_OUT}, gen_table1_untouched.tex, gen_table1_master.tex, gen_table1_mse.tex, "
        f"gen_table2_ablations.tex, gen_table2_supp.tex, gen_table2_fullcv.tex, gen_table3_upstream.tex, "
        f"gen_tableS5_hct_diag.tex, gen_tableS6_hct_complexes.tex, gen_tableS7_registered.tex, "
        f"gen_tableS8_r7_audits.tex" + (", and gen_tableS9_pie_comprehensive.tex" if has_pie_comp else "")
    )


if __name__ == "__main__":
    main()
