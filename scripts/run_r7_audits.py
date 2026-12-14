"""Round 7 targeted audits (R7.2 on-target shift floor & off-target-masked r_sys_orth across
all 8 screens; R7.7 GWPS CPX-OOD zero-GO-complex-overlap stratum analysis).

Reads existing saved prediction archives (*_predictions.npz) and screen folds without
overwriting any prior confirmatory or registered files. Writes:
  - results/confirmatory/r7_ontarget_audit_<dataset>_per_pert.npz  (all 8 screens)
  - results/confirmatory/r7_ontarget_and_ood_audit.json
"""
from __future__ import annotations

import argparse
import json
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
    mean_orth_pearson_rows,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    pearson_rows,
    retrieval_score,
    top_k_de_mse,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    compute_complex_component_ids,
    krr_fit_predict,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import OntologyCKG
from scripts.run_fusion_controls import load_dataset_and_ckg
from scripts.run_hct116_prospective import load_orion_hct116
from scripts.run_orion_prospective import load_orion_hek293t
from scripts.run_zo1_single_screen import (
    build_string_v12_cosine_kernel,
    load_string_v12_expdb,
    zo1_single_screen_fit_predict,
)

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

AUDIT_MODELS = [
    "train_mean",
    "train_mean_selfDO",
    "no_change",
    "go_lsa_svd_krr_selfDO",
    "untyped_go_krr_selfDO",
    "cpx_vs_rest_2block_idf_selfDO",
    "string_v12_expdb_krr_selfDO",
    "zo1_string_v12_op_selfDO",
    "rand_5blk_owl_mse_selfDO",
    "owl_ro_5blk_mse_selfDO",
    "owl_ro_5blk_dmorth_selfDO",
    "KRR_PRESAGE_Knowledge_35_selfDO",
    "KRR_PRESAGE_Full_40_selfDO",
    "KRR_PRESAGE_F40_TierMKL_selfDO",
    "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO",
    "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO",
    "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO",
    "KRR_PRESAGE_Full_40_plus_CKG_selfDO",
]


def mean_orth_pearson_rows_masked(
    pred_delta: np.ndarray,
    obs_delta: np.ndarray,
    train_mean_delta: np.ndarray,
    self_col_idx: np.ndarray,
) -> np.ndarray:
    """Compute r_sys_orth per perturbation while masking each target's own readout coordinate
    whenever self_col_idx[i] >= 0 (pure off-target / trans transcriptional evaluation)."""
    n, m = obs_delta.shape
    out = np.zeros(n, dtype=np.float64)
    p = np.asarray(pred_delta, dtype=np.float64)
    o = np.asarray(obs_delta, dtype=np.float64)
    mu = np.asarray(train_mean_delta, dtype=np.float64)
    for i in range(n):
        c = int(self_col_idx[i])
        if c >= 0:
            keep = np.ones(m, dtype=bool)
            keep[c] = False
            pi, oi, mui = p[i, keep], o[i, keep], mu[i, keep]
        else:
            pi, oi, mui = p[i], o[i], mu[i]
        mc = mui - mui.mean()
        mn = float(np.linalg.norm(mc))
        rp = pi - mui
        ro = oi - mui
        rpc = rp - rp.mean()
        roc = ro - ro.mean()
        if mn > 1e-12:
            u = mc / mn
            rpc = rpc - float(rpc @ u) * u
            roc = roc - float(roc @ u) * u
        np_ = float(np.linalg.norm(rpc))
        no_ = float(np.linalg.norm(roc))
        if np_ > 1e-12 and no_ > 1e-12:
            out[i] = float((rpc @ roc) / (np_ * no_))
    return out


def compute_fold_retrieval(pred_delta: np.ndarray, obs_delta: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(fold_ids), dtype=np.float64)
    for fid in np.unique(fold_ids):
        m = fold_ids == fid
        out[m] = retrieval_score(pred_delta[m], obs_delta[m])
    return out


def load_fold_specs(ds: str, orion_dir: Path, pre2022: bool = False):
    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    if ds in ("orion_hek293t", "orion_hct116"):
        if ds == "orion_hek293t":
            pert_genes, readout_top, _Df, D_top, _ = load_orion_hek293t(orion_dir)
        else:
            pert_genes, readout_top, _Df, D_top, _ = load_orion_hct116(orion_dir)
        ckg = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True)
        rng = np.random.default_rng(20261212)
        perm = rng.permutation(len(pert_genes))
        fold_bins = [np.sort(c) for c in np.array_split(perm, 5)]
        specs = []
        for fi in range(5):
            te_i = fold_bins[fi]
            tr_i = np.setdiff1d(np.arange(len(pert_genes)), te_i)
            specs.append({
                "fold_i": fi,
                "train_genes": [pert_genes[i] for i in tr_i],
                "eval_genes": [pert_genes[i] for i in te_i],
                "top_readouts": list(readout_top),
                "D_train_top": D_top[tr_i],
                "D_eval_top": D_top[te_i],
                "untouched": True,
            })
        return specs, ckg
    if ds == "replogle_k562_gwps_cpx_ood":
        if pre2022:
            ckg = OntologyCKG.load(PATHS.go_plus_2022, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20220531", include_ldefs=True)
        else:
            ckg = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True)
        folds = load_replogle_gwps_cpx_ood_folds(ckg, strong_only=True, allow_test=True, seed=20261208)
    else:
        folds, ckg = load_dataset_and_ckg(ds)
        if pre2022 and ds.startswith("replogle_"):
            ckg = OntologyCKG.load(PATHS.go_plus_2022, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20220531", include_ldefs=True)
    specs = []
    for fi, fl in enumerate(folds):
        specs.append({
            "fold_i": fi,
            "train_genes": list(fl.train_genes),
            "eval_genes": list(fl.eval_genes),
            "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
            "D_train_top": fl.D_train_top,
            "D_eval_top": fl.D_eval_top,
            "untouched": (fi == 0),
        })
    return specs, ckg


def load_saved_preds(ds: str, genes: List[str], pre2022: bool = False) -> Dict[str, np.ndarray]:
    preds: Dict[str, np.ndarray] = {}
    cand_files = []
    if pre2022 and ds.startswith("replogle_"):
        cand_files.append((CONF_DIR / f"ckg_owl_dmorth_pre2022_{ds}_predictions.npz", "genes"))
    cand_files.extend([
        (CONF_DIR / f"ckg_owl_dmorth_{ds}_predictions.npz", "genes"),
        (CONF_DIR / f"ckg_idf_core_{ds}_predictions.npz", "genes"),
    ])
    if ds == "orion_hct116":
        cand_files.append((CONF_DIR / "orion_prospective_hct116_predictions.npz", "eval_genes"))
    elif ds == "orion_hek293t":
        cand_files.append((CONF_DIR / "orion_prospective_hek293t_predictions.npz", "eval_genes"))
    else:
        cand_files.extend([
            (CONF_DIR / f"ckg_confirmatory_{ds}_predictions.npz", "genes"),
            (CONF_DIR / f"ckg_supp_controls_{ds}_predictions.npz", "eval_genes"),
            (CONF_DIR / f"presage_krr_confirmatory_{ds}_predictions.npz", "genes"),
        ])
    for path, gkey in cand_files:
        if not path.exists():
            continue
        z = np.load(path, allow_pickle=True)
        gk = gkey if gkey in z.files else ("genes" if "genes" in z.files else "eval_genes")
        g2 = [str(g) for g in z[gk].tolist()]
        if g2 != genes:
            continue
        for k in z.files:
            if k.startswith("pred__"):
                mn = k[6:]
                if mn not in preds:
                    preds[mn] = z[k].astype(np.float64)
            elif k.endswith("__pred"):
                mn = k[:-6]
                if mn not in preds:
                    preds[mn] = z[k].astype(np.float64)
    return preds


def run_ood_overlap_audit(specs, ckg: OntologyCKG, pre2022: bool = False) -> Dict:
    """R7.7: Stratify GWPS CPX-OOD held-out Complex Portal members by shared GO:0032991 and block-2 features."""
    all_u = sorted({g for sp in specs for g in (sp["train_genes"] + sp["eval_genes"])})
    blks_owl = ckg.extract_owl_ro_blocks(all_u)
    owl_cpx_classes = ckg.owl_protein_complex_classes()

    # Load per-pert metrics for key models on GWPS OOD
    owl_stem = "ckg_owl_dmorth_pre2022_replogle_k562_gwps_cpx_ood" if pre2022 else "ckg_owl_dmorth_replogle_k562_gwps_cpx_ood"
    z_owl = np.load(CONF_DIR / f"{owl_stem}_per_pert.npz", allow_pickle=True)
    z_idf = z_owl if (pre2022 and "untyped_go_krr_selfDO__r_sys_orth" in z_owl.files) else np.load(CONF_DIR / "ckg_idf_core_replogle_k562_gwps_cpx_ood_per_pert.npz", allow_pickle=True)
    z_zo1 = np.load(CONF_DIR / "zo1_single_screen_replogle_k562_gwps_cpx_ood_per_pert.npz", allow_pickle=True)
    z_r7 = np.load(CONF_DIR / "r7_ontarget_audit_replogle_k562_gwps_cpx_ood_per_pert.npz", allow_pickle=True)

    genes_all: List[str] = []
    in_cp_list: List[bool] = []
    shared_direct_go_cpx: List[bool] = []
    shared_blk2_ge07: List[bool] = []
    shared_blk2_any: List[bool] = []

    for sp in specs:
        tr_g = sp["train_genes"]
        te_g = sp["eval_genes"]
        tr_direct_cpx = set()
        tr_blk2_ge07 = set()
        tr_blk2_any = set()
        # Apply same train df filter [2, 250] to block 2 to check exact retained features
        df_blk2: Dict[str, int] = {}
        for g in tr_g:
            for term in ckg.gene_go_direct.get(g, ()):
                if term in owl_cpx_classes:
                    tr_direct_cpx.add(term)
            for fk, w in blks_owl["owl_go_cpx_bridged"].get(g, {}).items():
                if w > 0:
                    df_blk2[fk] = df_blk2.get(fk, 0) + 1
        retained_blk2 = {fk for fk, c in df_blk2.items() if 2 <= c <= 250}
        for g in tr_g:
            for fk, w in blks_owl["owl_go_cpx_bridged"].get(g, {}).items():
                if fk in retained_blk2:
                    tr_blk2_any.add(fk)
                    if w >= 0.7:
                        tr_blk2_ge07.add(fk)

        for g in te_g:
            genes_all.append(g)
            in_cp_list.append(g in ckg.gene_complexes)
            g_direct = {t for t in ckg.gene_go_direct.get(g, ()) if t in owl_cpx_classes}
            shared_direct_go_cpx.append(bool(g_direct & tr_direct_cpx))
            g_blk2 = blks_owl["owl_go_cpx_bridged"].get(g, {})
            g_b2_07 = {fk for fk, w in g_blk2.items() if fk in retained_blk2 and w >= 0.7}
            g_b2_any = {fk for fk, w in g_blk2.items() if fk in retained_blk2 and w > 0}
            shared_blk2_ge07.append(bool(g_b2_07 & tr_blk2_ge07))
            shared_blk2_any.append(bool(g_b2_any & tr_blk2_any))

    assert genes_all == [str(g) for g in z_owl["genes"].tolist()], "GWPS OOD gene alignment mismatch"
    in_cp = np.array(in_cp_list, dtype=bool)
    sh_dir = np.array(shared_direct_go_cpx, dtype=bool)
    sh_07 = np.array(shared_blk2_ge07, dtype=bool)
    sh_any = np.array(shared_blk2_any, dtype=bool)
    clusters = compute_complex_component_ids(genes_all, ckg.gene_complexes, ckg.complex_members)

    model_orth = {
        "train_mean_selfDO": z_r7["train_mean_selfDO__r_sys_orth"].astype(np.float64),
        "untyped_go_krr_selfDO": z_idf["untyped_go_krr_selfDO__r_sys_orth"].astype(np.float64),
        "cpx_vs_rest_2block_idf_selfDO": z_idf["cpx_vs_rest_2block_idf_selfDO__r_sys_orth"].astype(np.float64),
        "flat_owl_ro_concat_mse_selfDO": z_owl["flat_owl_ro_concat_mse_selfDO__r_sys_orth"].astype(np.float64),
        "rand_5blk_owl_mse_selfDO": z_owl["rand_5blk_owl_mse_selfDO__r_sys_orth"].astype(np.float64),
        "owl_ro_5blk_mse_selfDO": z_owl["owl_ro_5blk_mse_selfDO__r_sys_orth"].astype(np.float64),
        "owl_ro_5blk_dmorth_selfDO": z_owl["owl_ro_5blk_dmorth_selfDO__r_sys_orth"].astype(np.float64),
        "owl_ro_nobridge_dmorth_selfDO": z_owl["owl_ro_nobridge_dmorth_selfDO__r_sys_orth"].astype(np.float64),
        "string_v12_expdb_krr_selfDO": z_zo1["string_v12_expdb_krr_selfDO__r_sys_orth"].astype(np.float64),
        "zo1_string_v12_op_selfDO": z_zo1["zo1_string_v12_op_selfDO__r_sys_orth"].astype(np.float64),
    }

    strata = {
        "all": np.ones(len(genes_all), dtype=bool),
        "in_cp_all": in_cp,
        "in_cp_shared_direct_go_cpx": in_cp & sh_dir,
        "in_cp_zero_direct_go_cpx": in_cp & (~sh_dir),
        "in_cp_shared_blk2_ge07": in_cp & sh_07,
        "in_cp_zero_blk2_ge07": in_cp & (~sh_07),
        "in_cp_zero_blk2_any": in_cp & (~sh_any),
        "out_cp": ~in_cp,
    }

    out: Dict = {
        "counts": {k: int(v.sum()) for k, v in strata.items()},
        "fractions_of_in_cp": {
            "shared_direct_go_cpx": float((in_cp & sh_dir).sum() / max(int(in_cp.sum()), 1)),
            "shared_blk2_ge07": float((in_cp & sh_07).sum() / max(int(in_cp.sum()), 1)),
            "shared_blk2_any": float((in_cp & sh_any).sum() / max(int(in_cp.sum()), 1)),
        },
        "strata": {},
    }
    pairs = [
        ("OWL5MSE_vs_2blkIDF", "owl_ro_5blk_mse_selfDO", "cpx_vs_rest_2block_idf_selfDO"),
        ("OWLOrth_vs_2blkIDF", "owl_ro_5blk_dmorth_selfDO", "cpx_vs_rest_2block_idf_selfDO"),
        ("OWLOrth_vs_OWL5MSE", "owl_ro_5blk_dmorth_selfDO", "owl_ro_5blk_mse_selfDO"),
        ("OWLOrth_vs_NoBridge", "owl_ro_5blk_dmorth_selfDO", "owl_ro_nobridge_dmorth_selfDO"),
        ("OWL5MSE_vs_Rand5", "owl_ro_5blk_mse_selfDO", "rand_5blk_owl_mse_selfDO"),
        ("OWLOrth_vs_STRv12KRR", "owl_ro_5blk_dmorth_selfDO", "string_v12_expdb_krr_selfDO"),
    ]
    for sname, smask in strata.items():
        idx = np.where(smask)[0]
        cl_s = [clusters[i] for i in idx]
        means = {mk: float(np.mean(arr[idx])) for mk, arr in model_orth.items()}
        contr = {}
        for pname, ma, mb in pairs:
            va, vb = model_orth[ma][idx], model_orth[mb][idx]
            boot = paired_gene_bootstrap(va, vb, cl_s, n_boot=5000, seed=20261208)
            pv = paired_gene_signflip_p(va, vb, cl_s, n_perm=10000, seed=20261208)
            contr[pname] = {**boot, "p_raw": pv, "n_obs": int(len(idx)), "n_clusters": int(len(set(cl_s)))}
        out["strata"][sname] = {"n": int(len(idx)), "means_r_sys_orth": means, "contrasts": contr}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orion-dir", type=Path, default=PATHS.data_root / "orion" / "preprocessed")
    ap.add_argument("--string-info", type=Path, default=PATHS.data_root / "string_v12" / "9606.protein.info.v12.0.txt.gz")
    ap.add_argument("--string-links", type=Path, default=PATHS.data_root / "string_v12" / "9606.protein.links.detailed.v12.0.txt.gz")
    ap.add_argument("--pre2022", action="store_true", help="Use pre-June-2022 Replogle predictions and GO/GAF")
    args = ap.parse_args()
    t0 = time.time()

    report: Dict = {"pre2022_replogle": bool(args.pre2022), "ontarget_audit": {}, "gwps_ood_overlap_audit": {}}

    for ds in SCREENS_8:
        t_s = time.time()
        print(f"\n=== R7 On-Target Audit: {ds} (pre2022={args.pre2022}) ===", flush=True)
        specs, ckg = load_fold_specs(ds, args.orion_dir, pre2022=args.pre2022)
        genes: List[str] = []
        fold_ids_l: List[int] = []
        unt_l: List[bool] = []
        self_col_l: List[int] = []
        obs_l, mu_l, tm_do_l = [], [], []

        for sp in specs:
            tr_g, te_g = sp["train_genes"], sp["eval_genes"]
            D_tr, D_te = sp["D_train_top"].astype(np.float64), sp["D_eval_top"].astype(np.float64)
            readouts = sp["top_readouts"]
            r2i = {g: j for j, g in enumerate(readouts)}
            tr_mean = D_tr.mean(axis=0)
            mu_fold = np.tile(tr_mean, (len(te_g), 1))
            tm_do_fold = apply_self_knockdown_intervention(mu_fold.copy(), te_g, readouts, tr_g, D_tr)
            genes.extend(te_g)
            fold_ids_l.extend([sp["fold_i"]] * len(te_g))
            unt_l.extend([bool(sp["untouched"])] * len(te_g))
            self_col_l.extend([r2i.get(g, -1) for g in te_g])
            obs_l.append(D_te)
            mu_l.append(mu_fold)
            tm_do_l.append(tm_do_fold)

        obs = np.vstack(obs_l)
        mu = np.vstack(mu_l)
        tm_do = np.vstack(tm_do_l)
        fold_ids = np.array(fold_ids_l, dtype=np.int32)
        unt = np.array(unt_l, dtype=bool)
        self_col = np.array(self_col_l, dtype=np.int32)
        in_readout = self_col >= 0

        preds = load_saved_preds(ds, genes, pre2022=args.pre2022)
        preds["train_mean"] = mu
        preds["train_mean_selfDO"] = tm_do
        preds["no_change"] = np.zeros_like(obs)

        if (
            ("string_v12_expdb_krr_selfDO" not in preds or "zo1_string_v12_op_selfDO" not in preds)
            and args.string_info.exists()
            and args.string_links.exists()
        ):
            all_u_genes = sorted({g for sp in specs for g in (sp["train_genes"] + sp["eval_genes"])})
            adj = load_string_v12_expdb(args.string_info, args.string_links, set(all_u_genes), min_score=0.7)
            K_str_u = build_string_v12_cosine_kernel(all_u_genes, adj, top_m=32)
            u2i = {g: i for i, g in enumerate(all_u_genes)}
            str_krr_l, zo1_op_l = [], []
            seed_base = 20261212 if ds in ("orion_hek293t", "orion_hct116") else 20261208
            for sp in specs:
                tr_g, ev_g = sp["train_genes"], sp["eval_genes"]
                Y_tr = sp["D_train_top"].astype(np.float64)
                readouts = sp["top_readouts"]
                n_tr = len(tr_g)
                p_zo1, _, _ = zo1_single_screen_fit_predict(tr_g, ev_g, Y_tr, adj)
                zo1_op_l.append(apply_self_knockdown_intervention(p_zo1, ev_g, readouts, tr_g, Y_tr))
                idx_u = np.array([u2i[g] for g in (tr_g + ev_g)], dtype=np.int64)
                K_f = K_str_u[np.ix_(idx_u, idx_u)]
                irng = np.random.default_rng(seed_base + int(sp["fold_i"]))
                iperm = irng.permutation(n_tr)
                ibins = np.array_split(iperm, 3)
                inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ibins]
                fk = [
                    {"s": (K_f[np.ix_(itr, itr)], K_f[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
                    for itr, iva in inner_splits
                ]
                a_s = select_single_alpha_mse(inner_splits, fk, Y_tr, "s")
                p_krr = krr_fit_predict(K_f[:n_tr, :n_tr], K_f[n_tr:, :n_tr], Y_tr, a_s)
                str_krr_l.append(apply_self_knockdown_intervention(p_krr, ev_g, readouts, tr_g, Y_tr))
            preds["string_v12_expdb_krr_selfDO"] = np.vstack(str_krr_l)
            preds["zo1_string_v12_op_selfDO"] = np.vstack(zo1_op_l)

        npz_out: Dict[str, np.ndarray] = {
            "genes": np.array(genes, dtype=object),
            "fold_ids": fold_ids,
            "untouched_mask": unt,
            "in_readout_mask": in_readout,
            "self_col_idx": self_col,
        }
        models_summary: Dict[str, Dict] = {}

        # Compute full metrics for train_mean_selfDO + off-target masked r_sys_orth for all audited models
        for mk in AUDIT_MODELS:
            if mk not in preds:
                continue
            P = preds[mk]
            r_orth = mean_orth_pearson_rows(P, obs, mu)
            r_orth_off = mean_orth_pearson_rows_masked(P, obs, mu, self_col)
            r_sys = pearson_rows(P - mu, obs - mu)
            t20 = top_k_de_mse(P, obs, k=20)
            if mk == "train_mean_selfDO":
                r_delta = pearson_rows(P, obs)
                retr = compute_fold_retrieval(P, obs, fold_ids)
                npz_out[f"{mk}__r_sys_orth"] = r_orth.astype(np.float32)
                npz_out[f"{mk}__r_sys"] = r_sys.astype(np.float32)
                npz_out[f"{mk}__r_delta"] = r_delta.astype(np.float32)
                npz_out[f"{mk}__top20_mse"] = t20.astype(np.float32)
                npz_out[f"{mk}__retrieval"] = retr.astype(np.float32)
            npz_out[f"{mk}__r_sys_orth_offtarget"] = r_orth_off.astype(np.float32)

            sl_dict = {}
            for sname, smask in (
                ("all", np.ones(len(genes), dtype=bool)),
                ("untouched", unt),
                ("in_readout", in_readout),
                ("untouched_in_readout", unt & in_readout),
            ):
                if not smask.any():
                    continue
                sl_dict[sname] = {
                    "n": int(smask.sum()),
                    "r_sys_orth": float(np.mean(r_orth[smask])),
                    "r_sys_orth_offtarget": float(np.mean(r_orth_off[smask])),
                    "r_sys": float(np.mean(r_sys[smask])),
                    "top20_mse": float(np.mean(t20[smask])),
                }
                if mk == "train_mean_selfDO":
                    sl_dict[sname]["retrieval"] = float(np.mean(retr[smask]))
            models_summary[mk] = sl_dict

        np.savez_compressed(CONF_DIR / f"r7_ontarget_audit_{ds}_per_pert.npz", **npz_out)
        report["ontarget_audit"][ds] = {
            "n_obs": len(genes),
            "n_untouched": int(unt.sum()),
            "n_in_readout_all": int(in_readout.sum()),
            "n_in_readout_untouched": int((unt & in_readout).sum()),
            "models": models_summary,
            "elapsed_sec": round(time.time() - t_s, 1),
        }
        tm_u = models_summary["train_mean_selfDO"]["untouched"]
        owl_u = models_summary.get("owl_ro_5blk_mse_selfDO", {}).get("untouched", {})
        print(
            f"  [{ds}] in_readout={int((unt & in_readout).sum())}/{int(unt.sum())} | "
            f"train_mean+shift orth={tm_u['r_sys_orth']:.4f} (offtarget={tm_u['r_sys_orth_offtarget']:.4f}) | "
            f"OWL-RO orth={owl_u.get('r_sys_orth', 0):.4f} (offtarget={owl_u.get('r_sys_orth_offtarget', 0):.4f}) "
            f"({time.time()-t_s:.1f}s)",
            flush=True,
        )

        if ds == "replogle_k562_gwps_cpx_ood":
            print("\n=== R7.7 GWPS CPX-OOD GO:0032991 Overlap Audit ===", flush=True)
            report["gwps_ood_overlap_audit"] = run_ood_overlap_audit(specs, ckg, pre2022=args.pre2022)
            print("  Counts:", report["gwps_ood_overlap_audit"]["counts"], flush=True)
            for sname in ("in_cp_shared_direct_go_cpx", "in_cp_zero_direct_go_cpx", "in_cp_zero_blk2_ge07"):
                sd = report["gwps_ood_overlap_audit"]["strata"][sname]
                mm = sd["means_r_sys_orth"]
                print(
                    f"  {sname:28s} (n={sd['n']:4d}): 2blk={mm['cpx_vs_rest_2block_idf_selfDO']:.4f} "
                    f"OWL-MSE={mm['owl_ro_5blk_mse_selfDO']:.4f} OWL-Orth={mm['owl_ro_5blk_dmorth_selfDO']:.4f} "
                    f"STRv12={mm['string_v12_expdb_krr_selfDO']:.4f}",
                    flush=True,
                )

    (CONF_DIR / "r7_ontarget_and_ood_audit.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved r7_ontarget_and_ood_audit.json in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
