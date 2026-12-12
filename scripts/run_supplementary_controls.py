"""Supplementary controlled ablations and baselines across existing Perturb-seq screens.

Adds surgical controls without modifying previously saved benchmark files:
  - cpx_vs_rest_2block_vi (+ _selfDO): 2-block MKL ("Complex Portal | flat non-complex GO-Plus")
  - ckg_pert_widegrid (+ _selfDO): 7-block MKL with extended weight grid up to 8.0
  - go_lsa_svd_krr (+ _selfDO): dense 128-d train-only SVD/LSA ontology-embedding cosine KRR
  - genepert_ridge (+ _selfDO): GenePert (Chen & Zou 2024) ridge regression on GenePT_ada embeddings
  - KRR_PRESAGE_Knowledge_35_selfDO: matched on-target shift on 35-source PRESAGE KRR
  - ckg_pert_pre2022_gaf (+ _no_selfdo): Replogle K562/RPE1 temporal sensitivity using
    go-plus-2023-11-15 and GAF date cutoff <= 2022-05-31.

Outputs:
  - results/confirmatory/ckg_supp_controls_<ds>.json
  - results/confirmatory/ckg_supp_controls_<ds>_per_pert.npz
  - results/confirmatory/ckg_supp_controls_<ds>_predictions.npz
"""
from __future__ import annotations

import argparse
import json
import pickle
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
from ckg_perturb.ontology import CKG_V1_BLOCKS, OntologyCKG
from ckg_perturb.datasets import (
    PerturbFold,
    load_nadig_outer_folds,
    load_replogle_gears,
    load_replogle_gwps_cpx_ood_folds,
    load_replogle_gwps_outer_folds,
)
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    krr_fit_predict,
    make_component_grouped_inner_splits,
    optimize_mkl_mse,
    select_single_alpha_mse,
    svd_embedding_cosine_kernel,
    version_invariant_kernel_loo,
)

PATHS = get_paths()
GO_PLUS_2025 = PATHS.go_plus_2025
GO_PLUS_2023 = PATHS.go_plus_2023
GAF = PATHS.gaf
CPX = PATHS.complex_portal
OMNI = PATHS.omnipath
PRESAGE_CACHE = PATHS.presage_cache
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")
WIDE_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

KNOWLEDGE_35_FILES = [
    "other_embeddings/GenePT_ada.pkl",
    "other_embeddings/GenePT_protein_embedding.pkl",
    "other_embeddings/biogpt_emb_gene2biogpt.pkl",
    "other_embeddings/esm_emb_gene2esm.pkl",
    "pathway_embeddings/stringdb.human.highest.pkl",
    "pathway_embeddings/stringdb.human.high.pkl",
    "pathway_embeddings/stringdb.human.medium.pkl",
    "pathway_embeddings/c1.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cgp.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.pid.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.reactome.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.wikipathways.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.mir.mirdb.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.mir.mir_legacy.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.mir.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.tft.gtrd.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.tft.tft_legacy.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.tft.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.3ca.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.cgn.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.cm.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.bp.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.cc.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.mf.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.hpo.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c6.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c7.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c7.immunesigdb.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c7.vax.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c8.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/h.all.v2023.2.Hs.symbols.pkl",
]


def load_pickle_embedding(rel_path: str, all_genes: List[str]) -> Optional[np.ndarray]:
    fp = PRESAGE_CACHE / rel_path
    if not fp.exists():
        return None
    with open(fp, "rb") as f:
        df = pickle.load(f)
    if not isinstance(df, pd.DataFrame):
        return None
    M = df.reindex(all_genes).fillna(0.0).to_numpy(dtype=np.float64)
    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    return M


def cosine_kernel_dense(M: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    Mn = np.where(norms > 1e-8, M / np.maximum(norms, 1e-8), 0.0)
    return (Mn @ Mn.T).astype(np.float64)


def linear_ridge_kernel_dense(M: np.ndarray, tr_idx: np.ndarray) -> np.ndarray:
    """Mean-centered linear kernel matching ridge regression on dense gene embeddings (GenePert)."""
    mu = M[tr_idx].mean(axis=0, keepdims=True)
    # Only center non-zero rows so missing genes revert to training mean
    has_emb = np.linalg.norm(M, axis=1, keepdims=True) > 1e-8
    Mc = np.where(has_emb, M - mu, 0.0)
    # Scale by average squared norm on training genes for numerical consistency across alpha grid
    scale = float(np.mean(np.sum(Mc[tr_idx] ** 2, axis=1)))
    if scale > 1e-12:
        Mc = Mc / np.sqrt(scale)
    return (Mc @ Mc.T).astype(np.float64)


def build_inner_fold_vi_kernels(
    all_g: List[str],
    blks: Dict[str, Dict[str, Dict[str, float]]],
    block_list: List[str],
    D_tr_vi: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    n_tr = D_tr_vi.shape[0]
    tr_idx = np.arange(n_tr)
    K_full: Dict[str, np.ndarray] = {}
    for b in block_list:
        Xb, _ = build_feature_matrix(all_g, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        _, wb = version_invariant_kernel_loo(Xb[:n_tr], D_tr_vi, power=1.0, with_idf=True)
        K_full[b] = apply_weighted_kernel(Xb, wb)

    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for itr, iva in inner_splits:
        fk = {}
        for b in block_list:
            Xb, _ = build_feature_matrix(all_g[:n_tr], blks[b], itr, min_train_df=2, max_train_df=250)
            _, wb = version_invariant_kernel_loo(Xb[itr], D_tr_vi[itr], power=1.0, with_idf=True)
            Kb = apply_weighted_kernel(Xb, wb)
            Ktr = Kb[np.ix_(itr, itr)]
            Kva = Kb[np.ix_(iva, itr)]
            fk[b] = (Ktr, Kva, np.ones(len(itr)), np.ones(len(iva)))
        fold_Ks.append(fk)
    return K_full, fold_Ks


def run_dataset(dataset: str, ckg_2025: OntologyCKG, ckg_2023: OntologyCKG, ckg_pre2022: Optional[OntologyCKG] = None) -> None:
    t0 = time.time()
    print(f"\n================ SUPPLEMENTARY CONTROLS: {dataset} ================", flush=True)
    is_ood = dataset == "replogle_k562_gwps_cpx_ood"
    if dataset in ("replogle_k562_essential", "replogle_rpe1_essential"):
        folds = [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)]
        ckg = ckg_2025
    elif dataset == "nadig_hepg2":
        folds = load_nadig_outer_folds("hepg2", allow_test=True)
        ckg = ckg_2023
    elif dataset == "nadig_jurkat":
        folds = load_nadig_outer_folds("jurkat", allow_test=True)
        ckg = ckg_2023
    elif dataset == "replogle_k562_gwps":
        folds = load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208)
        ckg = ckg_2025
    elif dataset == "replogle_k562_gwps_cpx_ood":
        folds = load_replogle_gwps_cpx_ood_folds(ckg_2025, strong_only=True, allow_test=True, seed=20261208)
        ckg = ckg_2025
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Load PRESAGE GenePT & Knowledge 35 once if cache exists
    has_presage = (PRESAGE_CACHE / "other_embeddings/GenePT_ada.pkl").exists()
    print(f"  PRESAGE cache available: {has_presage} ({PRESAGE_CACHE})", flush=True)

    # Preload unique gene union for fast PRESAGE kernel extraction
    all_unique = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    gene_to_u = {g: i for i, g in enumerate(all_unique)}
    M_genept = load_pickle_embedding("other_embeddings/GenePT_ada.pkl", all_unique) if has_presage else None
    K_k35_union = None
    if has_presage and not is_ood:
        ks = []
        for rp in KNOWLEDGE_35_FILES:
            M = load_pickle_embedding(rp, all_unique)
            if M is not None:
                ks.append(cosine_kernel_dense(M))
        if ks:
            K_k35_union = sum(ks) / float(len(ks))
            print(f"  Loaded {len(ks)}/35 PRESAGE Knowledge_35 kernels", flush=True)

    blks_union = ckg.extract_ckg_v1_blocks(all_unique)
    blks_pre22_union = ckg_pre2022.extract_ckg_v1_blocks(all_unique) if (ckg_pre2022 is not None and dataset in ("replogle_k562_essential", "replogle_rpe1_essential")) else None

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    v_preds: Dict[str, List[np.ndarray]] = {}
    v_meta: Dict[str, List[dict]] = {}
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    obs_all: List[np.ndarray] = []
    tr_mean_all: List[np.ndarray] = []

    def add_variant(name: str, pred: np.ndarray, fl: PerturbFold, meta: dict) -> None:
        tm = fl.D_train_top.mean(axis=0)
        m = evaluate_predictions(pred, fl.D_eval_top, tm)
        v_metrics.setdefault(name, {k: [] for k in METRIC_KEYS})
        for k in METRIC_KEYS:
            v_metrics[name][k].append(m[k])
        v_preds.setdefault(name, []).append(pred.astype(np.float16))
        v_meta.setdefault(name, []).append(meta)

    for fi, fl in enumerate(folds):
        t_f = time.time()
        all_g = fl.train_genes + fl.eval_genes
        n_tr = len(fl.train_genes)
        readout_top = [fl.readout_genes[i] for i in fl.top_idx]
        eval_genes_all.extend(fl.eval_genes)
        fold_ids_all.extend([fi] * len(fl.eval_genes))
        obs_all.append(fl.D_eval_top.astype(np.float16))
        tr_mean_all.append(fl.D_train_top.mean(axis=0).astype(np.float16))

        if is_ood:
            inner_splits, _ = make_component_grouped_inner_splits(
                fl.train_genes, ckg.gene_complexes, ckg.complex_members, n_splits=3, seed=20261208 + fi
            )
        else:
            rng = np.random.default_rng(20261208 + fi)
            perm = rng.permutation(n_tr)
            chunks = np.array_split(perm, 3)
            inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in chunks]

        # Slice blocks for this fold's gene order
        blks_f = {b: {g: blks_union[b][g] for g in all_g} for b in list(CKG_V1_BLOCKS) + ["flat_concat_goplus", "flat_non_cpx_goplus"]}

        # 1. Two-block MKL: Complex Portal | flat non-complex GO-Plus
        two_blocks = ["complex", "flat_non_cpx_goplus"]
        K2_full, K2_folds = build_inner_fold_vi_kernels(all_g, blks_f, two_blocks, fl.D_train_full, inner_splits)
        w2, a2 = optimize_mkl_mse(inner_splits, K2_folds, fl.D_train_top, two_blocks)
        K2_comb = combine_kernels(K2_full, w2)
        p2 = krr_fit_predict(K2_comb[:n_tr, :n_tr], K2_comb[n_tr:, :n_tr], fl.D_train_top, a2)
        p2_do = apply_self_knockdown_intervention(p2, fl.eval_genes, readout_top, fl.train_genes, fl.D_train_top)
        add_variant("cpx_vs_rest_2block_vi", p2, fl, {"fold": fi, "w": w2, "alpha": a2})
        add_variant("cpx_vs_rest_2block_vi_selfDO", p2_do, fl, {"fold": fi, "w": w2, "alpha": a2})

        # 2. Wide-grid 7-block MKL (weight ceiling raised from 2.0 to 8.0)
        K7_full, K7_folds = build_inner_fold_vi_kernels(all_g, blks_f, list(CKG_V1_BLOCKS), fl.D_train_full, inner_splits)
        w7, a7 = optimize_mkl_mse(inner_splits, K7_folds, fl.D_train_top, list(CKG_V1_BLOCKS), grid=WIDE_GRID)
        K7_comb = combine_kernels(K7_full, w7)
        p7 = krr_fit_predict(K7_comb[:n_tr, :n_tr], K7_comb[n_tr:, :n_tr], fl.D_train_top, a7)
        p7_do = apply_self_knockdown_intervention(p7, fl.eval_genes, readout_top, fl.train_genes, fl.D_train_top)
        add_variant("ckg_pert_widegrid_no_selfdo", p7, fl, {"fold": fi, "w": w7, "alpha": a7})
        add_variant("ckg_pert_widegrid", p7_do, fl, {"fold": fi, "w": w7, "alpha": a7})

        # 3. Dense 128-d ontology-embedding SVD/LSA cosine KRR (train-only IDF + SVD)
        X_flat, _ = build_feature_matrix(all_g, blks_f["flat_concat_goplus"], np.arange(n_tr), min_train_df=2, max_train_df=250)
        K_lsa_full = svd_embedding_cosine_kernel(X_flat, np.arange(n_tr), n_components=128)
        lsa_folds = []
        for itr, iva in inner_splits:
            X_in, _ = build_feature_matrix(all_g[:n_tr], blks_f["flat_concat_goplus"], itr, min_train_df=2, max_train_df=250)
            Kin = svd_embedding_cosine_kernel(X_in, itr, n_components=128)
            lsa_folds.append({"lsa": (Kin[np.ix_(itr, itr)], Kin[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
        a_lsa = select_single_alpha_mse(inner_splits, lsa_folds, fl.D_train_top, "lsa")
        p_lsa = krr_fit_predict(K_lsa_full[:n_tr, :n_tr], K_lsa_full[n_tr:, :n_tr], fl.D_train_top, a_lsa)
        p_lsa_do = apply_self_knockdown_intervention(p_lsa, fl.eval_genes, readout_top, fl.train_genes, fl.D_train_top)
        add_variant("go_lsa_svd_krr", p_lsa, fl, {"fold": fi, "alpha": a_lsa})
        add_variant("go_lsa_svd_krr_selfDO", p_lsa_do, fl, {"fold": fi, "alpha": a_lsa})

        # 4. GenePert (ridge regression on GenePT_ada embeddings, Chen & Zou 2024)
        if M_genept is not None:
            idx_u = np.array([gene_to_u[g] for g in all_g], dtype=int)
            M_f = M_genept[idx_u]
            K_gp_lin = linear_ridge_kernel_dense(M_f, np.arange(n_tr))
            gp_folds = []
            for itr, iva in inner_splits:
                K_in = linear_ridge_kernel_dense(M_f[:n_tr], itr)
                gp_folds.append({"gp": (K_in[np.ix_(itr, itr)], K_in[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))})
            a_gp = select_single_alpha_mse(inner_splits, gp_folds, fl.D_train_top, "gp", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0))
            p_gp = krr_fit_predict(K_gp_lin[:n_tr, :n_tr], K_gp_lin[n_tr:, :n_tr], fl.D_train_top, a_gp)
            p_gp_do = apply_self_knockdown_intervention(p_gp, fl.eval_genes, readout_top, fl.train_genes, fl.D_train_top)
            add_variant("genepert_ridge", p_gp, fl, {"fold": fi, "alpha": a_gp})
            add_variant("genepert_ridge_selfDO", p_gp_do, fl, {"fold": fi, "alpha": a_gp})

        # 5. KRR PRESAGE Knowledge 35 + selfDO (matched learner & matched on-target shift)
        if K_k35_union is not None:
            idx_u = np.array([gene_to_u[g] for g in all_g], dtype=int)
            K35 = K_k35_union[np.ix_(idx_u, idx_u)]
            k35_folds = [
                {"k35": (K35[np.ix_(itr, itr)], K35[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
                for itr, iva in inner_splits
            ]
            a_k35 = select_single_alpha_mse(inner_splits, k35_folds, fl.D_train_top, "k35", alphas_full=(0.1, 0.3, 1.0, 3.0, 10.0))
            p_k35 = krr_fit_predict(K35[:n_tr, :n_tr], K35[n_tr:, :n_tr], fl.D_train_top, a_k35)
            p_k35_do = apply_self_knockdown_intervention(p_k35, fl.eval_genes, readout_top, fl.train_genes, fl.D_train_top)
            add_variant("KRR_PRESAGE_Knowledge_35_selfDO", p_k35_do, fl, {"fold": fi, "alpha": a_k35})

        # 6. Pre-June-2022 GAF temporal sensitivity on Replogle K562 / RPE1 essential
        if blks_pre22_union is not None:
            blks_p22 = {b: {g: blks_pre22_union[b][g] for g in all_g} for b in CKG_V1_BLOCKS}
            Kp_full, Kp_folds = build_inner_fold_vi_kernels(all_g, blks_p22, list(CKG_V1_BLOCKS), fl.D_train_full, inner_splits)
            wp, ap = optimize_mkl_mse(inner_splits, Kp_folds, fl.D_train_top, list(CKG_V1_BLOCKS))
            Kp_comb = combine_kernels(Kp_full, wp)
            pp = krr_fit_predict(Kp_comb[:n_tr, :n_tr], Kp_comb[n_tr:, :n_tr], fl.D_train_top, ap)
            pp_do = apply_self_knockdown_intervention(pp, fl.eval_genes, readout_top, fl.train_genes, fl.D_train_top)
            add_variant("ckg_pert_pre2022_gaf_no_selfdo", pp, fl, {"fold": fi, "w": wp, "alpha": ap})
            add_variant("ckg_pert_pre2022_gaf", pp_do, fl, {"fold": fi, "w": wp, "alpha": ap})

        print(f"  Fold {fi} done in {time.time() - t_f:.1f}s (2blk_w={w2}, wide_cpx={w7['complex']})", flush=True)

    # Save aligned per-perturbation metrics, JSON summary, and predictions
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg.gene_complexes, ckg.complex_members)
    npz_dict = {
        "eval_genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "component_ids": np.array(comp_ids, dtype=object),
    }
    pred_dict = {
        "eval_genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "obs_delta": np.vstack(obs_all),
        "train_mean_delta": np.vstack(tr_mean_all),
    }
    summary = {}
    for name, md in v_metrics.items():
        summary[name] = {
            "all": {k: float(np.mean(np.concatenate(md[k]))) for k in METRIC_KEYS},
            "per_split": v_meta[name],
        }
        for k in METRIC_KEYS:
            npz_dict[f"{name}__{k}"] = np.concatenate(md[k])
        pred_dict[f"pred__{name}"] = np.vstack(v_preds[name])
        print(f"  {name:34s}: r_sys={summary[name]['all']['r_sys']:.4f}, top20_mse={summary[name]['all']['top20_mse']:.4f}", flush=True)

    out_json = OUT_DIR / f"ckg_supp_controls_{dataset}.json"
    out_npz = OUT_DIR / f"ckg_supp_controls_{dataset}_per_pert.npz"
    out_pred = OUT_DIR / f"ckg_supp_controls_{dataset}_predictions.npz"
    out_json.write_text(json.dumps({"dataset": dataset, "variants": summary, "elapsed_sec": time.time() - t0}, indent=2))
    np.savez_compressed(out_npz, **npz_dict)
    np.savez_compressed(out_pred, **pred_dict)
    print(f"Wrote {out_json} and {out_npz} in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "replogle_k562_essential",
            "replogle_rpe1_essential",
            "nadig_hepg2",
            "nadig_jurkat",
            "replogle_k562_gwps",
            "replogle_k562_gwps_cpx_ood",
        ],
    )
    args = ap.parse_args()
    omni_p = OMNI if OMNI.exists() else None
    ckg_2025 = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, omni_p)
    ckg_2023 = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, omni_p, gaf_date_cutoff="20231231")
    ckg_pre2022 = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, omni_p, gaf_date_cutoff="20220531")
    for ds in args.datasets:
        run_dataset(ds, ckg_2025, ckg_2023, ckg_pre2022)


if __name__ == "__main__":
    main()
