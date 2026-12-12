"""Confirmatory Evaluation (Step 2): Frozen CKG-Pert v1.0, Controlled Ablations,
Exact Ahlmann-Eltze Two-Sided LPM, True Non-Overwriting Flat & Random-Grouping Controls,
Edge-Only GO-Plus (include_ldefs=False) Ablation, Matched Top-1000 Weighting, Component-Grouped
OOD Inner CV, and Full Factorial On-Target Knockdown Crossing.

Saves:
  - <out_dir>/ckg_confirmatory_<dataset>.json
  - <out_dir>/ckg_confirmatory_<dataset>_per_pert.npz (metrics, strata, untouched_mask, component_ids)
  - <out_dir>/ckg_confirmatory_<dataset>_predictions.npz (aligned raw predictions & observed deltas)
"""
from __future__ import annotations

import argparse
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
from ckg_perturb.ontology import OntologyCKG, CKG_V1_BLOCKS, GO_OBO_V1_BLOCKS
from ckg_perturb.datasets import (
    PerturbFold,
    load_replogle_gears,
    load_nadig_outer_folds,
    load_replogle_gwps_outer_folds,
    load_replogle_gwps_cpx_ood_folds,
)
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    ahlmann_eltze_lpm_fit_predict,
    build_feature_matrix,
    idf_cosine_kernel,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
    curveball_shuffle_features,
    combine_kernels,
    select_single_alpha_mse,
    optimize_mkl_mse,
    make_random_feature_partition,
    make_component_grouped_inner_splits,
)

PATHS = get_paths()
GO_PLUS_2025 = PATHS.go_plus_2025
GO_PLUS_2023 = PATHS.go_plus_2023
GAF = PATHS.gaf
CPX = PATHS.complex_portal
OMNI = PATHS.omnipath
STRING_PARQUET = PATHS.string_parquet
DEFAULT_OUT = PATHS.results_dir / "confirmatory"

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")
ALPHAS_FULL = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0)
PRED_SAVE_VARIANTS = {
    "ckg_pert",
    "ckg_pert_no_selfdo",
    "ckg_pert_top1000",
    "flat_concat_vi",
    "random_7group_mkl_vi",
    "complex_only_vi",
    "mkl_go_obo_true_vi",
    "lpm_selftrained_exact",
}


def load_string_feats(genes: List[str], top_k: int = 30) -> Dict[str, Dict[str, float]]:
    """Load STRING v11.5 human protein association neighbors for the gene set."""
    if not STRING_PARQUET.exists():
        return {g: {} for g in genes}
    df = pd.read_parquet(STRING_PARQUET)
    c_src = "regulator" if "regulator" in df.columns else "source"
    c_w = "weight" if "weight" in df.columns else "importance"
    gset = set(genes)
    adj: Dict[str, List[Tuple[str, float]]] = {}
    for s, t, w in zip(df[c_src].astype(str), df["target"].astype(str), df[c_w]):
        w = float(w)
        if w <= 0:
            continue
        if s in gset:
            adj.setdefault(s, []).append((t, w))
        if t in gset:
            adj.setdefault(t, []).append((s, w))
    out: Dict[str, Dict[str, float]] = {}
    for g in genes:
        nbs = sorted(adj.get(g, []), key=lambda x: -x[1])[:top_k]
        if nbs:
            mx = max(w for _, w in nbs)
            out[g] = {f"STR:{nb}": w / mx for nb, w in nbs}
        else:
            out[g] = {}
    return out


def other_screen_kernel(genes: List[str], source_datasets: List[str]) -> np.ndarray:
    """Continuous cosine kernel from other cell-line perturbation screens (Track B)."""
    n = len(genes)
    K_sum = np.zeros((n, n), dtype=np.float64)
    for ds in source_datasets:
        z = np.load(PATHS.gears_dir / ds / "pseudobulk.npz", allow_pickle=True)
        oconds = [str(c).replace("+ctrl", "") for c in z["conditions"]]
        oraw = z["P"].astype(np.float64)
        ocpos = {c: i for i, c in enumerate(oconds)}
        octrl = oraw[ocpos["ctrl"]]
        D = np.zeros((n, oraw.shape[1]), dtype=np.float64)
        for i, g in enumerate(genes):
            if g in ocpos:
                D[i] = oraw[ocpos[g]] - octrl
        Dc = D - D.mean(axis=1, keepdims=True)
        nrm = np.linalg.norm(Dc, axis=1, keepdims=True)
        Dc = np.where(nrm > 1e-12, Dc / np.maximum(nrm, 1e-12), 0.0)
        K_sum += Dc @ Dc.T
    return K_sum / float(max(len(source_datasets), 1))


def fit_predict_svd_cos_krr(fold: PerturbFold) -> Tuple[np.ndarray, int]:
    """One-sided cosine KRR over top-32 training readout SVD embeddings (retained for audit)."""
    all_genes = list(fold.train_genes) + list(fold.eval_genes)
    n_tr = len(fold.train_genes)
    tr_idx = np.arange(n_tr)
    va_idx = np.arange(n_tr, len(all_genes))
    ro_pos = {g: j for j, g in enumerate(fold.readout_genes)}

    D_tr = fold.D_train_full
    D_tr_c = D_tr - D_tr.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(D_tr_c, full_matrices=False)
    k = min(32, len(S))
    gene_emb = Vt[:k].T * S[:k][None, :]
    nrm = np.linalg.norm(gene_emb, axis=1, keepdims=True)
    gene_emb = np.where(nrm > 1e-12, gene_emb / np.maximum(nrm, 1e-12), 0.0)

    E = np.zeros((len(all_genes), k), dtype=np.float64)
    for i, g in enumerate(all_genes):
        j = ro_pos.get(g)
        if j is not None:
            E[i] = gene_emb[j]
    cov = sum(1 for g in fold.eval_genes if g in ro_pos)

    K = E @ E.T
    K_tr = K[np.ix_(tr_idx, tr_idx)]
    eigvals, Q = np.linalg.eigh(K_tr + 1e4)
    eigvals = np.maximum(eigvals, 0.0)
    Y_tr = fold.D_train_top
    best_a, best_mse = 1.0, 1e18
    for a in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        M = (Q * (1.0 / (eigvals + a))) @ Q.T
        loo = Y_tr - (M @ Y_tr) / np.diag(M)[:, None]
        mse = float(np.mean((loo - Y_tr) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, float(a)
    pred = krr_fit_predict(K_tr, K[np.ix_(va_idx, tr_idx)], Y_tr, best_a)
    return pred, cov


def _complex_component_map(genes: List[str], ckg: OntologyCKG) -> Dict[str, str]:
    """Assign each gene to its Complex Portal connected component ID (singletons stay GENE:<g>)."""
    gset = set(genes)
    parent: Dict[str, str] = {g: g for g in gset}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for g in gset:
        for cpx in ckg.gene_complexes.get(g, ()):
            for m in (ckg.complex_members.get(cpx, ()) & gset):
                union(g, m)

    return {g: f"COMP:{find(g)}" for g in gset}


def run_benchmark(
    ds_name: str,
    folds: List[PerturbFold],
    ckg: OntologyCKG,
    ckg_obo: OntologyCKG,
    source_screens: List[str],
    out_dir: Path,
    component_grouped_inner: bool = False,
) -> Dict:
    t0 = time.time()
    print(f"\n================ CONFIRMATORY v2: {ds_name} ({len(folds)} splits, comp_inner={component_grouped_inner}) ================", flush=True)

    all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    blks_all = ckg.extract_ckg_v1_blocks(all_u_genes)
    # Edge-only GO-Plus extraction (excludes all logicalDefinitionAxioms from part_of/occurs_in/mech_go_reg)
    blks_obo_true = ckg_obo.extract_ckg_v1_blocks(all_u_genes)
    obo_true_prefixed = {f"obo_true_{b}": blks_obo_true[b] for b in GO_OBO_V1_BLOCKS}
    # Membership-preserving random 7-group partition of exact concatenated 7-block features
    rand7_all = make_random_feature_partition(all_u_genes, blks_all["flat_concat_goplus"], n_groups=7, seed=20261208)
    rand7_names = sorted(rand7_all.keys())
    # Curveball-shuffled 7 CKG blocks (preserving exact row & column degrees)
    shuf_blks_all = {
        f"shuf_{b}": curveball_shuffle_features(all_u_genes, blks_all[b], seed=20261208 + i)
        for i, b in enumerate(CKG_V1_BLOCKS)
    }
    str_feats_all = load_string_feats(all_u_genes, top_k=30)
    K_other_u = other_screen_kernel(all_u_genes, source_screens) if source_screens else None
    u2i = {g: i for i, g in enumerate(all_u_genes)}
    comp_map_u = _complex_component_map(all_u_genes, ckg)

    variant_names = [
        "train_mean",
        "lpm_selftrained_exact",
        "lpm_selftrained_exact_selfDO",
        "svd_cos_krr",
        "svd_cos_krr_selfDO",
        "untyped_go_krr",
        "untyped_go_krr_selfDO",
        "complex_only_vi",
        "complex_only_vi_selfDO",
        "cpx_plus_direct_go_vi",
        "cpx_plus_direct_go_vi_selfDO",
        "flat_goplus_vi",
        "flat_concat_vi",
        "flat_concat_vi_selfDO",
        "flat_concat_blocknorm_equal",
        "flat_concat_blocknorm_equal_selfDO",
        "random_7group_mkl_vi",
        "random_7group_mkl_vi_selfDO",
        "mkl_go_obo_true_vi",
        "mkl_go_obo_true_vi_selfDO",
        "mkl_goplus_no_vi",
        "mkl_goplus_no_vi_selfDO",
        "ckg_pert_no_selfdo",
        "ckg_pert",
        "ckg_pert_top1000_no_selfdo",
        "ckg_pert_top1000",
        "shuffled_ckg",
        "shuffled_ckg_selfDO",
        "string_only",
        "string_only_selfDO",
        "string_plus_untyped_go",
        "string_plus_untyped_go_selfDO",
        "string_plus_ckg_pert_no_selfdo",
        "string_plus_ckg_pert",
        "track_b_other_only",
        "track_b_other_only_selfDO",
        "track_b_other_plus_ckg_pert_no_selfdo",
        "track_b_other_plus_ckg_pert",
    ]
    per_var_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {
        v: {mk: [] for mk in METRIC_KEYS} for v in variant_names
    }
    per_var_details: Dict[str, List[Dict]] = {v: [] for v in variant_names}
    saved_preds: Dict[str, List[np.ndarray]] = {v: [] for v in PRED_SAVE_VARIANTS}
    obs_deltas_all: List[np.ndarray] = []
    mu_tr_all: List[np.ndarray] = []

    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    has_cpx_all: List[bool] = []
    untouched_all: List[bool] = []
    comp_ids_all: List[str] = []
    lpm_cov_total = 0

    for f_i, fold in enumerate(folds):
        ft0 = time.time()
        all_genes = list(fold.train_genes) + list(fold.eval_genes)
        n_tr = len(fold.train_genes)
        tr_idx = np.arange(n_tr)
        va_idx = np.arange(n_tr, len(all_genes))
        Y_tr = fold.D_train_top
        Y_ev = fold.D_eval_top
        assert Y_ev is not None, f"Missing D_eval_top for {fold.name}"
        top_readouts = [fold.readout_genes[i] for i in fold.top_idx]
        mu_tr = Y_tr.mean(axis=0)

        obs_deltas_all.append(Y_ev.astype(np.float32))
        mu_tr_all.append(np.broadcast_to(mu_tr[None, :], Y_ev.shape).astype(np.float32))

        tr_set = set(fold.train_genes)
        # Strictly untouched split indicator (0 overlap with Gate 1 train or val):
        # - K562/RPE1 essential: seed 1 (f_i == 0) test had 0 overlap with Gate 1 seed-1 train
        # - Nadig HepG2/Jurkat & Replogle GWPS: fold 0 (f_i == 0) was NEVER in Gate 1 train {2,3,4} or val {1}
        # - GWPS CPX-OOD: all outer folds (0..4) partition components atomically; f_i == 0 is fold 0
        is_untouched_fold = (f_i == 0)
        for g in fold.eval_genes:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            has_cpx_all.append(bool(ckg.gene_complexes.get(g)))
            untouched_all.append(is_untouched_fold)
            comp_ids_all.append(comp_map_u[g])
        eval_genes_all.extend(fold.eval_genes)
        fold_ids_all.extend([f_i] * len(fold.eval_genes))

        # Inner 3-fold CV strictly inside tr_idx (component-grouped on CPX-OOD!)
        n_inner = 3
        if component_grouped_inner:
            inner_splits, _ = make_component_grouped_inner_splits(
                fold.train_genes, ckg.gene_complexes, ckg.complex_members, n_splits=n_inner, seed=20261208 + f_i
            )
        else:
            rng = np.random.default_rng(20261208 + f_i)
            perm = rng.permutation(n_tr)
            inner_splits = [
                (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
                for f in range(n_inner)
            ]

        blk_reg: Dict[str, Dict[str, Dict[str, float]]] = {
            **{k: blks_all[k] for k in blks_all},
            **obo_true_prefixed,
            **rand7_all,
            **shuf_blks_all,
            "string": str_feats_all,
        }
        # Cache key: (bname, use_vi, vi_source) where vi_source in ("full", "top1000")
        k_cache: Dict[Tuple[str, bool, str], Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = {}

        def get_k(bname: str, use_vi: bool, vi_source: str = "full"):
            key = (bname, use_vi, vi_source)
            if key in k_cache:
                return k_cache[key]
            if bname == "_other":
                idx_u = [u2i[g] for g in all_genes]
                K_full = K_other_u[np.ix_(idx_u, idx_u)]
                K_tr_sub = K_full[np.ix_(tr_idx, tr_idx)]
                dk = np.diag(K_tr_sub)
                inl = [
                    (K_tr_sub[np.ix_(itr, itr)], K_tr_sub[np.ix_(iva, itr)], dk[itr], dk[iva])
                    for itr, iva in inner_splits
                ]
                k_cache[key] = (K_full, inl)
                return K_full, inl

            D_tr_vi = fold.D_train_top if vi_source == "top1000" else fold.D_train_full
            Xb, _ = build_feature_matrix(all_genes, blk_reg[bname], tr_idx, min_train_df=2, max_train_df=250)
            if use_vi:
                _, w = version_invariant_kernel_loo(Xb[tr_idx], D_tr_vi, power=1.0, use_odds=False, with_idf=True)
                K_full = apply_weighted_kernel(Xb, w)
            else:
                K_full = idf_cosine_kernel(Xb, tr_idx)
            X_tr = Xb[tr_idx]
            inl = []
            for itr, iva in inner_splits:
                # Re-filter df strictly on inner training split when building inner kernels
                if use_vi:
                    _, wi = version_invariant_kernel_loo(X_tr[itr], D_tr_vi[itr], power=1.0, use_odds=False, with_idf=True)
                    Ki = apply_weighted_kernel(X_tr, wi)
                else:
                    Ki = idf_cosine_kernel(X_tr, itr)
                dk = np.diag(Ki)
                inl.append((Ki[np.ix_(itr, itr)], Ki[np.ix_(iva, itr)], dk[itr], dk[iva]))
            k_cache[key] = (K_full, inl)
            return K_full, inl

        def record(vname: str, pred_va: np.ndarray, info: Dict):
            m = evaluate_predictions(pred_va, Y_ev, mu_tr)
            for mk in METRIC_KEYS:
                per_var_metrics[vname][mk].append(m[mk])
            per_var_details[vname].append({"fold": f_i, "name": fold.name, "summary": summarize_metrics(m), **info})
            if vname in saved_preds:
                saved_preds[vname].append(pred_va.astype(np.float32))

        def run_krr_pair(
            vname_base: str,
            vname_do: Optional[str],
            bspecs: List[Tuple[str, bool]],
            vi_source: str = "full",
            fixed_weights: Optional[Dict[str, float]] = None,
        ):
            Ks_full = {}
            fold_Ks = [{} for _ in range(n_inner)]
            bnames = []
            for bname, use_vi in bspecs:
                Kf, inl = get_k(bname, use_vi, vi_source=vi_source)
                Ks_full[bname] = Kf
                for fi in range(n_inner):
                    fold_Ks[fi][bname] = inl[fi]
                bnames.append(bname)
            if fixed_weights is not None:
                w_sel = dict(fixed_weights)
                # Build combined inner folds under fixed weights and tune alpha by exact MSE
                eq_fold_Ks = []
                for fi in range(n_inner):
                    Ktr_c = sum(w_sel[b] * fold_Ks[fi][b][0] for b in bnames) / sum(w_sel.values())
                    Kva_c = sum(w_sel[b] * fold_Ks[fi][b][1] for b in bnames) / sum(w_sel.values())
                    eq_fold_Ks.append({"_eq": (Ktr_c, Kva_c, np.diag(Ktr_c), np.ones(Kva_c.shape[0]))})
                a_sel = select_single_alpha_mse(inner_splits, eq_fold_Ks, Y_tr, "_eq", alphas_full=ALPHAS_FULL)
            elif len(bnames) == 1:
                w_sel = {bnames[0]: 1.0}
                a_sel = select_single_alpha_mse(inner_splits, fold_Ks, Y_tr, bnames[0], alphas_full=ALPHAS_FULL)
            else:
                w_sel, a_sel = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, bnames, cos_norm=False, alphas_full=ALPHAS_FULL)
            K_comb = combine_kernels(Ks_full, w_sel, cos_norm=False)
            pred = krr_fit_predict(K_comb[np.ix_(tr_idx, tr_idx)], K_comb[np.ix_(va_idx, tr_idx)], Y_tr, a_sel)
            record(vname_base, pred, {"alpha": a_sel, "w": w_sel})
            if vname_do is not None:
                pred_do = apply_self_knockdown_intervention(pred, fold.eval_genes, top_readouts, fold.train_genes, Y_tr)
                record(vname_do, pred_do, {"alpha": a_sel, "w": w_sel})
            return pred, w_sel, a_sel

        # 1. Constant train mean
        record("train_mean", np.broadcast_to(mu_tr[None, :], Y_ev.shape).copy(), {})

        # 2. Exact Ahlmann-Eltze (2025) two-sided linear perturbation model (+ selfDO)
        pred_lpm_ex, (ra_lpm, rb_lpm) = ahlmann_eltze_lpm_fit_predict(
            fold.D_train_full, Y_tr, fold.train_genes, fold.eval_genes,
            fold.readout_genes, fold.top_idx, inner_splits, pca_dim=10,
        )
        record("lpm_selftrained_exact", pred_lpm_ex, {"ridge_A": ra_lpm, "ridge_B": rb_lpm})
        record(
            "lpm_selftrained_exact_selfDO",
            apply_self_knockdown_intervention(pred_lpm_ex, fold.eval_genes, top_readouts, fold.train_genes, Y_tr),
            {"ridge_A": ra_lpm, "ridge_B": rb_lpm},
        )

        # 3. One-sided SVD cosine KRR (previous variant, accurately named)
        pred_svd, cov = fit_predict_svd_cos_krr(fold)
        lpm_cov_total += cov
        record("svd_cos_krr", pred_svd, {"coverage": cov})
        record(
            "svd_cos_krr_selfDO",
            apply_self_knockdown_intervention(pred_svd, fold.eval_genes, top_readouts, fold.train_genes, Y_tr),
            {"coverage": cov},
        )

        # 4. Untyped GO KRR (+ selfDO)
        run_krr_pair("untyped_go_krr", "untyped_go_krr_selfDO", [("untyped_go", False)])

        # 5. Complex-only & Complex + Direct GO isolation controls
        run_krr_pair("complex_only_vi", "complex_only_vi_selfDO", [("complex", True)])
        run_krr_pair("cpx_plus_direct_go_vi", "cpx_plus_direct_go_vi_selfDO", [("complex", True), ("direct_go", True)])

        # 6. Flat comparators: legacy flat_all_goplus + zero-overwrite flat_concat_vi + equal-weight 7-block average
        run_krr_pair("flat_goplus_vi", None, [("flat_all_goplus", True)])
        run_krr_pair("flat_concat_vi", "flat_concat_vi_selfDO", [("flat_concat_goplus", True)])
        run_krr_pair(
            "flat_concat_blocknorm_equal",
            "flat_concat_blocknorm_equal_selfDO",
            [(b, True) for b in CKG_V1_BLOCKS],
            fixed_weights={b: 1.0 for b in CKG_V1_BLOCKS},
        )

        # 7. Membership-preserving random 7-group MKL control
        run_krr_pair("random_7group_mkl_vi", "random_7group_mkl_vi_selfDO", [(b, True) for b in rand7_names])

        # 8. Edge-only GO-Plus MKL (include_ldefs=False, excluding all logicalDefinitionAxioms)
        run_krr_pair("mkl_go_obo_true_vi", "mkl_go_obo_true_vi_selfDO", [(f"obo_true_{b}", True) for b in GO_OBO_V1_BLOCKS])

        # 9. MKL GO-Plus without residual weighting (+ on-target shift)
        run_krr_pair("mkl_goplus_no_vi", "mkl_goplus_no_vi_selfDO", [(b, False) for b in CKG_V1_BLOCKS])

        # 10. CKG-Pert (full-transcriptome & matched top-1000-readout residual weighting)
        run_krr_pair("ckg_pert_no_selfdo", "ckg_pert", [(b, True) for b in CKG_V1_BLOCKS], vi_source="full")
        run_krr_pair("ckg_pert_top1000_no_selfdo", "ckg_pert_top1000", [(b, True) for b in CKG_V1_BLOCKS], vi_source="top1000")

        # 11. Curveball degree-preserving shuffled CKG (+ on-target shift)
        run_krr_pair("shuffled_ckg", "shuffled_ckg_selfDO", [(f"shuf_{b}", True) for b in CKG_V1_BLOCKS])

        # 12. STRING fusion with factorial on-target shift crossing
        run_krr_pair("string_only", "string_only_selfDO", [("string", False)])
        run_krr_pair("string_plus_untyped_go", "string_plus_untyped_go_selfDO", [("string", False), ("untyped_go", False)])
        run_krr_pair(
            "string_plus_ckg_pert_no_selfdo",
            "string_plus_ckg_pert",
            [("string", False)] + [(b, True) for b in CKG_V1_BLOCKS],
        )

        # 13. Cross-screen transfer fusion with factorial on-target shift crossing
        if K_other_u is not None:
            run_krr_pair("track_b_other_only", "track_b_other_only_selfDO", [("_other", False)])
            run_krr_pair(
                "track_b_other_plus_ckg_pert_no_selfdo",
                "track_b_other_plus_ckg_pert",
                [("_other", False)] + [(b, True) for b in CKG_V1_BLOCKS],
            )

        print(f"  Finished split {f_i + 1}/{len(folds)} ({fold.name}, n_tr={n_tr}, n_ev={len(fold.eval_genes)}) in {time.time() - ft0:.1f}s", flush=True)

    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    has_cpx_arr = np.array(has_cpx_all, dtype=bool)
    untouched_arr = np.array(untouched_all, dtype=bool)
    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
        "has_cpx_mask": has_cpx_arr,
        "untouched_mask": untouched_arr,
        "component_ids": np.array(comp_ids_all, dtype=object),
    }
    summary_rows: Dict[str, Dict] = {}
    print(f"\n--- Summary: {ds_name} (n_obs={len(eval_genes_all)}, n_untouched={int(untouched_arr.sum())}, n_no_cpx={int(no_cpx_arr.sum())}) ---", flush=True)
    for v in variant_names:
        if not per_var_metrics[v]["r_sys"]:
            continue
        m_cat = {mk: np.concatenate(per_var_metrics[v][mk]) for mk in METRIC_KEYS}
        for mk, arr in m_cat.items():
            npz_payload[f"{v}__{mk}"] = arr
        s_all = summarize_metrics(m_cat)
        s_un = summarize_metrics(m_cat, untouched_arr) if untouched_arr.any() else {}
        s_nc = summarize_metrics(m_cat, no_cpx_arr) if no_cpx_arr.any() else {}
        s_hc = summarize_metrics(m_cat, has_cpx_arr) if has_cpx_arr.any() else {}
        summary_rows[v] = {
            "all": s_all,
            "untouched": s_un,
            "no_cpx": s_nc,
            "has_cpx": s_hc,
            "per_split": per_var_details[v],
        }
        print(
            f"  {v:34s} | all r_sys={s_all['r_sys']:.4f} (untouched={s_un.get('r_sys', float('nan')):.4f}) "
            f"r_s20={s_all['r_sys20']:.4f} top20MSE={s_all['top20_mse']:.4f} | noCPX={s_nc.get('r_sys', float('nan')):.4f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"ckg_confirmatory_{ds_name}.json"
    out_npz = out_dir / f"ckg_confirmatory_{ds_name}_per_pert.npz"
    out_pred = out_dir / f"ckg_confirmatory_{ds_name}_predictions.npz"
    out_json.write_text(json.dumps({
        "dataset": ds_name,
        "protocol_version": "1.2.0",
        "component_grouped_inner": component_grouped_inner,
        "n_obs": len(eval_genes_all),
        "n_unique_genes": len(set(eval_genes_all)),
        "n_untouched": int(untouched_arr.sum()),
        "n_no_cpx": int(no_cpx_arr.sum()),
        "n_has_cpx": int(has_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "variants": summary_rows,
    }, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    pred_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "obs_delta": np.vstack(obs_deltas_all),
        "train_mean_delta": np.vstack(mu_tr_all),
    }
    for v, plist in saved_preds.items():
        if plist:
            pred_payload[f"pred__{v}"] = np.vstack(plist)
    np.savez_compressed(out_pred, **pred_payload)
    print(f"Saved {out_json}, {out_npz}, and {out_pred} ({time.time() - t0:.1f}s)", flush=True)
    return summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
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
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    need_2025 = any(d in args.datasets for d in ("replogle_k562_essential", "replogle_rpe1_essential", "replogle_k562_gwps", "replogle_k562_gwps_cpx_ood"))
    need_2023 = any(d in args.datasets for d in ("nadig_hepg2", "nadig_jurkat"))
    omni_p = OMNI if OMNI.exists() else None
    ckg_2025 = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, omni_p, include_ldefs=True) if need_2025 else None
    ckg_2025_obo = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, omni_p, include_ldefs=False) if need_2025 else None
    ckg_2023 = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, omni_p, gaf_date_cutoff="20231231", include_ldefs=True) if need_2023 else None
    ckg_2023_obo = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, omni_p, gaf_date_cutoff="20231231", include_ldefs=False) if need_2023 else None

    for ds in args.datasets:
        if ds == "replogle_k562_essential":
            folds = [load_replogle_gears("replogle_k562_essential", s, allow_test=True) for s in (1, 2)]
            run_benchmark(ds, folds, ckg_2025, ckg_2025_obo, ["replogle_rpe1_essential"], args.out_dir)
        elif ds == "replogle_rpe1_essential":
            folds = [load_replogle_gears("replogle_rpe1_essential", s, allow_test=True) for s in (1, 2)]
            run_benchmark(ds, folds, ckg_2025, ckg_2025_obo, ["replogle_k562_essential"], args.out_dir)
        elif ds == "nadig_hepg2":
            folds = load_nadig_outer_folds("hepg2", allow_test=True)
            run_benchmark(ds, folds, ckg_2023, ckg_2023_obo, ["replogle_k562_essential", "replogle_rpe1_essential"], args.out_dir)
        elif ds == "nadig_jurkat":
            folds = load_nadig_outer_folds("jurkat", allow_test=True)
            run_benchmark(ds, folds, ckg_2023, ckg_2023_obo, ["replogle_k562_essential", "replogle_rpe1_essential"], args.out_dir)
        elif ds == "replogle_k562_gwps":
            folds = load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208)
            run_benchmark(ds, folds, ckg_2025, ckg_2025_obo, ["replogle_rpe1_essential"], args.out_dir)
        elif ds == "replogle_k562_gwps_cpx_ood":
            folds = load_replogle_gwps_cpx_ood_folds(ckg_2025, strong_only=True, allow_test=True, seed=20261208)
            run_benchmark(ds, folds, ckg_2025, ckg_2025_obo, ["replogle_rpe1_essential"], args.out_dir, component_grouped_inner=True)
        else:
            raise ValueError(f"Unknown dataset: {ds}")


if __name__ == "__main__":
    main()
