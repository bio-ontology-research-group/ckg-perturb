"""Exploratory matched fusion controls for PRESAGE KRR Full 40 (+shift) and pruning diagnostics.

Evaluates whether the PRESAGE KRR Full 40 + CKG gain (R3.6) requires 5-block CKG
or is matched by simpler equally informed additions under the exact same 0.5/0.5
kernel blend, inner-CV ridge selection (KRR_ALPHAS = 0.1..10.0), and matched on-target shift:
  1. KRR_PRESAGE_F40_plus_ComplexOnly_selfDO  (0.5 K_F40 + 0.5 K_complex, residual-weighted)
  2. KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO  (0.5 K_F40 + 0.5 * 0.5*(K_complex + K_flat_non_cpx), residual-weighted)
  3. KRR_PRESAGE_F40_plus_FlatConcat_selfDO   (0.5 K_F40 + 0.5 K_flat_concat_goplus, residual-weighted)
  4. KRR_PRESAGE_F40_plus_UntypedGO_selfDO    (0.5 K_F40 + 0.5 K_untyped_go, IDF-weighted)
  5. KRR_PRESAGE_F40_plus_CKG_IDF_selfDO      (0.5 K_F40 + 0.5 K_ckg5_idf, IDF-only 5-block)
  6. KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO (on Orion HEK293T; already saved on the 5 active screens)

Also records the exact fraction of training features pruned (a_j <= 0) per block
under residual-agreement weighting on every screen (R3.9 diagnostic).

Writes separate output files `ckg_fusion_controls_<dataset>.{json,_per_pert.npz}`
without modifying any existing confirmatory or registered Orion prospective result file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import (
    load_nadig_outer_folds,
    load_replogle_gears,
    load_replogle_gwps_outer_folds,
)
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    compute_complex_component_ids,
    idf_cosine_kernel,
    krr_fit_predict,
    residual_agreement_weights,
    version_invariant_kernel_loo,
)
from ckg_perturb.ontology import CKG_V1_BLOCKS, OntologyCKG
from scripts.run_orion_prospective import (
    CKG_PRESAGE_BLOCKS,
    CKG_PRESAGE_WEIGHTS,
    EXPERIMENTAL_5_FILES,
    load_orion_hek293t,
)
from scripts.run_supplementary_controls import (
    KNOWLEDGE_35_FILES,
    cosine_kernel_dense,
    load_pickle_embedding,
)


def load_dataset_and_ckg(dataset: str):
    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    if dataset in ("replogle_k562_essential", "replogle_rpe1_essential"):
        return [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)], OntologyCKG.load(
            PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True
        )
    if dataset == "nadig_hepg2":
        return load_nadig_outer_folds("hepg2", allow_test=True), OntologyCKG.load(
            PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True
        )
    if dataset == "nadig_jurkat":
        return load_nadig_outer_folds("jurkat", allow_test=True), OntologyCKG.load(
            PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True
        )
    if dataset == "replogle_k562_gwps":
        return load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208), OntologyCKG.load(
            PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True
        )
    raise ValueError(f"Unknown dataset: {dataset}")

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")
KRR_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)


def _fit_single_block_kernel(
    all_g: List[str],
    feat_dict: Dict[str, Dict[str, float]],
    fit_idx: np.ndarray,
    D_fit: np.ndarray,
    use_vi: bool = True,
) -> np.ndarray:
    X, _ = build_feature_matrix(all_g, feat_dict, fit_idx, min_train_df=2, max_train_df=250)
    if X.shape[1] == 0:
        return np.zeros((len(all_g), len(all_g)), dtype=np.float64)
    if use_vi:
        _, w = version_invariant_kernel_loo(X[fit_idx], D_fit, power=1.0, with_idf=True)
        return apply_weighted_kernel(X, w)
    return idf_cosine_kernel(X, fit_idx)


def _fit_ckg5_kernel(
    all_g: List[str],
    blks: Dict[str, Dict[str, Dict[str, float]]],
    fit_idx: np.ndarray,
    D_fit: np.ndarray,
    use_vi: bool = True,
) -> np.ndarray:
    ks = [_fit_single_block_kernel(all_g, blks[b], fit_idx, D_fit, use_vi=use_vi) for b in CKG_PRESAGE_BLOCKS]
    return sum(w * k for w, k in zip(CKG_PRESAGE_WEIGHTS, ks)) / float(sum(CKG_PRESAGE_WEIGHTS))


def _compute_pruning_stats(
    all_g: List[str],
    blks: Dict[str, Dict[str, Dict[str, float]]],
    tr_idx: np.ndarray,
    D_tr: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Measure exact feature count and fraction pruned (a_j <= 0) per block."""
    res = D_tr - D_tr.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(res, axis=1, keepdims=True)
    res_n = res / np.maximum(norms, 1e-12)
    R_res = res_n @ res_n.T
    out: Dict[str, Dict[str, float]] = {}
    for b in CKG_V1_BLOCKS:
        X, _ = build_feature_matrix(all_g, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        n_feat = int(X.shape[1])
        if n_feat == 0:
            out[b] = {"n_feat": 0, "n_pruned": 0, "frac_pruned": 0.0, "mean_pos_a": 0.0}
            continue
        a = residual_agreement_weights(X[tr_idx], R_res, power=1.0)
        n_pruned = int(np.sum(a <= 0.0))
        pos = a[a > 0.0]
        out[b] = {
            "n_feat": n_feat,
            "n_pruned": n_pruned,
            "frac_pruned": float(n_pruned / n_feat),
            "mean_pos_a": float(np.mean(pos)) if len(pos) > 0 else 0.0,
        }
    return out


def _eval_blended_krr(
    K_base: np.ndarray,
    all_g: List[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    Y_tr_top: np.ndarray,
    D_tr_vi: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    add_kernel_fn,
) -> Tuple[np.ndarray, float]:
    """Exact leak-free 3-fold inner-CV alpha selection for 0.5*K_base + 0.5*K_add."""
    oof_preds = {a: np.zeros_like(Y_tr_top) for a in KRR_ALPHAS}
    for itr, iva in inner_splits:
        K_add_in = add_kernel_fn(itr, D_tr_vi[itr])
        K_comb_in = 0.5 * K_base + 0.5 * K_add_in
        K_tr_in = K_comb_in[np.ix_(itr, itr)]
        K_va_in = K_comb_in[np.ix_(iva, itr)]
        for a in KRR_ALPHAS:
            oof_preds[a][iva] = krr_fit_predict(K_tr_in, K_va_in, Y_tr_top[itr], a)
    best_a = min(KRR_ALPHAS, key=lambda a: float(np.mean((oof_preds[a] - Y_tr_top) ** 2)))
    K_add_out = add_kernel_fn(tr_idx, D_tr_vi)
    K_comb_out = 0.5 * K_base + 0.5 * K_add_out
    pred = krr_fit_predict(K_comb_out[np.ix_(tr_idx, tr_idx)], K_comb_out[np.ix_(va_idx, tr_idx)], Y_tr_top, best_a)
    return pred, float(best_a)


def _load_presage_kernels(all_u_genes: List[str], files: List[str]) -> np.ndarray:
    ks = []
    for rel in files:
        M = load_pickle_embedding(rel, all_u_genes)
        if M is not None:
            ks.append(cosine_kernel_dense(M))
    if not ks:
        raise RuntimeError("No PRESAGE embeddings loaded from cache!")
    return sum(ks) / float(len(ks))


def run_screen(dataset: str, orion_dir: Path | None = None) -> Dict:
    t0 = time.time()
    print(f"\n=== FUSION CONTROLS (R3.6 / R3.9) on {dataset} ===", flush=True)

    is_orion = dataset == "orion_hek293t"
    if is_orion:
        assert orion_dir is not None
        pert_genes, readout_top, D_full, D_top, _ = load_orion_hek293t(orion_dir)
        ckg = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, None, gaf_date_cutoff="20231231", include_ldefs=True)
        n_all = len(pert_genes)
        rng = np.random.default_rng(20261212)
        perm = rng.permutation(n_all)
        fold_bins = np.array_split(perm, 5)
        all_u_genes = list(pert_genes)
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)
        K_f40_u = _load_presage_kernels(all_u_genes, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)
        K_k35_u = _load_presage_kernels(all_u_genes, KNOWLEDGE_35_FILES)
        fold_specs = []
        for fi in range(5):
            te_i = np.sort(fold_bins[fi])
            tr_i = np.sort(np.concatenate([fold_bins[j] for j in range(5) if j != fi]))
            tr_g = [pert_genes[i] for i in tr_i]
            ev_g = [pert_genes[i] for i in te_i]
            fold_specs.append({
                "fold_i": fi,
                "train_genes": tr_g,
                "eval_genes": ev_g,
                "top_readouts": readout_top,
                "D_train_top": D_top[tr_i],
                "D_eval_top": D_top[te_i],
                "D_train_vi": D_full[tr_i],  # matches run_orion_prospective.py
                "untouched": True,
                "inner_seed": 20261212 + fi,
            })
    else:
        folds, ckg = load_dataset_and_ckg(dataset)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)
        K_f40_u = _load_presage_kernels(all_u_genes, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)
        K_k35_u = None
        fold_specs = []
        for fi, fl in enumerate(folds):
            fold_specs.append({
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "D_train_vi": fl.D_train_top,  # matches confirmatory_presage.py (top-1000 readouts)
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            })

    variant_names = [
        "KRR_PRESAGE_F40_plus_ComplexOnly_selfDO",
        "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO",
        "KRR_PRESAGE_F40_plus_FlatConcat_selfDO",
        "KRR_PRESAGE_F40_plus_UntypedGO_selfDO",
        "KRR_PRESAGE_F40_plus_CKG_IDF_selfDO",
    ]
    if is_orion:
        variant_names.append("KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO")

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {v: {k: [] for k in METRIC_KEYS} for v in variant_names}
    v_alphas: Dict[str, List[float]] = {v: [] for v in variant_names}
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    untouched_all: List[bool] = []
    pruning_per_fold: List[Dict[str, Dict[str, float]]] = []

    for fs in fold_specs:
        t_f = time.time()
        fi = fs["fold_i"]
        tr_g = fs["train_genes"]
        ev_g = fs["eval_genes"]
        all_g = tr_g + ev_g
        idx_u = np.array([u2i[g] for g in all_g], dtype=np.int64)
        n_tr = len(tr_g)
        tr_idx = np.arange(n_tr)
        va_idx = np.arange(n_tr, len(all_g))
        Y_tr_top = fs["D_train_top"]
        Y_ev_top = fs["D_eval_top"]
        D_tr_vi = fs["D_train_vi"]
        tr_mean = Y_tr_top.mean(axis=0)
        top_readouts = fs["top_readouts"]

        tr_set = set(tr_g)
        for g in ev_g:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            untouched_all.append(fs["untouched"])
        eval_genes_all.extend(ev_g)
        fold_ids_all.extend([fi] * len(ev_g))

        # Exact 3-fold inner splits matching confirmatory_presage.py / run_orion_prospective.py
        irng = np.random.default_rng(fs["inner_seed"])
        iperm = irng.permutation(n_tr)
        ibins = np.array_split(iperm, 3)
        inner_splits = [
            (np.concatenate([ibins[j] for j in range(3) if j != k]), ibins[k])
            for k in range(3)
        ]

        K_f40 = K_f40_u[np.ix_(idx_u, idx_u)]
        blks_f = {b: {g: blks_u[b][g] for g in all_g} for b in ("complex", "flat_non_cpx_goplus", "flat_concat_goplus", "untyped_go") + tuple(CKG_V1_BLOCKS)}

        # Pruning diagnostic (using full-transcriptome or top-1000 D_tr_vi matching standalone estimator)
        pruning_per_fold.append(_compute_pruning_stats(all_g, blks_f, tr_idx, D_tr_vi))

        def record(name: str, pred_raw: np.ndarray, alpha: float):
            pred = apply_self_knockdown_intervention(pred_raw, ev_g, top_readouts, tr_g, Y_tr_top)
            m = evaluate_predictions(pred, Y_ev_top, tr_mean)
            for mk in METRIC_KEYS:
                v_metrics[name][mk].append(m[mk])
            v_alphas[name].append(alpha)

        # 1. F40 + Complex Portal only (residual-weighted)
        p, a = _eval_blended_krr(
            K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
            lambda idx, D: _fit_single_block_kernel(all_g, blks_f["complex"], idx, D, use_vi=True),
        )
        record("KRR_PRESAGE_F40_plus_ComplexOnly_selfDO", p, a)

        # 2. F40 + 2-block Complex | flat non-complex GO-Plus (0.5/0.5 within add, residual-weighted)
        p, a = _eval_blended_krr(
            K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
            lambda idx, D: 0.5 * _fit_single_block_kernel(all_g, blks_f["complex"], idx, D, use_vi=True)
            + 0.5 * _fit_single_block_kernel(all_g, blks_f["flat_non_cpx_goplus"], idx, D, use_vi=True),
        )
        record("KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO", p, a)

        # 3. F40 + zero-overwrite flat concat GO-Plus (residual-weighted)
        p, a = _eval_blended_krr(
            K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
            lambda idx, D: _fit_single_block_kernel(all_g, blks_f["flat_concat_goplus"], idx, D, use_vi=True),
        )
        record("KRR_PRESAGE_F40_plus_FlatConcat_selfDO", p, a)

        # 4. F40 + untyped GO (IDF-weighted)
        p, a = _eval_blended_krr(
            K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
            lambda idx, D: _fit_single_block_kernel(all_g, blks_f["untyped_go"], idx, D, use_vi=False),
        )
        record("KRR_PRESAGE_F40_plus_UntypedGO_selfDO", p, a)

        # 5. F40 + 5-block CKG (IDF-only, no residual-agreement weighting)
        p, a = _eval_blended_krr(
            K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
            lambda idx, D: _fit_ckg5_kernel(all_g, blks_f, idx, D, use_vi=False),
        )
        record("KRR_PRESAGE_F40_plus_CKG_IDF_selfDO", p, a)

        # 6. K35 + 5-block CKG on Orion HEK293T (matching confirmatory_presage.py)
        if is_orion and K_k35_u is not None:
            K_k35 = K_k35_u[np.ix_(idx_u, idx_u)]
            p, a = _eval_blended_krr(
                K_k35, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
                lambda idx, D: _fit_ckg5_kernel(all_g, blks_f, idx, D, use_vi=True),
            )
            record("KRR_PRESAGE_Knowledge_35_plus_CKG_selfDO", p, a)

        print(f"  [{dataset}] fold {fi} done in {time.time() - t_f:.1f}s", flush=True)

    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    has_cpx_arr = ~no_cpx_arr
    untouched_arr = np.array(untouched_all, dtype=bool)
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg.gene_complexes, ckg.complex_members)

    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
        "has_cpx_mask": has_cpx_arr,
        "untouched_mask": untouched_arr,
        "component_ids": np.array(comp_ids, dtype=object),
    }

    summary = {}
    for v in variant_names:
        m_cat = {mk: np.concatenate(v_metrics[v][mk]) for mk in METRIC_KEYS}
        for mk in METRIC_KEYS:
            npz_payload[f"{v}__{mk}"] = m_cat[mk]
        summary[v] = {
            "all": summarize_metrics(m_cat),
            "untouched": summarize_metrics(m_cat, untouched_arr),
            "has_cpx": summarize_metrics(m_cat, has_cpx_arr),
            "no_cpx": summarize_metrics(m_cat, no_cpx_arr),
            "alphas": v_alphas[v],
        }
        print(
            f"  {v:42s}: unt={summary[v]['untouched']['r_sys']:.4f} "
            f"| all={summary[v]['all']['r_sys']:.4f} "
            f"| has_cpx={summary[v]['has_cpx']['r_sys']:.4f} "
            f"| no_cpx={summary[v]['no_cpx']['r_sys']:.4f}",
            flush=True,
        )

    # Aggregate pruning diagnostic across folds
    pruning_summary = {}
    for b in CKG_V1_BLOCKS:
        pruning_summary[b] = {
            "mean_n_feat": float(np.mean([pf[b]["n_feat"] for pf in pruning_per_fold])),
            "mean_n_pruned": float(np.mean([pf[b]["n_pruned"] for pf in pruning_per_fold])),
            "mean_frac_pruned": float(np.mean([pf[b]["frac_pruned"] for pf in pruning_per_fold])),
            "mean_pos_a": float(np.mean([pf[b]["mean_pos_a"] for pf in pruning_per_fold])),
        }
    total_feat = sum(v["mean_n_feat"] for v in pruning_summary.values())
    total_pruned = sum(v["mean_n_pruned"] for v in pruning_summary.values())
    pruning_summary["overall_frac_pruned"] = float(total_pruned / max(total_feat, 1.0))
    print(f"  [{dataset}] residual-agreement pruning fraction: {pruning_summary['overall_frac_pruned']:.3f}", flush=True)

    np.savez_compressed(OUT_DIR / f"ckg_fusion_controls_{dataset}_per_pert.npz", **npz_payload)
    payload = {
        "dataset": dataset,
        "exploratory_posthoc": True,
        "n_obs": len(eval_genes_all),
        "n_untouched": int(untouched_arr.sum()),
        "n_full_graph_components": len(set(comp_ids)),
        "summary": summary,
        "pruning_diagnostic": pruning_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    out_json = OUT_DIR / f"ckg_fusion_controls_{dataset}.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"  Saved {out_json.name} ({time.time() - t0:.1f}s)", flush=True)
    return payload


def main() -> None:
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
            "orion_hek293t",
        ],
    )
    ap.add_argument("--orion-dir", type=Path, default=None)
    args = ap.parse_args()
    for ds in args.datasets:
        run_screen(ds, orion_dir=args.orion_dir)


if __name__ == "__main__":
    main()
