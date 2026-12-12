"""Source-reweighted PRESAGE KRR controls across all six Perturb-seq screens.

Tests whether blending ontology kernels at 0.5/0.5 weight with an unweighted 40-source
PRESAGE kernel average confounds new complex/ontology information with simply reweighting
toward GO-like sources already inside PRESAGE:
  1. KRR_PRESAGE_F40_plus_MSigDBGO_selfDO     (0.5 K_F40 + 0.5 K_MSigDB_GO_8; zero new sources)
  2. KRR_PRESAGE_F40_TierMKL_selfDO           (inner-CV MKL over 6 PRESAGE source tiers; zero new sources)
  3. KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO  (inner-CV MKL over 6 PRESAGE tiers + Complex Portal)
  4. KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO (inner-CV MKL over 6 PRESAGE tiers + Complex Portal + flat GO)

All models use the exact same fold splits, nested 3-fold inner-CV MSE hyperparameter
selection, and matched training-median on-target shift (+shift). Writes separate output
files `ckg_presage_reweight_<dataset>.{json,_per_pert.npz}` without modifying any
earlier benchmark or registered Orion prospective files.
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
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    krr_fit_predict,
    optimize_mkl_mse,
    version_invariant_kernel_loo,
)
from ckg_perturb.ontology import OntologyCKG
from scripts.run_fusion_controls import _eval_blended_krr, _load_presage_kernels, load_dataset_and_ckg
from scripts.run_orion_prospective import EXPERIMENTAL_5_FILES, load_orion_hek293t
from scripts.run_supplementary_controls import KNOWLEDGE_35_FILES

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")

MSIGDB_GO_8 = [
    "pathway_embeddings/c5.go.bp.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.cc.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.mf.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.reactome.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.wikipathways.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.pid.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/h.all.v2023.2.Hs.symbols.pkl",
]

PRESAGE_TIERS: Dict[str, List[str]] = {
    "p_go": [
        "pathway_embeddings/c5.go.bp.v2023.2.Hs.symbols.pkl",
        "pathway_embeddings/c5.go.cc.v2023.2.Hs.symbols.pkl",
        "pathway_embeddings/c5.go.mf.v2023.2.Hs.symbols.pkl",
        "pathway_embeddings/c5.go.v2023.2.Hs.symbols.pkl",
    ],
    "p_path": [
        "pathway_embeddings/c2.cp.reactome.v2023.2.Hs.symbols.pkl",
        "pathway_embeddings/c2.cp.wikipathways.v2023.2.Hs.symbols.pkl",
        "pathway_embeddings/c2.cp.pid.v2023.2.Hs.symbols.pkl",
        "pathway_embeddings/h.all.v2023.2.Hs.symbols.pkl",
    ],
    "p_string": [
        "pathway_embeddings/stringdb.human.highest.pkl",
        "pathway_embeddings/stringdb.human.high.pkl",
        "pathway_embeddings/stringdb.human.medium.pkl",
    ],
    "p_lm": [
        "other_embeddings/GenePT_ada.pkl",
        "other_embeddings/GenePT_protein_embedding.pkl",
        "other_embeddings/biogpt_emb_gene2biogpt.pkl",
        "other_embeddings/esm_emb_gene2esm.pkl",
    ],
    "p_msig_other": [
        f for f in KNOWLEDGE_35_FILES
        if f.startswith("pathway_embeddings/")
        and not f.startswith("pathway_embeddings/stringdb.")
        and f not in MSIGDB_GO_8
    ],
    "p_exp": list(EXPERIMENTAL_5_FILES),
}
TIER_NAMES = list(PRESAGE_TIERS.keys())


def _fit_vi_block(
    all_g: List[str],
    feat_dict: Dict[str, Dict[str, float]],
    fit_idx: np.ndarray,
    D_fit: np.ndarray,
) -> np.ndarray:
    X, _ = build_feature_matrix(all_g, feat_dict, fit_idx, min_train_df=2, max_train_df=250)
    if X.shape[1] == 0:
        return np.zeros((len(all_g), len(all_g)), dtype=np.float64)
    _, w = version_invariant_kernel_loo(X[fit_idx], D_fit, power=1.0, with_idf=True)
    return apply_weighted_kernel(X, w)


def run_screen(dataset: str, orion_dir: Path | None = None) -> Dict:
    t0 = time.time()
    print(f"\n=== PRESAGE REWEIGHTING CONTROLS on {dataset} ===", flush=True)

    # Sanity check: 6 tiers partition all 40 PRESAGE sources exactly
    tier_union = [f for fl in PRESAGE_TIERS.values() for f in fl]
    assert len(tier_union) == 40 and set(tier_union) == set(KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)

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
        fold_specs = []
        for fi in range(5):
            te_i = np.sort(fold_bins[fi])
            tr_i = np.sort(np.concatenate([fold_bins[j] for j in range(5) if j != fi]))
            fold_specs.append({
                "fold_i": fi,
                "train_genes": [pert_genes[i] for i in tr_i],
                "eval_genes": [pert_genes[i] for i in te_i],
                "top_readouts": readout_top,
                "D_train_top": D_top[tr_i],
                "D_eval_top": D_top[te_i],
                "D_train_vi": D_full[tr_i],
                "untouched": True,
                "inner_seed": 20261212 + fi,
            })
    else:
        folds, ckg = load_dataset_and_ckg(dataset)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)
        fold_specs = []
        for fi, fl in enumerate(folds):
            fold_specs.append({
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "D_train_vi": fl.D_train_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            })

    K_f40_u = _load_presage_kernels(all_u_genes, KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)
    K_msig8_u = _load_presage_kernels(all_u_genes, MSIGDB_GO_8)
    K_tiers_u = {t: _load_presage_kernels(all_u_genes, fl) for t, fl in PRESAGE_TIERS.items()}

    variant_names = [
        "KRR_PRESAGE_F40_plus_MSigDBGO_selfDO",
        "KRR_PRESAGE_F40_TierMKL_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO",
        "KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO",
    ]
    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {v: {k: [] for k in METRIC_KEYS} for v in variant_names}
    v_meta: Dict[str, List[dict]] = {v: [] for v in variant_names}
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    untouched_all: List[bool] = []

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

        irng = np.random.default_rng(fs["inner_seed"])
        iperm = irng.permutation(n_tr)
        ibins = np.array_split(iperm, 3)
        inner_splits = [
            (np.concatenate([ibins[j] for j in range(3) if j != k]), ibins[k])
            for k in range(3)
        ]

        K_f40 = K_f40_u[np.ix_(idx_u, idx_u)]
        K_msig8 = K_msig8_u[np.ix_(idx_u, idx_u)]

        def record(name: str, pred_raw: np.ndarray, meta: dict):
            pred = apply_self_knockdown_intervention(pred_raw, ev_g, top_readouts, tr_g, Y_tr_top)
            m = evaluate_predictions(pred, Y_ev_top, tr_mean)
            for mk in METRIC_KEYS:
                v_metrics[name][mk].append(m[mk])
            v_meta[name].append(meta)

        # 1. 0.5 * K_F40 + 0.5 * K_MSigDB_GO_8 (zero new sources!)
        p1, a1 = _eval_blended_krr(
            K_f40, all_g, tr_idx, va_idx, Y_tr_top, D_tr_vi, inner_splits,
            lambda _idx, _D: K_msig8,
        )
        record("KRR_PRESAGE_F40_plus_MSigDBGO_selfDO", p1, {"fold": fi, "alpha": a1})

        # Build full and inner-fold kernel dictionaries for the 6 PRESAGE tiers + Complex Portal + flat non-complex GO
        K_full: Dict[str, np.ndarray] = {t: K_tiers_u[t][np.ix_(idx_u, idx_u)] for t in TIER_NAMES}
        blks_cpx = {g: blks_u["complex"][g] for g in all_g}
        blks_go = {g: blks_u["flat_non_cpx_goplus"][g] for g in all_g}
        K_full["complex"] = _fit_vi_block(all_g, blks_cpx, tr_idx, D_tr_vi)
        K_full["flat_non_cpx"] = _fit_vi_block(all_g, blks_go, tr_idx, D_tr_vi)

        fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
        for itr, iva in inner_splits:
            fk: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            ones_tr = np.ones(len(itr), dtype=np.float64)
            ones_va = np.ones(len(iva), dtype=np.float64)
            for t in TIER_NAMES:
                Kt = K_full[t]
                fk[t] = (Kt[np.ix_(itr, itr)], Kt[np.ix_(iva, itr)], ones_tr, ones_va)
            Kc_in = _fit_vi_block(all_g[:n_tr], {g: blks_cpx[g] for g in tr_g}, itr, D_tr_vi[itr])
            Kg_in = _fit_vi_block(all_g[:n_tr], {g: blks_go[g] for g in tr_g}, itr, D_tr_vi[itr])
            fk["complex"] = (Kc_in[np.ix_(itr, itr)], Kc_in[np.ix_(iva, itr)], ones_tr, ones_va)
            fk["flat_non_cpx"] = (Kg_in[np.ix_(itr, itr)], Kg_in[np.ix_(iva, itr)], ones_tr, ones_va)
            fold_Ks.append(fk)

        # 2. Inner-CV MKL over PRESAGE's own 6 tiers (zero new sources!)
        w_t, a_t = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr_top, TIER_NAMES)
        Kt_comb = combine_kernels(K_full, w_t)
        p2 = krr_fit_predict(Kt_comb[:n_tr, :n_tr], Kt_comb[n_tr:, :n_tr], Y_tr_top, a_t)
        record("KRR_PRESAGE_F40_TierMKL_selfDO", p2, {"fold": fi, "w": w_t, "alpha": a_t})

        # 3. Inner-CV MKL over 6 PRESAGE tiers + Complex Portal
        b_cpx = TIER_NAMES + ["complex"]
        w_tc, a_tc = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr_top, b_cpx)
        Ktc_comb = combine_kernels(K_full, w_tc)
        p3 = krr_fit_predict(Ktc_comb[:n_tr, :n_tr], Ktc_comb[n_tr:, :n_tr], Y_tr_top, a_tc)
        record("KRR_PRESAGE_F40_TierMKL_plus_Cpx_selfDO", p3, {"fold": fi, "w": w_tc, "alpha": a_tc})

        # 4. Inner-CV MKL over 6 PRESAGE tiers + Complex Portal + flat non-complex GO
        b_cpxgo = TIER_NAMES + ["complex", "flat_non_cpx"]
        w_tcg, a_tcg = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr_top, b_cpxgo)
        Ktcg_comb = combine_kernels(K_full, w_tcg)
        p4 = krr_fit_predict(Ktcg_comb[:n_tr, :n_tr], Ktcg_comb[n_tr:, :n_tr], Y_tr_top, a_tcg)
        record("KRR_PRESAGE_F40_TierMKL_plus_CpxGO_selfDO", p4, {"fold": fi, "w": w_tcg, "alpha": a_tcg})

        print(f"  [{dataset}] fold {fi} done in {time.time() - t_f:.1f}s | w_tier={w_t} | w_cpx={w_tc['complex']}", flush=True)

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
            "per_split": v_meta[v],
        }
        print(
            f"  {v:44s}: unt={summary[v]['untouched']['r_sys']:.4f} "
            f"| all={summary[v]['all']['r_sys']:.4f} "
            f"| has_cpx={summary[v]['has_cpx']['r_sys']:.4f} "
            f"| no_cpx={summary[v]['no_cpx']['r_sys']:.4f}",
            flush=True,
        )

    np.savez_compressed(OUT_DIR / f"ckg_presage_reweight_{dataset}_per_pert.npz", **npz_payload)
    payload = {
        "dataset": dataset,
        "exploratory_posthoc": True,
        "n_obs": len(eval_genes_all),
        "n_untouched": int(untouched_arr.sum()),
        "n_full_graph_components": len(set(comp_ids)),
        "summary": summary,
        "elapsed_sec": float(time.time() - t0),
    }
    out_json = OUT_DIR / f"ckg_presage_reweight_{dataset}.json"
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
