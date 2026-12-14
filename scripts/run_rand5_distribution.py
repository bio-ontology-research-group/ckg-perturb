"""Round 7 multi-seed random 5-block partition distribution (R7.6) and asserted-only
go-basic vs ELK-classified GO-Plus hierarchy ablation (R7.5).

Draws N=20 independent block-size-matched randomized 5-block partitions (seeds
20261213..20261232) preserving exact feature content, exact per-block feature counts,
block L2-normalization, and 5-weight MKL tuning capacity, reporting where OWL-RO (MSE)
falls across r_sys_orth, tie-corrected retrieval, and top-20 MSE. Also evaluates
OWL-RO (MSE) built on asserted-only go-basic.json (no cross-ontology ELK reasoning).

Writes: results/confirmatory/r7_rand5_and_asserted_<dataset>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import load_replogle_gwps_cpx_ood_folds
from ckg_perturb.metrics import mean_orth_pearson_rows, pearson_rows, retrieval_score, top_k_de_mse
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    idf_cosine_kernel,
    krr_fit_predict,
    make_component_grouped_inner_splits,
    make_random_feature_partition,
    optimize_mkl_mse,
)
from ckg_perturb.ontology import OWL_RO_5BLOCKS, OntologyCKG
from scripts.run_fusion_controls import load_dataset_and_ckg
from scripts.run_hct116_prospective import load_orion_hct116
from scripts.run_orion_prospective import load_orion_hek293t

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"


def _build_idf_family(all_g, n_tr, blks, block_names, inner_splits):
    tr_idx = np.arange(n_tr)
    K_full = {}
    for b in block_names:
        X, _ = build_feature_matrix(all_g, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        K_full[b] = idf_cosine_kernel(X, tr_idx) if X.shape[1] > 0 else np.zeros((len(all_g), len(all_g)))
    fold_Ks = []
    for itr, iva in inner_splits:
        o_tr = np.ones(len(itr), dtype=np.float64)
        o_va = np.ones(len(iva), dtype=np.float64)
        fk = {}
        for b in block_names:
            X, _ = build_feature_matrix(all_g[:n_tr], blks[b], itr, min_train_df=2, max_train_df=250)
            Kb = idf_cosine_kernel(X, itr) if X.shape[1] > 0 else np.zeros((n_tr, n_tr))
            fk[b] = (Kb[np.ix_(itr, itr)], Kb[np.ix_(iva, itr)], o_tr, o_va)
        fold_Ks.append(fk)
    return K_full, fold_Ks


def _eval_block_family_mse(fold_specs, ckg_ref, blks, block_names, is_ood: bool, is_orion: bool) -> Dict[str, np.ndarray]:
    orth_l, rsys_l, mse_l, retr_l = [], [], [], []
    for sp in fold_specs:
        tr_g, te_g = sp["train_genes"], sp["eval_genes"]
        all_g = tr_g + te_g
        n_tr = len(tr_g)
        D_tr, D_te = sp["D_train_top"].astype(np.float64), sp["D_eval_top"].astype(np.float64)
        tr_mean = D_tr.mean(axis=0)
        if is_ood:
            inner_splits, _ = make_component_grouped_inner_splits(
                tr_g, ckg_ref.gene_complexes, ckg_ref.complex_members, n_splits=3, seed=sp["inner_seed"]
            )
        elif is_orion:
            irng = np.random.default_rng(sp["inner_seed"])
            iperm = irng.permutation(n_tr)
            ichunks = np.array_split(iperm, 3)
            inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ichunks]
        else:
            irng = np.random.default_rng(sp["inner_seed"])
            iperm = irng.permutation(n_tr)
            inner_splits = [
                (np.concatenate([iperm[j::3] for j in range(3) if j != k]), iperm[k::3])
                for k in range(3)
            ]

        K_full, fold_Ks = _build_idf_family(all_g, n_tr, blks, block_names, inner_splits)
        w, alpha = optimize_mkl_mse(inner_splits, fold_Ks, D_tr, block_names)
        K_comb = combine_kernels(K_full, w, cos_norm=False)
        pred = krr_fit_predict(K_comb[:n_tr, :n_tr], K_comb[n_tr:, :n_tr], D_tr, alpha)
        pred_do = apply_self_knockdown_intervention(pred, te_g, sp["top_readouts"], tr_g, D_tr)
        mu = np.tile(tr_mean, (len(te_g), 1))
        orth_l.append(mean_orth_pearson_rows(pred_do, D_te, mu))
        rsys_l.append(pearson_rows(pred_do - mu, D_te - mu))
        mse_l.append(top_k_de_mse(pred_do, D_te, k=20))
        retr_l.append(retrieval_score(pred_do, D_te))
    return {
        "r_sys_orth": np.concatenate(orth_l),
        "r_sys": np.concatenate(rsys_l),
        "top20_mse": np.concatenate(mse_l),
        "retrieval": np.concatenate(retr_l),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=20261213)
    ap.add_argument("--pre2022", action="store_true", help="Use pre-June-2022 GO-Plus + GAF on Replogle screens.")
    ap.add_argument("--skip-owl-ref", action="store_true", help="Load OWL-RO (MSE) metrics from saved per-pert NPZ instead of recomputing.")
    ap.add_argument("--skip-asserted", action="store_true", help="Skip asserted go-basic ablation (for seed-only chunks).")
    ap.add_argument("--tag", type=str, default="", help="Optional output filename suffix (e.g. part1).")
    ap.add_argument("--orion-dir", type=Path, default=PATHS.data_root / "orion" / "preprocessed")
    args = ap.parse_args()
    t0 = time.time()
    ds = args.dataset
    is_ood = ds == "replogle_k562_gwps_cpx_ood"
    is_replogle = ds.startswith("replogle_")
    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    go_dir = PATHS.go_plus_2025.parent

    if ds in ("orion_hek293t", "orion_hct116"):
        pert_genes, readout_top, _Df, D_top, _ = (
            load_orion_hek293t(args.orion_dir) if ds == "orion_hek293t" else load_orion_hct116(args.orion_dir)
        )
        ckg = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True)
        go_basic_p = go_dir / "go-basic-2023-11-15.json"
        gaf_cut = "20231231"
        rng = np.random.default_rng(20261212)
        perm = rng.permutation(len(pert_genes))
        fold_bins = [np.sort(c) for c in np.array_split(perm, 5)]
        fold_specs = [
            {
                "fold_i": fi,
                "train_genes": [pert_genes[i] for i in np.setdiff1d(np.arange(len(pert_genes)), fold_bins[fi])],
                "eval_genes": [pert_genes[i] for i in fold_bins[fi]],
                "top_readouts": list(readout_top),
                "D_train_top": D_top[np.setdiff1d(np.arange(len(pert_genes)), fold_bins[fi])],
                "D_eval_top": D_top[fold_bins[fi]],
                "untouched": True,
                "inner_seed": 20261212 + fi,
            }
            for fi in range(5)
        ]
    elif is_ood:
        go_p = (go_dir / "go-plus-2022-05-16.json") if args.pre2022 else PATHS.go_plus_2025
        gaf_cut = "20220531" if args.pre2022 else None
        go_basic_p = go_dir / ("go-basic-2022-05-16.json" if args.pre2022 else "go-basic-2023-11-15.json")
        # Always construct OOD folds using pinned Complex Portal components (same across ontology dates)
        ckg_split = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True)
        folds = load_replogle_gwps_cpx_ood_folds(ckg_split, strong_only=True, allow_test=True, seed=20261208)
        ckg = OntologyCKG.load(go_p, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff=gaf_cut, include_ldefs=True)
        fold_specs = [
            {
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            }
            for fi, fl in enumerate(folds)
        ]
    else:
        folds, ckg_def = load_dataset_and_ckg(ds)
        if is_replogle and args.pre2022:
            gaf_cut = "20220531"
            ckg = OntologyCKG.load(go_dir / "go-plus-2022-05-16.json", PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff=gaf_cut, include_ldefs=True)
            go_basic_p = go_dir / "go-basic-2022-05-16.json"
        else:
            gaf_cut = "20231231" if ds.startswith("nadig_") else None
            ckg = ckg_def
            go_basic_p = go_dir / "go-basic-2023-11-15.json"
        fold_specs = [
            {
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            }
            for fi, fl in enumerate(folds)
        ]

    all_u = sorted({g for sp in fold_specs for g in (sp["train_genes"] + sp["eval_genes"])})
    unt_mask = np.concatenate([np.full(len(sp["eval_genes"]), sp["untouched"], dtype=bool) for sp in fold_specs])

    is_orion = ds in ("orion_hek293t", "orion_hct116")
    # 1. OWL-RO (MSE) reference on this exact ontology snapshot
    blks_owl = ckg.extract_owl_ro_blocks(all_u)
    owl_sizes = [len({f for g in all_u for f in blks_owl[b].get(g, {})}) for b in OWL_RO_5BLOCKS]
    print(f"[{ds}] pre2022={args.pre2022} | OWL-RO block sizes={owl_sizes}", flush=True)
    if args.skip_owl_ref:
        ref_tag = "_pre2022" if (is_replogle and args.pre2022) else ""
        ref_npz = OUT_DIR / f"ckg_owl_dmorth{ref_tag}_{ds}_per_pert.npz"
        z_ref = np.load(ref_npz, allow_pickle=True)
        owl_res = {
            mk: z_ref[f"owl_ro_5blk_mse_selfDO__{mk}"].astype(np.float64)
            for mk in ("r_sys_orth", "r_sys", "top20_mse", "retrieval")
        }
        print(f"  [loaded OWL-RO ref from {ref_npz.name}] unt orth={owl_res['r_sys_orth'][unt_mask].mean():.4f}", flush=True)
    else:
        owl_res = _eval_block_family_mse(fold_specs, ckg, blks_owl, list(OWL_RO_5BLOCKS), is_ood=is_ood, is_orion=is_orion)

    # 2. Asserted-only go-basic hierarchy ablation (R7.5: no cross-ontology ELK reasoning, no logicalDefinitionAxioms)
    asserted_res = None
    if (not args.skip_asserted) and go_basic_p.exists():
        ckg_basic = OntologyCKG.load(go_basic_p, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff=gaf_cut, include_ldefs=False)
        blks_basic = ckg_basic.extract_owl_ro_blocks(all_u)
        asserted_res = _eval_block_family_mse(fold_specs, ckg, blks_basic, list(OWL_RO_5BLOCKS), is_ood=is_ood, is_orion=is_orion)
        print(
            f"  [R7.5 asserted go-basic] unt orth={asserted_res['r_sys_orth'][unt_mask].mean():.4f} "
            f"vs ELK OWL-RO={owl_res['r_sys_orth'][unt_mask].mean():.4f} "
            f"(all: {asserted_res['r_sys_orth'].mean():.4f} vs {owl_res['r_sys_orth'].mean():.4f})",
            flush=True,
        )

    # 3. N independent block-size-matched randomized 5-block partitions (R7.6)
    seed_rows = []
    for k in range(args.n_seeds):
        sd = args.seed_start + k
        rand_blks = make_random_feature_partition(
            all_u, blks_owl["flat_owl_ro_concat"], n_groups=len(OWL_RO_5BLOCKS), seed=sd, block_sizes=owl_sizes
        )
        r_names = sorted(rand_blks.keys())
        r_res = _eval_block_family_mse(fold_specs, ckg, rand_blks, r_names, is_ood=is_ood, is_orion=is_orion)
        row = {"seed": sd}
        for sl_lbl, sm in (("untouched", unt_mask), ("all", np.ones(len(unt_mask), dtype=bool))):
            row[sl_lbl] = {mk: float(np.mean(r_res[mk][sm])) for mk in ("r_sys_orth", "r_sys", "top20_mse", "retrieval")}
        seed_rows.append(row)
        print(
            f"  seed {k+1:2d}/{args.n_seeds} ({sd}): unt orth={row['untouched']['r_sys_orth']:.4f} "
            f"retr={row['untouched']['retrieval']:.4f} mse={row['untouched']['top20_mse']:.4f}",
            flush=True,
        )

    def _summarize_dist(sl_lbl: str) -> Dict:
        sm = unt_mask if sl_lbl == "untouched" else np.ones(len(unt_mask), dtype=bool)
        out_s = {}
        for mk, higher_better in (("r_sys_orth", True), ("retrieval", True), ("top20_mse", False)):
            owl_v = float(np.mean(owl_res[mk][sm]))
            vals = np.array([r[sl_lbl][mk] for r in seed_rows], dtype=np.float64)
            n_beaten = int(np.sum(owl_v > vals)) if (len(vals) and higher_better) else (int(np.sum(owl_v < vals)) if len(vals) else 0)
            out_s[mk] = {
                "owl_ro": owl_v,
                "asserted_go_basic": float(np.mean(asserted_res[mk][sm])) if asserted_res is not None else None,
                "rand_mean": float(np.mean(vals)) if len(vals) else None,
                "rand_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "rand_median": float(np.median(vals)) if len(vals) else None,
                "rand_min": float(np.min(vals)) if len(vals) else None,
                "rand_max": float(np.max(vals)) if len(vals) else None,
                "n_seeds_beaten": n_beaten,
                "n_seeds": int(len(vals)),
                "delta_vs_rand_mean": float(owl_v - np.mean(vals)) if len(vals) else None,
            }
        return out_s

    tag_suf = ("_pre2022" if (is_replogle and args.pre2022) else "") + (f"_{args.tag}" if args.tag else "")
    payload = {
        "dataset": ds,
        "pre2022": bool(is_replogle and args.pre2022),
        "n_seeds": args.n_seeds,
        "seed_start": args.seed_start,
        "owl_block_sizes": owl_sizes,
        "summary_untouched": _summarize_dist("untouched"),
        "summary_all": _summarize_dist("all"),
        "per_seed": seed_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / f"r7_rand5_and_asserted_{ds}{tag_suf}.json"
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
