"""Confirmatory Evaluation (Step 4): Exact Unmodified TxPert (Exphormer-MG) Reproduction
and Ontology-Typed GO-Plus CKG Plug-in Upgrade.

Implements CONFIRMATORY_CONTRACT.json v1.0.0 across all 5 confirmatory test benchmarks:
  - replogle_k562_essential (official GEARS split['test'], seeds 1 & 2)
  - replogle_rpe1_essential (official GEARS split['test'], seeds 1 & 2)
  - nadig_hepg2 (5 outer test folds 0..4, pre-May-2024 GO-Plus + GAF <= 20231231)
  - nadig_jurkat (5 outer test folds 0..4, pre-May-2024 GO-Plus + GAF <= 20231231)
  - replogle_k562_gwps (5 outer test folds 0..4, strong perturbations)

Saves summary JSON and per-perturbation NPZ aligned 1-to-1 with ckg_confirmatory_<ds>_per_pert.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

ORIX_BASE = Path("/mnt/data/u/hohndor/ckg_perturb")
TXPERT_REPO = ORIX_BASE / "repos/TxPert"
DATA_ROOT = ORIX_BASE / "data"
GO_PLUS_2025 = DATA_ROOT / "go/go-plus-2025-10-10-elk.json"
GO_PLUS_2023 = DATA_ROOT / "go/go-plus-2023-11-15-elk.json"
GAF = DATA_ROOT / "complexes/goa_human.gaf.gz"
CPX = DATA_ROOT / "complexes/complexportal_9606.tsv"
OMNI = DATA_ROOT / "omnipath/omnipath_interactions.tsv"

sys.path.insert(0, str(TXPERT_REPO))

import ckg_perturb.datasets as ds_mod
ds_mod.GEARS_DIR = DATA_ROOT / "gears_pert_data"
ds_mod.PERT_DIR = DATA_ROOT / "perturbseq"
ds_mod.NADIG_DIR = DATA_ROOT / "nadig"

from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import (
    load_replogle_gears,
    load_nadig_outer_folds,
    load_replogle_gwps_outer_folds,
)
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    apply_self_knockdown_intervention,
    curveball_shuffle_features,
)
from scripts.orix_txpert_benchmark import (
    kernel_to_pyg_top_k,
    load_txpert_static_graph,
    train_and_predict_txpert,
)

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def load_confirmatory_folds(dataset: str):
    if dataset in ("replogle_k562_essential", "replogle_rpe1_essential"):
        return [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)], OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    if dataset == "nadig_hepg2":
        return load_nadig_outer_folds("hepg2", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
    if dataset == "nadig_jurkat":
        return load_nadig_outer_folds("jurkat", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
    if dataset == "replogle_k562_gwps":
        return load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208), OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    raise ValueError(f"Unknown dataset: {dataset}")


def run_dataset(dataset: str, seeds: List[int], device: str, out_dir: Path) -> Dict:
    t0 = time.time()
    print(f"\n=== CONFIRMATORY TxPert on {dataset} (device={device}, seeds={seeds}) ===", flush=True)
    folds, ckg = load_confirmatory_folds(dataset)

    all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)
    ckg_block_names = ("complex", "goplus_enriched_dir", "goplus_sharp_bridge", "reg1_goplus_unsigned", "tax_go", "goplus_ext")
    shuf_u = {k: curveball_shuffle_features(all_u_genes, blks_u[k], seed=20261208 + i) for i, k in enumerate(ckg_block_names)}

    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    fold_pack = []

    for f_i, fl in enumerate(folds):
        all_g = list(fl.train_genes) + list(fl.eval_genes)
        n_tr = len(fl.train_genes)
        tr_idx = np.arange(n_tr)
        va_idx = np.arange(n_tr, len(all_g))
        Y_all = np.vstack([fl.D_train_top, fl.D_eval_top])
        mu_tr = fl.D_train_top.mean(axis=0)
        top_readouts = [fl.readout_genes[i] for i in fl.top_idx]

        tr_set = set(fl.train_genes)
        for g in fl.eval_genes:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
        eval_genes_all.extend(fl.eval_genes)
        fold_ids_all.extend([f_i] * len(fl.eval_genes))

        # Static TxPert shipped graphs on this fold's gene order
        g_go_untyped = load_txpert_static_graph(TXPERT_REPO / "data/graphs/go/go_top_50.csv", all_g, top_k=20, norm_weights=False)
        g_string = load_txpert_static_graph(TXPERT_REPO / "data/graphs/string/v11.5.parquet", all_g, top_k=20, norm_weights=True)

        # Fold-specific VI-weighted CKG & shuffled PyG graphs (fit strictly on training fold!)
        Ks, Ks_sh = {}, {}
        for b in ckg_block_names:
            Xb, _ = build_feature_matrix(all_g, blks_u[b], tr_idx, min_train_df=2, max_train_df=250)
            _, wb = version_invariant_kernel_loo(Xb[tr_idx], fl.D_train_full, power=1.0, with_idf=True)
            Ks[b] = apply_weighted_kernel(Xb, wb)

            Xbs, _ = build_feature_matrix(all_g, shuf_u[b], tr_idx, min_train_df=2, max_train_df=250)
            _, wbs = version_invariant_kernel_loo(Xbs[tr_idx], fl.D_train_full, power=1.0, with_idf=True)
            Ks_sh[b] = apply_weighted_kernel(Xbs, wbs)

        K_ckg_union = (
            1.0 * Ks["complex"]
            + 0.7 * Ks["goplus_enriched_dir"]
            + 0.35 * Ks["tax_go"]
            + 0.25 * Ks["goplus_sharp_bridge"]
            + 0.20 * Ks["reg1_goplus_unsigned"]
            + 0.15 * Ks["goplus_ext"]
        )
        K_sh_union = (
            1.0 * Ks_sh["complex"]
            + 0.7 * Ks_sh["goplus_enriched_dir"]
            + 0.35 * Ks_sh["tax_go"]
            + 0.25 * Ks_sh["goplus_sharp_bridge"]
            + 0.20 * Ks_sh["reg1_goplus_unsigned"]
            + 0.15 * Ks_sh["goplus_ext"]
        )
        ckg_sub = {
            "ckg_union": kernel_to_pyg_top_k(K_ckg_union, top_k=20),
            "complex": kernel_to_pyg_top_k(Ks["complex"], top_k=20),
            "goplus_dir": kernel_to_pyg_top_k(Ks["goplus_enriched_dir"], top_k=20),
            "goplus_bridge": kernel_to_pyg_top_k(Ks["goplus_sharp_bridge"], top_k=20),
            "goplus_reg": kernel_to_pyg_top_k(Ks["reg1_goplus_unsigned"], top_k=20),
            "tax_go": kernel_to_pyg_top_k(Ks["tax_go"], top_k=20),
        }
        shuf_sub = {
            "ckg_union": kernel_to_pyg_top_k(K_sh_union, top_k=20),
            "complex": kernel_to_pyg_top_k(Ks_sh["complex"], top_k=20),
            "goplus_dir": kernel_to_pyg_top_k(Ks_sh["goplus_enriched_dir"], top_k=20),
            "goplus_bridge": kernel_to_pyg_top_k(Ks_sh["goplus_sharp_bridge"], top_k=20),
            "goplus_reg": kernel_to_pyg_top_k(Ks_sh["reg1_goplus_unsigned"], top_k=20),
            "tax_go": kernel_to_pyg_top_k(Ks_sh["tax_go"], top_k=20),
        }
        fold_pack.append({
            "fold": fl,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "Y_all": Y_all,
            "mu_tr": mu_tr,
            "top_readouts": top_readouts,
            "g_go": g_go_untyped,
            "g_string": g_string,
            "ckg_sub": ckg_sub,
            "shuf_sub": shuf_sub,
        })

    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
    }

    variants = [
        ("TxPert_GO_untyped", lambda fp: {"go": fp["g_go"]}, False),
        ("TxPert_CKG_only", lambda fp: fp["ckg_sub"], False),
        ("TxPert_CKG_only_selfDO", lambda fp: fp["ckg_sub"], True),
        ("TxPert_Shuffled_CKG", lambda fp: fp["shuf_sub"], False),
        ("TxPert_STRING_only", lambda fp: {"string": fp["g_string"]}, False),
        ("TxPert_MG_STRING_untypedGO", lambda fp: {"string": fp["g_string"], "go": fp["g_go"]}, False),
        ("TxPert_MG_STRING_CKG", lambda fp: {"string": fp["g_string"], **fp["ckg_sub"]}, False),
        ("TxPert_MG_STRING_CKG_selfDO", lambda fp: {"string": fp["g_string"], **fp["ckg_sub"]}, True),
    ]

    raw_cache: Dict[str, List[List[np.ndarray]]] = {}
    rows: List[Dict] = []

    for vname, gfn, do_self in variants:
        base_k = vname.replace("_selfDO", "")
        if base_k in raw_cache:
            seed_fold_preds = raw_cache[base_k]
        else:
            seed_fold_preds = []
            for sd in seeds:
                f_preds = []
                for fp in fold_pack:
                    p_va = train_and_predict_txpert(gfn(fp), fp["tr_idx"], fp["va_idx"], fp["Y_all"], seed=sd, device=device)
                    f_preds.append(p_va)
                seed_fold_preds.append(f_preds)
            raw_cache[base_k] = seed_fold_preds

        seed_m_cats = []
        adj_seed_folds = []
        for f_preds in seed_fold_preds:
            per_m = {mk: [] for mk in METRIC_KEYS}
            adj_f = []
            for fp, p_raw in zip(fold_pack, f_preds):
                p = p_raw.copy()
                if do_self:
                    p = apply_self_knockdown_intervention(
                        p, fp["fold"].eval_genes, fp["top_readouts"], fp["fold"].train_genes, fp["fold"].D_train_top
                    )
                adj_f.append(p)
                m = evaluate_predictions(p, fp["fold"].D_eval_top, fp["mu_tr"])
                for mk in METRIC_KEYS:
                    per_m[mk].append(m[mk])
            adj_seed_folds.append(adj_f)
            seed_m_cats.append({mk: np.concatenate(per_m[mk]) for mk in METRIC_KEYS})

        avg_m_cat = {mk: np.mean([sm[mk] for sm in seed_m_cats], axis=0) for mk in METRIC_KEYS}
        ens_per_m = {mk: [] for mk in METRIC_KEYS}
        for fi, fp in enumerate(fold_pack):
            p_ens = np.mean([adj_seed_folds[si][fi] for si in range(len(seeds))], axis=0)
            me = evaluate_predictions(p_ens, fp["fold"].D_eval_top, fp["mu_tr"])
            for mk in METRIC_KEYS:
                ens_per_m[mk].append(me[mk])
        ens_m_cat = {mk: np.concatenate(ens_per_m[mk]) for mk in METRIC_KEYS}

        for mk in METRIC_KEYS:
            npz_payload[f"{vname}__{mk}"] = avg_m_cat[mk]
            npz_payload[f"{vname}_ens__{mk}"] = ens_m_cat[mk]

        per_seed_s = [(summarize_metrics(sm), summarize_metrics(sm, no_cpx_arr)) for sm in seed_m_cats]
        mean_all = {k: float(np.mean([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        std_all = {k: float(np.std([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        mean_nc = {k: float(np.mean([ps[1][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        ens_all = summarize_metrics(ens_m_cat)
        ens_nc = summarize_metrics(ens_m_cat, no_cpx_arr)
        print(
            f"  [{dataset:24s}] {vname:28s} | r_sys={mean_all['r_sys']:.4f}±{std_all['r_sys']:.4f} "
            f"r_s20={mean_all['r_sys20']:.4f} r_d={mean_all['r_delta']:.4f} cent={mean_all['centroid_acc']:.4f} "
            f"retr={mean_all['retrieval']:.4f} L2={mean_all['l2']:.3f} top20MSE={mean_all['top20_mse']:.4f} | "
            f"noCPX r_sys={mean_nc['r_sys']:.4f} (ens r_sys={ens_all['r_sys']:.4f})",
            flush=True,
        )
        rows.append({
            "dataset": dataset,
            "variant": vname,
            "seeds": seeds,
            "mean_all": mean_all,
            "std_all": std_all,
            "mean_no_cpx": mean_nc,
            "ens_all": ens_all,
            "ens_no_cpx": ens_nc,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"txpert_confirmatory_{dataset}.json"
    out_npz = out_dir / f"txpert_confirmatory_{dataset}_per_pert.npz"
    out_json.write_text(json.dumps({
        "dataset": dataset,
        "n_obs": len(eval_genes_all),
        "n_no_cpx": int(no_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": rows,
    }, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    print(f"Saved {out_json} and {out_npz} ({time.time() - t0:.1f}s)", flush=True)
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        choices=["replogle_k562_essential", "replogle_rpe1_essential", "nadig_hepg2", "nadig_jurkat", "replogle_k562_gwps"],
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=ORIX_BASE / "results/confirmatory")
    args = ap.parse_args()
    run_dataset(args.dataset, args.seeds, args.device, args.out_dir)


if __name__ == "__main__":
    main()
