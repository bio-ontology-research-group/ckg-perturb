"""Confirmatory Evaluation (Step 3): PRESAGE (KRR & NN) + Ontology-Typed GO-Plus CKG Plug-in.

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
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

ORIX_BASE = Path("/mnt/data/u/hohndor/ckg_perturb")
DATA_ROOT = ORIX_BASE / "data"
PRESAGE_CACHE = ORIX_BASE / "presage_cache/cache"
GO_PLUS_2025 = DATA_ROOT / "go/go-plus-2025-10-10-elk.json"
GO_PLUS_2023 = DATA_ROOT / "go/go-plus-2023-11-15-elk.json"
GAF = DATA_ROOT / "complexes/goa_human.gaf.gz"
CPX = DATA_ROOT / "complexes/complexportal_9606.tsv"
OMNI = DATA_ROOT / "omnipath/omnipath_interactions.tsv"

import ckg_perturb.datasets as ds_mod
ds_mod.GEARS_DIR = DATA_ROOT / "gears_pert_data"
ds_mod.PERT_DIR = DATA_ROOT / "perturbseq"
ds_mod.NADIG_DIR = DATA_ROOT / "nadig"

from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import (
    PerturbFold,
    load_replogle_gears,
    load_nadig_outer_folds,
    load_replogle_gwps_outer_folds,
)
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
)
from scripts.orix_presage_benchmark import (
    MSIGDB_GO_FILES,
    KNOWLEDGE_35_FILES,
    EXPERIMENTAL_5_FILES,
    load_presage_embeddings,
    train_and_predict_presage_nn,
    cosine_kernel_from_dense,
    eval_presage_krr,
)

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def load_confirmatory_folds(dataset: str):
    if dataset == "replogle_k562_essential":
        return [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)], OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    if dataset == "replogle_rpe1_essential":
        return [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)], OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    if dataset == "nadig_hepg2":
        return load_nadig_outer_folds("hepg2", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
    if dataset == "nadig_jurkat":
        return load_nadig_outer_folds("jurkat", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
    if dataset == "replogle_k562_gwps":
        return load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208), OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    raise ValueError(f"Unknown dataset: {dataset}")


def run_dataset(dataset: str, seeds: List[int], device: str, mode: str, out_dir: Path) -> Dict:
    t0 = time.time()
    print(f"\n=== CONFIRMATORY PRESAGE ({mode}) on {dataset} (device={device}, seeds={seeds}) ===", flush=True)
    folds, ckg = load_confirmatory_folds(dataset)

    all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    u2i = {g: i for i, g in enumerate(all_u_genes)}
    all_files = sorted(set(KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES))
    emb_u = load_presage_embeddings(all_u_genes, all_files)
    kern_u = {k: cosine_kernel_from_dense(v) for k, v in emb_u.items()}
    print(f"Loaded {len(emb_u)} PRESAGE Zenodo embeddings for {len(all_u_genes)} unique genes ({time.time() - t0:.1f}s)", flush=True)

    blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)
    ckg_block_names = ("complex", "goplus_enriched_dir", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned")

    # Prepare per-fold aligned gene lists, CKG embeddings/kernels, and strata masks
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    fold_pack = []

    for f_i, fl in enumerate(folds):
        all_g = list(fl.train_genes) + list(fl.eval_genes)
        idx_u = np.array([u2i[g] for g in all_g], dtype=np.int64)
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

        # Fit VI weights strictly on training fold genes (zero test leakage!)
        embs_f, kerns_f = [], []
        for b in ckg_block_names:
            Xb, _ = build_feature_matrix(all_g, blks_u[b], tr_idx, min_train_df=2, max_train_df=250)
            _, wb = version_invariant_kernel_loo(Xb[tr_idx], fl.D_train_full, power=1.0, with_idf=True)
            Kb = apply_weighted_kernel(Xb, wb)
            kerns_f.append(Kb)
            sw = np.sqrt(np.maximum(wb, 0.0))
            Xw = Xb * sw[None, :]
            nrm = np.linalg.norm(Xw, axis=1, keepdims=True)
            Xn = np.where(nrm > 1e-12, Xw / np.maximum(nrm, 1e-12), 0.0).astype(np.float32)
            if Xn.shape[1] > 0:
                embs_f.append(Xn)
        fold_pack.append({
            "fold": fl,
            "all_g": all_g,
            "idx_u": idx_u,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "Y_all": Y_all,
            "mu_tr": mu_tr,
            "top_readouts": top_readouts,
            "ckg_embs": embs_f,
            "ckg_kerns": kerns_f,
        })

    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
    }

    tiers = [
        ("PRESAGE_MSigDB_GO", [f for f in MSIGDB_GO_FILES if f in emb_u], False, False),
        ("PRESAGE_MSigDB_GO_plus_CKG", [f for f in MSIGDB_GO_FILES if f in emb_u], True, False),
        ("PRESAGE_Knowledge_35", [f for f in KNOWLEDGE_35_FILES if f in emb_u], False, False),
        ("PRESAGE_Knowledge_35_plus_CKG", [f for f in KNOWLEDGE_35_FILES if f in emb_u], True, False),
        ("PRESAGE_Knowledge_35_plus_CKG_selfDO", [f for f in KNOWLEDGE_35_FILES if f in emb_u], True, True),
        ("PRESAGE_Full_40", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], False, False),
        ("PRESAGE_Full_40_plus_CKG", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], True, False),
        ("PRESAGE_Full_40_plus_CKG_selfDO", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], True, True),
    ]

    rows: List[Dict] = []
    nn_cache: Dict[str, List[List[np.ndarray]]] = {}  # base_key -> list[seed] of list[fold] pred_va

    for tname, flist, add_ckg, self_do in tiers:
        if mode in ("nn", "both"):
            base_k = tname.replace("_selfDO", "")
            if base_k in nn_cache:
                seed_fold_preds = nn_cache[base_k]
            else:
                seed_fold_preds = []
                for sd in seeds:
                    f_preds = []
                    for fp in fold_pack:
                        src_list = [emb_u[f][fp["idx_u"]] for f in flist] + (fp["ckg_embs"] if add_ckg else [])
                        p_va = train_and_predict_presage_nn(
                            src_list, fp["tr_idx"], fp["va_idx"], fp["Y_all"], seed=sd, device=device
                        )
                        f_preds.append(p_va)
                    seed_fold_preds.append(f_preds)
                nn_cache[base_k] = seed_fold_preds

            # Per-seed per-fold evaluation (matches run_confirmatory_ckg.py 1-to-1!)
            seed_m_cats = []
            adj_seed_folds = []
            for f_preds in seed_fold_preds:
                per_m = {mk: [] for mk in METRIC_KEYS}
                adj_f = []
                for fp, p_raw in zip(fold_pack, f_preds):
                    p = p_raw.copy()
                    if self_do:
                        p = apply_self_knockdown_intervention(
                            p, fp["fold"].eval_genes, fp["top_readouts"], fp["fold"].train_genes, fp["fold"].D_train_top
                        )
                    adj_f.append(p)
                    m = evaluate_predictions(p, fp["fold"].D_eval_top, fp["mu_tr"])
                    for mk in METRIC_KEYS:
                        per_m[mk].append(m[mk])
                adj_seed_folds.append(adj_f)
                seed_m_cats.append({mk: np.concatenate(per_m[mk]) for mk in METRIC_KEYS})

            # Seed-averaged per-perturbation metric vectors + ensemble per-fold evaluation
            avg_m_cat = {mk: np.mean([sm[mk] for sm in seed_m_cats], axis=0) for mk in METRIC_KEYS}
            ens_per_m = {mk: [] for mk in METRIC_KEYS}
            for fi, fp in enumerate(fold_pack):
                p_ens = np.mean([adj_seed_folds[si][fi] for si in range(len(seeds))], axis=0)
                me = evaluate_predictions(p_ens, fp["fold"].D_eval_top, fp["mu_tr"])
                for mk in METRIC_KEYS:
                    ens_per_m[mk].append(me[mk])
            ens_m_cat = {mk: np.concatenate(ens_per_m[mk]) for mk in METRIC_KEYS}

            for mk in METRIC_KEYS:
                npz_payload[f"NN_{tname}__{mk}"] = avg_m_cat[mk]
                npz_payload[f"NN_{tname}_ens__{mk}"] = ens_m_cat[mk]

            per_seed_s = [(summarize_metrics(sm), summarize_metrics(sm, no_cpx_arr)) for sm in seed_m_cats]
            mean_all = {k: float(np.mean([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            std_all = {k: float(np.std([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            mean_nc = {k: float(np.mean([ps[1][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            ens_all = summarize_metrics(ens_m_cat)
            ens_nc = summarize_metrics(ens_m_cat, no_cpx_arr)
            print(
                f"  [{dataset:24s}] NN:{tname:36s} | r_sys={mean_all['r_sys']:.4f}±{std_all['r_sys']:.4f} "
                f"r_s20={mean_all['r_sys20']:.4f} r_d={mean_all['r_delta']:.4f} cent={mean_all['centroid_acc']:.4f} "
                f"retr={mean_all['retrieval']:.4f} L2={mean_all['l2']:.3f} top20MSE={mean_all['top20_mse']:.4f} | "
                f"noCPX r_sys={mean_nc['r_sys']:.4f}",
                flush=True,
            )
            rows.append({
                "dataset": dataset,
                "model": "PRESAGE_NN",
                "variant": tname,
                "seeds": seeds,
                "mean_all": mean_all,
                "std_all": std_all,
                "mean_no_cpx": mean_nc,
                "ens_all": ens_all,
                "ens_no_cpx": ens_nc,
            })

        if mode in ("krr", "both"):
            per_m = {mk: [] for mk in METRIC_KEYS}
            for fp in fold_pack:
                iu = fp["idx_u"]
                k_list = [kern_u[f][np.ix_(iu, iu)] for f in flist]
                if add_ckg:
                    K_ckg = (
                        1.0 * fp["ckg_kerns"][0]
                        + 0.7 * fp["ckg_kerns"][1]
                        + 0.35 * fp["ckg_kerns"][2]
                        + 0.25 * fp["ckg_kerns"][3]
                        + 0.20 * fp["ckg_kerns"][4]
                    ) / 2.5
                    K_pre = sum(k_list) / float(len(k_list))
                    p_va = eval_presage_krr([K_pre, K_ckg], fp["tr_idx"], fp["va_idx"], fp["Y_all"])
                else:
                    p_va = eval_presage_krr(k_list, fp["tr_idx"], fp["va_idx"], fp["Y_all"])
                if self_do:
                    p_va = apply_self_knockdown_intervention(
                        p_va, fp["fold"].eval_genes, fp["top_readouts"], fp["fold"].train_genes, fp["fold"].D_train_top
                    )
                m = evaluate_predictions(p_va, fp["fold"].D_eval_top, fp["mu_tr"])
                for mk in METRIC_KEYS:
                    per_m[mk].append(m[mk])
            m_cat = {mk: np.concatenate(per_m[mk]) for mk in METRIC_KEYS}
            for mk in METRIC_KEYS:
                npz_payload[f"KRR_{tname}__{mk}"] = m_cat[mk]
            sa = summarize_metrics(m_cat)
            snc = summarize_metrics(m_cat, no_cpx_arr)
            print(
                f"  [{dataset:24s}] KR:{tname:36s} | r_sys={sa['r_sys']:.4f} r_s20={sa['r_sys20']:.4f} "
                f"r_d={sa['r_delta']:.4f} cent={sa['centroid_acc']:.4f} retr={sa['retrieval']:.4f} "
                f"L2={sa['l2']:.3f} top20MSE={sa['top20_mse']:.4f} | noCPX r_sys={snc['r_sys']:.4f}",
                flush=True,
            )
            rows.append({
                "dataset": dataset,
                "model": "PRESAGE_KRR",
                "variant": tname,
                "mean_all": sa,
                "mean_no_cpx": snc,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"presage_{mode}_confirmatory_{dataset}.json"
    out_npz = out_dir / f"presage_{mode}_confirmatory_{dataset}_per_pert.npz"
    out_json.write_text(json.dumps({
        "dataset": dataset,
        "mode": mode,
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
    ap.add_argument("--mode", default="both", choices=["krr", "nn", "both"])
    ap.add_argument("--out-dir", type=Path, default=ORIX_BASE / "results/confirmatory")
    args = ap.parse_args()
    run_dataset(args.dataset, args.seeds, args.device, args.mode, args.out_dir)


if __name__ == "__main__":
    main()
