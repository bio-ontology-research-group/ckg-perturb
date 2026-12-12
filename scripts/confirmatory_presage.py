"""PRESAGE (5-head GATPool NN & 3-fold-CV KRR) with leak-free inner-training CKG
blocks, matched top-1000 readout supervision, full factorial on-target shift, and
per-seed provenance.

Protocol:
  - Uses exact published 5-head GATPool (PRESAGE/src/presage.py:412-510) + BatchNorm PathwayMLP.
  - Fits all CKG feature df filters and VI weights strictly on inner_tr (85%) BEFORE early stopping
    on inner_va (15%), using ONLY the 1,000 target readouts (D_train_top[inner_tr]).
  - Replaces fixed-kernel LOO in PRESAGE_KRR with proper 3-fold inner CV refitting VI weights
    strictly inside each inner training fold.
  - Evaluates full factorial self_do (off/on) across all 3 tiers (MSigDB_GO, Knowledge_35, Full_40)
    both native and +CKG (12 variants total).
  - Saves per-seed metric vectors and aligned mean predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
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
)

PATHS = get_paths()
PRESAGE_CACHE = PATHS.presage_cache
GO_PLUS_2025 = PATHS.go_plus_2025
GO_PLUS_2023 = PATHS.go_plus_2023
GAF = PATHS.gaf
CPX = PATHS.complex_portal
OMNI = PATHS.omnipath

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")
CKG_BLOCK_NAMES = ("complex", "goplus_enriched_dir", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned")
CKG_BLOCK_WEIGHTS = (1.0, 0.7, 0.35, 0.25, 0.20)
KRR_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0)


def load_confirmatory_folds(dataset: str):
    omni_p = OMNI if OMNI.exists() else None
    if dataset in ("replogle_k562_essential", "replogle_rpe1_essential"):
        return [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)], OntologyCKG.load(GO_PLUS_2025, GAF, CPX, omni_p)
    if dataset == "nadig_hepg2":
        return load_nadig_outer_folds("hepg2", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, omni_p, gaf_date_cutoff="20231231")
    if dataset == "nadig_jurkat":
        return load_nadig_outer_folds("jurkat", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, omni_p, gaf_date_cutoff="20231231")
    if dataset == "replogle_k562_gwps":
        return load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208), OntologyCKG.load(GO_PLUS_2025, GAF, CPX, omni_p)
    raise ValueError(f"Unknown dataset: {dataset}")


def _fit_ckg_blocks_on_subset(
    all_g: List[str],
    blks_u: Dict[str, Dict[str, Dict[str, float]]],
    fit_idx: np.ndarray,
    D_fit_top: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Fit df filters and VI weights strictly on fit_idx and top-1000 target readouts."""
    embs_f, kerns_f = [], []
    for b in CKG_BLOCK_NAMES:
        Xb, _ = build_feature_matrix(all_g, blks_u[b], fit_idx, min_train_df=2, max_train_df=250)
        _, wb = version_invariant_kernel_loo(Xb[fit_idx], D_fit_top, power=1.0, with_idf=True)
        Kb = apply_weighted_kernel(Xb, wb)
        kerns_f.append(Kb)
        sw = np.sqrt(np.maximum(wb, 0.0))
        Xw = Xb * sw[None, :]
        nrm = np.linalg.norm(Xw, axis=1, keepdims=True)
        Xn = np.where(nrm > 1e-12, Xw / np.maximum(nrm, 1e-12), 0.0).astype(np.float32)
        if Xn.shape[1] > 0:
            embs_f.append(Xn)
    return embs_f, kerns_f


def _combine_ckg_kernels(kerns: List[np.ndarray]) -> np.ndarray:
    return sum(w * k for w, k in zip(CKG_BLOCK_WEIGHTS, kerns)) / float(sum(CKG_BLOCK_WEIGHTS))


def _eval_presage_krr_inner_cv(
    K_pre_full: np.ndarray,
    all_g: List[str],
    blks_u: Dict[str, Dict[str, Dict[str, float]]],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    Y_tr: np.ndarray,
    add_ckg: bool,
    fold_seed: int,
) -> np.ndarray:
    """Leak-free 3-fold inner-CV KRR for PRESAGE (refitting CKG VI strictly inside each inner fold)."""
    n_tr = len(tr_idx)
    rng = np.random.default_rng(fold_seed)
    perm = rng.permutation(n_tr)
    n_inner = 3
    inner_splits = [
        (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
        for f in range(n_inner)
    ]

    oof_preds = {a: np.zeros_like(Y_tr) for a in KRR_ALPHAS}
    for itr, iva in inner_splits:
        K_pre_tr = K_pre_full[np.ix_(itr, itr)]
        K_pre_va = K_pre_full[np.ix_(iva, itr)]
        if add_ckg:
            _, kerns_in = _fit_ckg_blocks_on_subset(all_g[:n_tr], blks_u, itr, Y_tr[itr])
            K_ckg_in = _combine_ckg_kernels(kerns_in)
            K_tr_in = 0.5 * (K_pre_tr + K_ckg_in[np.ix_(itr, itr)])
            K_va_in = 0.5 * (K_pre_va + K_ckg_in[np.ix_(iva, itr)])
        else:
            K_tr_in, K_va_in = K_pre_tr, K_pre_va
        for a in KRR_ALPHAS:
            oof_preds[a][iva] = krr_fit_predict(K_tr_in, K_va_in, Y_tr[itr], a)

    best_a = min(KRR_ALPHAS, key=lambda a: float(np.mean((oof_preds[a] - Y_tr) ** 2)))
    if add_ckg:
        _, kerns_out = _fit_ckg_blocks_on_subset(all_g, blks_u, tr_idx, Y_tr)
        K_ckg_out = _combine_ckg_kernels(kerns_out)
        K_comb = 0.5 * (K_pre_full + K_ckg_out)
    else:
        K_comb = K_pre_full
    return krr_fit_predict(K_comb[np.ix_(tr_idx, tr_idx)], K_comb[np.ix_(va_idx, tr_idx)], Y_tr, best_a)


def run_dataset(dataset: str, seeds: List[int], device: str, mode: str, out_dir: Path) -> Dict:
    t0 = time.time()
    print(f"\n=== CONFIRMATORY v2 PRESAGE (GATPool + 3-fold CV KRR, mode={mode}) on {dataset} (device={device}, seeds={seeds}) ===", flush=True)
    folds, ckg = load_confirmatory_folds(dataset)

    all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    u2i = {g: i for i, g in enumerate(all_u_genes)}

    all_files = sorted(set(MSIGDB_GO_FILES + KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES))
    emb_u = load_presage_embeddings(all_u_genes, all_files)
    kern_u = {f: cosine_kernel_from_dense(M) for f, M in emb_u.items()}
    print(f"  Loaded {len(emb_u)}/{len(all_files)} official PRESAGE Zenodo embeddings ({time.time() - t0:.1f}s)", flush=True)

    blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)

    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    untouched_all: List[bool] = []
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
            untouched_all.append(f_i == 0)
        eval_genes_all.extend(fl.eval_genes)
        fold_ids_all.extend([f_i] * len(fl.eval_genes))

        # Per-seed leak-free inner 85/15 split & inner_tr-only top-1000 VI CKG embeddings!
        seed_inner = {}
        for sd in seeds:
            rng = np.random.default_rng(20261208 + sd)
            perm = rng.permutation(n_tr)
            n_iv = max(16, int(0.15 * n_tr))
            inner_va = tr_idx[perm[:n_iv]]
            inner_tr = tr_idx[perm[n_iv:]]
            embs_in, _ = _fit_ckg_blocks_on_subset(all_g, blks_u, inner_tr, fl.D_train_top[inner_tr])
            seed_inner[sd] = (inner_tr, inner_va, embs_in)

        fold_pack.append({
            "fold_i": f_i,
            "fold": fl,
            "all_g": all_g,
            "idx_u": idx_u,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "Y_all": Y_all,
            "mu_tr": mu_tr,
            "top_readouts": top_readouts,
            "seed_inner": seed_inner,
        })

    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    untouched_arr = np.array(untouched_all, dtype=bool)
    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
        "untouched_mask": untouched_arr,
    }
    pred_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
    }

    tiers = [
        ("PRESAGE_MSigDB_GO", [f for f in MSIGDB_GO_FILES if f in emb_u], False, False),
        ("PRESAGE_MSigDB_GO_selfDO", [f for f in MSIGDB_GO_FILES if f in emb_u], False, True),
        ("PRESAGE_MSigDB_GO_plus_CKG", [f for f in MSIGDB_GO_FILES if f in emb_u], True, False),
        ("PRESAGE_MSigDB_GO_plus_CKG_selfDO", [f for f in MSIGDB_GO_FILES if f in emb_u], True, True),
        ("PRESAGE_Knowledge_35", [f for f in KNOWLEDGE_35_FILES if f in emb_u], False, False),
        ("PRESAGE_Knowledge_35_selfDO", [f for f in KNOWLEDGE_35_FILES if f in emb_u], False, True),
        ("PRESAGE_Knowledge_35_plus_CKG", [f for f in KNOWLEDGE_35_FILES if f in emb_u], True, False),
        ("PRESAGE_Knowledge_35_plus_CKG_selfDO", [f for f in KNOWLEDGE_35_FILES if f in emb_u], True, True),
        ("PRESAGE_Full_40", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], False, False),
        ("PRESAGE_Full_40_selfDO", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], False, True),
        ("PRESAGE_Full_40_plus_CKG", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], True, False),
        ("PRESAGE_Full_40_plus_CKG_selfDO", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_u], True, True),
    ]

    rows: List[Dict] = []
    nn_cache: Dict[str, List[List[np.ndarray]]] = {}
    krr_cache: Dict[str, List[np.ndarray]] = {}

    for tname, flist, add_ckg, self_do in tiers:
        base_k = tname.replace("_selfDO", "")
        if mode in ("nn", "both"):
            if base_k in nn_cache:
                seed_fold_preds = nn_cache[base_k]
            else:
                seed_fold_preds = []
                for sd in seeds:
                    f_preds = []
                    for fp in fold_pack:
                        inner_tr, inner_va, embs_in = fp["seed_inner"][sd]
                        src_list = [emb_u[f][fp["idx_u"]] for f in flist] + (embs_in if add_ckg else [])
                        p_va = train_and_predict_presage_nn(
                            src_list, fp["tr_idx"], fp["va_idx"], fp["Y_all"],
                            seed=sd, device=device, inner_tr=inner_tr, inner_va=inner_va,
                        )
                        f_preds.append(p_va)
                    seed_fold_preds.append(f_preds)
                nn_cache[base_k] = seed_fold_preds

            seed_m_cats = []
            adj_seed_folds = []
            for si, f_preds in enumerate(seed_fold_preds):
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
                sm_cat = {mk: np.concatenate(per_m[mk]) for mk in METRIC_KEYS}
                seed_m_cats.append(sm_cat)
                for mk in METRIC_KEYS:
                    npz_payload[f"NN_{tname}__seed{seeds[si]}__{mk}"] = sm_cat[mk]

            avg_m_cat = {mk: np.mean([sm[mk] for sm in seed_m_cats], axis=0) for mk in METRIC_KEYS}
            ens_per_m = {mk: [] for mk in METRIC_KEYS}
            ens_preds_list = []
            for fi, fp in enumerate(fold_pack):
                p_ens = np.mean([adj_seed_folds[si][fi] for si in range(len(seeds))], axis=0)
                ens_preds_list.append(p_ens.astype(np.float32))
                me = evaluate_predictions(p_ens, fp["fold"].D_eval_top, fp["mu_tr"])
                for mk in METRIC_KEYS:
                    ens_per_m[mk].append(me[mk])
            ens_m_cat = {mk: np.concatenate(ens_per_m[mk]) for mk in METRIC_KEYS}
            pred_payload[f"NN_{tname}__pred_ens"] = np.vstack(ens_preds_list)

            for mk in METRIC_KEYS:
                npz_payload[f"NN_{tname}__{mk}"] = avg_m_cat[mk]
                npz_payload[f"NN_{tname}_ens__{mk}"] = ens_m_cat[mk]

            per_seed_s = [(summarize_metrics(sm), summarize_metrics(sm, no_cpx_arr), summarize_metrics(sm, untouched_arr)) for sm in seed_m_cats]
            mean_all = {k: float(np.mean([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            std_all = {k: float(np.std([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            mean_nc = {k: float(np.mean([ps[1][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            mean_un = {k: float(np.mean([ps[2][k] for ps in per_seed_s])) for k in METRIC_KEYS}
            ens_all = summarize_metrics(ens_m_cat)
            ens_nc = summarize_metrics(ens_m_cat, no_cpx_arr)
            print(
                f"  [{dataset:24s}] NN:{tname:36s} | r_sys={mean_all['r_sys']:.4f}±{std_all['r_sys']:.4f} "
                f"(unt={mean_un['r_sys']:.4f}) r_s20={mean_all['r_sys20']:.4f} top20MSE={mean_all['top20_mse']:.4f}",
                flush=True,
            )
            rows.append({
                "dataset": dataset,
                "model": "PRESAGE_GAT_NN",
                "variant": tname,
                "seeds": seeds,
                "mean_all": mean_all,
                "std_all": std_all,
                "mean_untouched": mean_un,
                "mean_no_cpx": mean_nc,
                "ens_all": ens_all,
                "ens_no_cpx": ens_nc,
            })

        if mode in ("krr", "both"):
            if base_k in krr_cache:
                base_fold_preds = krr_cache[base_k]
            else:
                base_fold_preds = []
                for fp in fold_pack:
                    iu = fp["idx_u"]
                    k_list = [kern_u[f][np.ix_(iu, iu)] for f in flist]
                    K_pre = sum(k_list) / float(len(k_list))
                    p_va = _eval_presage_krr_inner_cv(
                        K_pre, fp["all_g"], blks_u, fp["tr_idx"], fp["va_idx"],
                        fp["fold"].D_train_top, add_ckg=add_ckg, fold_seed=20261208 + fp["fold_i"],
                    )
                    base_fold_preds.append(p_va)
                krr_cache[base_k] = base_fold_preds

            per_m = {mk: [] for mk in METRIC_KEYS}
            adj_preds = []
            for fp, p_raw in zip(fold_pack, base_fold_preds):
                p_va = p_raw.copy()
                if self_do:
                    p_va = apply_self_knockdown_intervention(
                        p_va, fp["fold"].eval_genes, fp["top_readouts"], fp["fold"].train_genes, fp["fold"].D_train_top
                    )
                adj_preds.append(p_va.astype(np.float32))
                m = evaluate_predictions(p_va, fp["fold"].D_eval_top, fp["mu_tr"])
                for mk in METRIC_KEYS:
                    per_m[mk].append(m[mk])
            m_cat = {mk: np.concatenate(per_m[mk]) for mk in METRIC_KEYS}
            for mk in METRIC_KEYS:
                npz_payload[f"KRR_{tname}__{mk}"] = m_cat[mk]
            pred_payload[f"KRR_{tname}__pred"] = np.vstack(adj_preds)
            s_all = summarize_metrics(m_cat)
            s_un = summarize_metrics(m_cat, untouched_arr)
            s_nc = summarize_metrics(m_cat, no_cpx_arr)
            print(
                f"  [{dataset:24s}] KRR:{tname:35s} | r_sys={s_all['r_sys']:.4f} (unt={s_un['r_sys']:.4f}) "
                f"r_s20={s_all['r_sys20']:.4f} top20MSE={s_all['top20_mse']:.4f}",
                flush=True,
            )
            rows.append({
                "dataset": dataset,
                "model": "PRESAGE_KRR",
                "variant": tname,
                "all": s_all,
                "untouched": s_un,
                "no_cpx": s_nc,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"presage_{mode}"
    out_json = out_dir / f"{tag}_confirmatory_{dataset}.json"
    out_npz = out_dir / f"{tag}_confirmatory_{dataset}_per_pert.npz"
    out_pred = out_dir / f"{tag}_confirmatory_{dataset}_predictions.npz"
    out_json.write_text(json.dumps({
        "dataset": dataset,
        "mode": mode,
        "architecture": "PRESAGE_GATPool_5head_and_3foldCV_KRR",
        "protocol_version": "1.2.0",
        "n_obs": len(eval_genes_all),
        "n_unique_genes": len(set(eval_genes_all)),
        "n_untouched": int(untouched_arr.sum()),
        "n_no_cpx": int(no_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": rows,
    }, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    np.savez_compressed(out_pred, **pred_payload)
    print(f"Saved {out_json}, {out_npz}, and {out_pred} ({time.time() - t0:.1f}s)", flush=True)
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
    ap.add_argument("--out-dir", type=Path, default=PATHS.results_dir / "confirmatory")
    args = ap.parse_args()
    run_dataset(args.dataset, args.seeds, args.device, args.mode, args.out_dir)


if __name__ == "__main__":
    main()
