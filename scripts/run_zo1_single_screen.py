"""Zo-1-style closed-form single-screen unseen-perturbation baseline (Brilli & Georgila, arXiv:2612.04139v2).

Because the official HuggingFace repository (`huggingface.co/zolabs/zo1`) is gated
(`gated: auto`, returning HTTP 401 to anonymous downloads), this script implements
the published single-screen closed-form arm verbatim from Sections 4.2.1–4.2.2
(Equations 7–9) using public STRING v12 (`9606.protein.links.detailed.v12.0.txt.gz`
and `9606.protein.info.v12.0.txt.gz`):
  - Experimental and database channels ONLY (zero text-mining/co-expression leakage),
    combined via STRING's exact noisy-OR prior formula (prior p = 0.041), threshold >= 0.7,
    truncated to top m = 32 training neighbors per query.
  - Axis-P kernel-weighted analogue matrix X (exact LOO excluding self for training rows;
    mean response mu_tr when a query has zero linked training neighbors).
  - Closed-form two-stage operator on column-centered X_c, Y_c:
      (7) d_j = <X_c[:, j], Y_c[:, j]> / (||X_c[:, j]||^2 + mu),   mu = 0.1
          R = Y_c - X_c * d
      (8) W* = (X_c^T X_c + lam I)^{-1} X_c^T R,                   lam = 10.0
      (9) A = diag(d) + Pi_r(W*),                                  r = 128
  - Matched training-median on-target knockdown shift (+shift).
Also evaluates a standard inner-CV KRR baseline on the identical STRING v12 exp+db kernel
to separate the STRING v12 prior from the Zo-1 operator.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import load_replogle_gwps_cpx_ood_folds
from ckg_perturb.metrics import evaluate_predictions, mean_orth_pearson_rows, summarize_metrics
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    compute_complex_component_ids,
    krr_fit_predict,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import OntologyCKG
from scripts.run_owl_dmorth_confirmatory import load_dataset_and_ckg
from scripts.run_hct116_prospective import load_orion_hct116
from scripts.run_orion_prospective import load_orion_hek293t

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
METRIC_KEYS = ("r_sys_orth", "r_sys", "r_delta", "top20_mse", "retrieval")


def load_string_v12_expdb(
    info_gz: Path,
    links_gz: Path,
    gene_universe: set,
    min_score: float = 0.7,
) -> Dict[str, List[Tuple[str, float]]]:
    """Parse STRING v12 experimental + database channels (noisy-OR, prior p=0.041) >= min_score."""
    pid_to_gene: Dict[str, str] = {}
    with gzip.open(info_gz, "rt", encoding="utf-8") as fh:
        _hdr = next(fh)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                g = parts[1].strip()
                if g in gene_universe:
                    pid_to_gene[parts[0].strip()] = g

    prior = 0.041
    adj: Dict[str, Dict[str, float]] = defaultdict(dict)
    with gzip.open(links_gz, "rt", encoding="utf-8") as fh:
        hdr = next(fh).strip().split()
        idx_exp = hdr.index("experimental")
        idx_db = hdr.index("database")
        for line in fh:
            parts = line.split()
            p1, p2 = parts[0], parts[1]
            g1 = pid_to_gene.get(p1)
            if g1 is None:
                continue
            g2 = pid_to_gene.get(p2)
            if g2 is None or g1 == g2:
                continue
            s_exp = int(parts[idx_exp]) / 1000.0
            s_db = int(parts[idx_db]) / 1000.0
            if s_exp == 0.0 and s_db == 0.0:
                continue
            # STRING exact channel combination removing duplicated prior p=0.041
            e_nop = max(0.0, (s_exp - prior) / (1.0 - prior)) if s_exp > prior else 0.0
            d_nop = max(0.0, (s_db - prior) / (1.0 - prior)) if s_db > prior else 0.0
            comb_nop = 1.0 - (1.0 - e_nop) * (1.0 - d_nop)
            comb = comb_nop + prior * (1.0 - comb_nop) if comb_nop > 0.0 else max(s_exp, s_db)
            if comb >= min_score:
                if comb > adj[g1].get(g2, 0.0):
                    adj[g1][g2] = comb
                if comb > adj[g2].get(g1, 0.0):
                    adj[g2][g1] = comb

    sorted_adj: Dict[str, List[Tuple[str, float]]] = {}
    for g, nbrs in adj.items():
        sorted_adj[g] = sorted(nbrs.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted_adj


def zo1_single_screen_fit_predict(
    tr_genes: List[str],
    ev_genes: List[str],
    Y_tr: np.ndarray,
    adj: Dict[str, List[Tuple[str, float]]],
    top_m: int = 32,
    mu_diag: float = 0.1,
    lam_w: float = 10.0,
    rank: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Zo-1 single-screen operator (Brilli & Georgila 2026, Eqs. 7-9).

    Returns (pred_zo1, pred_raw_retrieval, coverage_frac_eval).
    """
    n_tr, M = Y_tr.shape
    tr_map = {g: i for i, g in enumerate(tr_genes)}
    mu_tr = Y_tr.mean(axis=0)

    def build_analogue(query_genes: List[str], exclude_self: bool) -> Tuple[np.ndarray, float]:
        X = np.broadcast_to(mu_tr[None, :], (len(query_genes), M)).copy()
        covered = 0
        for qi, g in enumerate(query_genes):
            nbrs = adj.get(g)
            if not nbrs:
                continue
            idxs: List[int] = []
            wts: List[float] = []
            for nb, w in nbrs:
                ti = tr_map.get(nb)
                if ti is None:
                    continue
                if exclude_self and nb == g:
                    continue
                idxs.append(ti)
                wts.append(w)
                if len(idxs) >= top_m:
                    break
            if idxs:
                w_arr = np.asarray(wts, dtype=np.float64)
                w_arr /= w_arr.sum()
                X[qi] = w_arr @ Y_tr[idxs]
                covered += 1
        return X, covered / max(1, len(query_genes))

    X_tr, _ = build_analogue(tr_genes, exclude_self=True)
    X_ev, cov_ev = build_analogue(ev_genes, exclude_self=False)

    # Column-center X and Y using training column means
    x_mean = X_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - x_mean
    Yc = Y_tr - y_mean
    Xe_c = X_ev - x_mean

    # Eq. (7): per-gene diagonal ridge d_j (penalty mu = 0.1)
    d = np.sum(Xc * Yc, axis=0) / (np.sum(Xc * Xc, axis=0) + mu_diag)
    R = Yc - Xc * d[None, :]

    # Eq. (8): W* = (X_c^T X_c + lam I)^{-1} X_c^T R
    # Use exact SVD of X_c to solve both n_tr < M and n_tr >= M cleanly & stably
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    # W* = V diag(s / (s^2 + lam)) U^T R
    filt = s / (s * s + lam_w)
    UtR = U.T @ R  # (k, M)
    W_star = Vt.T @ (filt[:, None] * UtR)  # (M, M)

    # Eq. (9): Pi_r(W*) truncates to leading r right singular vectors of X_c W*
    XW = Xc @ W_star  # (n_tr, M)
    _, _, Vt_xw = np.linalg.svd(XW, full_matrices=False)
    r_eff = min(rank, Vt_xw.shape[0])
    Vr = Vt_xw[:r_eff, :]  # (r_eff, M)
    # Project W* onto span(Vr): Pi_r(W*) = W* Vr^T Vr
    pred_zo1 = y_mean + Xe_c * d[None, :] + ((Xe_c @ W_star) @ Vr.T) @ Vr
    return pred_zo1, X_ev, cov_ev


def build_string_v12_cosine_kernel(
    all_genes: List[str],
    adj: Dict[str, List[Tuple[str, float]]],
    top_m: int = 32,
) -> np.ndarray:
    """Symmetric normalized STRING v12 exp+db adjacency kernel (top-32 neighbors, self-loop 1.0)."""
    g2i = {g: i for i, g in enumerate(all_genes)}
    n = len(all_genes)
    A = np.eye(n, dtype=np.float64)
    for g, nbrs in adj.items():
        i = g2i.get(g)
        if i is None:
            continue
        cnt = 0
        for nb, w in nbrs:
            j = g2i.get(nb)
            if j is None or j == i:
                continue
            A[i, j] = max(A[i, j], w)
            A[j, i] = max(A[j, i], w)
            cnt += 1
            if cnt >= top_m:
                break
    # L2-normalize rows to form guaranteed PSD cosine similarity kernel A @ A.T
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    An = A / np.maximum(norms, 1e-12)
    return An @ An.T


def run_screen(
    dataset: str,
    info_gz: Path,
    links_gz: Path,
    orion_dir: Optional[Path] = None,
) -> Dict:
    t0 = time.time()
    is_orion = dataset in ("orion_hek293t", "orion_hct116")
    is_ood = dataset == "replogle_k562_gwps_cpx_ood"
    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    if is_orion:
        assert orion_dir is not None
        if dataset == "orion_hek293t":
            pert_genes, readout_top, _D_full, D_top, _ = load_orion_hek293t(orion_dir)
        else:
            pert_genes, readout_top, _D_full, D_top, _ = load_orion_hct116(orion_dir)
        ckg = OntologyCKG.load(
            PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True
        )
        rng = np.random.default_rng(20261212)
        perm = rng.permutation(len(pert_genes))
        fold_bins = [np.sort(c) for c in np.array_split(perm, 5)]
        all_u_genes = list(pert_genes)
        fold_specs = []
        for fi in range(5):
            te_i = fold_bins[fi]
            tr_i = np.setdiff1d(np.arange(len(pert_genes)), te_i)
            fold_specs.append({
                "fold_i": fi,
                "train_genes": [pert_genes[i] for i in tr_i],
                "eval_genes": [pert_genes[i] for i in te_i],
                "top_readouts": readout_top,
                "D_train_top": D_top[tr_i],
                "D_eval_top": D_top[te_i],
                "untouched": True,
                "inner_seed": 20261212 + fi,
            })
    elif is_ood:
        ckg = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True)
        folds = load_replogle_gwps_cpx_ood_folds(ckg, strong_only=True, allow_test=True, seed=20261208)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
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
        folds, ckg = load_dataset_and_ckg(dataset)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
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

    adj = load_string_v12_expdb(info_gz, links_gz, set(all_u_genes), min_score=0.7)
    K_str_u = build_string_v12_cosine_kernel(all_u_genes, adj, top_m=32)
    u2i = {g: i for i, g in enumerate(all_u_genes)}

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    untouched_all: List[bool] = []
    no_cpx_all: List[bool] = []
    covs: List[float] = []

    for fs in fold_specs:
        fi = fs["fold_i"]
        tr_g = fs["train_genes"]
        ev_g = fs["eval_genes"]
        Y_tr = fs["D_train_top"]
        Y_ev = fs["D_eval_top"]
        tr_mean = Y_tr.mean(axis=0)
        top_readouts = fs["top_readouts"]
        n_tr = len(tr_g)

        tr_set = set(tr_g)
        for g in ev_g:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            untouched_all.append(fs["untouched"])
        eval_genes_all.extend(ev_g)
        fold_ids_all.extend([fi] * len(ev_g))

        def with_do(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, ev_g, top_readouts, tr_g, Y_tr)

        def record(name: str, pred: np.ndarray) -> None:
            m = evaluate_predictions(pred, Y_ev, tr_mean)
            m["r_sys_orth"] = mean_orth_pearson_rows(pred, Y_ev, tr_mean)
            v_metrics.setdefault(name, {mk: [] for mk in METRIC_KEYS})
            for mk in METRIC_KEYS:
                v_metrics[name][mk].append(m[mk])

        p_zo1, p_raw, cov_ev = zo1_single_screen_fit_predict(tr_g, ev_g, Y_tr, adj)
        covs.append(cov_ev)
        record("zo1_string_v12_raw_selfDO", with_do(p_raw))
        record("zo1_string_v12_op_selfDO", with_do(p_zo1))

        # Matched inner-CV KRR on the exact same STRING v12 exp+db >= 0.7 top-32 graph
        idx_u = np.array([u2i[g] for g in (tr_g + ev_g)], dtype=np.int64)
        K_f = K_str_u[np.ix_(idx_u, idx_u)]
        irng = np.random.default_rng(fs["inner_seed"])
        iperm = irng.permutation(n_tr)
        ibins = np.array_split(iperm, 3)
        inner_splits = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ibins]
        fk = [
            {"s": (K_f[np.ix_(itr, itr)], K_f[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
            for itr, iva in inner_splits
        ]
        a_s = select_single_alpha_mse(inner_splits, fk, Y_tr, "s")
        p_krr = krr_fit_predict(K_f[:n_tr, :n_tr], K_f[n_tr:, :n_tr], Y_tr, a_s)
        record("string_v12_expdb_krr_selfDO", with_do(p_krr))

    unt_arr = np.array(untouched_all, dtype=bool)
    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg.gene_complexes, ckg.complex_members)

    npz_out: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "untouched_mask": unt_arr,
        "no_cpx_mask": no_cpx_arr,
        "comp_ids": np.array(comp_ids, dtype=object),
    }
    summary: Dict[str, Dict] = {}
    for v, md in v_metrics.items():
        cat = {mk: np.concatenate(md[mk]) for mk in METRIC_KEYS}
        for mk, arr in cat.items():
            npz_out[f"{v}__{mk}"] = arr
        summary[v] = {
            "all": summarize_metrics(cat),
            "untouched_all": summarize_metrics(cat, unt_arr),
            "has_cpx": summarize_metrics(cat, ~no_cpx_arr) if (~no_cpx_arr).any() else {},
            "no_cpx": summarize_metrics(cat, no_cpx_arr) if no_cpx_arr.any() else {},
        }

    out_json = OUT_DIR / f"zo1_single_screen_{dataset}.json"
    out_npz = OUT_DIR / f"zo1_single_screen_{dataset}_per_pert.npz"
    rep = {
        "dataset": dataset,
        "note": "Local implementation of Brilli & Georgila (arXiv:2612.04139v2) single-screen Eqs. 7-9 on STRING v12 exp+db >= 0.7 top-32 (huggingface.co/zolabs/zo1 is gated: auto).",
        "n_obs": len(eval_genes_all),
        "n_untouched": int(unt_arr.sum()),
        "mean_eval_string_v12_coverage": float(np.mean(covs)),
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
    }
    out_json.write_text(json.dumps(rep, indent=2))
    np.savez_compressed(out_npz, **npz_out)
    zop = summary["zo1_string_v12_op_selfDO"]["untouched_all"] if not is_orion else summary["zo1_string_v12_op_selfDO"]["all"]
    zkrr = summary["string_v12_expdb_krr_selfDO"]["untouched_all"] if not is_orion else summary["string_v12_expdb_krr_selfDO"]["all"]
    print(
        f"[{dataset}] cov={np.mean(covs)*100:.1f}% | Zo1-op orth={zop['r_sys_orth']:.4f} sys={zop['r_sys']:.4f} mse={zop['top20_mse']:.4f} | "
        f"STRv12-KRR orth={zkrr['r_sys_orth']:.4f} sys={zkrr['r_sys']:.4f} mse={zkrr['top20_mse']:.4f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return rep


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
            "replogle_k562_gwps_cpx_ood",
            "orion_hek293t",
            "orion_hct116",
        ],
    )
    ap.add_argument("--string-info", type=Path, default=PATHS.data_root / "string_v12" / "9606.protein.info.v12.0.txt.gz")
    ap.add_argument("--string-links", type=Path, default=PATHS.data_root / "string_v12" / "9606.protein.links.detailed.v12.0.txt.gz")
    ap.add_argument("--orion-dir", type=Path, default=Path(os.environ.get("CKG_ORION_DIR", str(PATHS.data_root / "orion" / "preprocessed"))))
    args = ap.parse_args()
    for ds in args.datasets:
        run_screen(
            ds,
            info_gz=args.string_info,
            links_gz=args.string_links,
            orion_dir=args.orion_dir if ds in ("orion_hek293t", "orion_hct116") else None,
        )


if __name__ == "__main__":
    main()
