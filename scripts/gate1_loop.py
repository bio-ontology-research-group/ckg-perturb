"""Step 5 (research-method): Gate 1 Training/Dev-Only One-Change-at-a-Time Loop.

STRICT ANTI-LEAKAGE GUARANTEE:
  - Replogle K562 & RPE1 essential (seed 1): 5-fold inner CV strictly inside split['train'].
    split['test'] and split['val'] are NEVER loaded (allow_test=False).
  - Nadig HepG2 & Jurkat (fold 0): trained on folds {2,3,4}, evaluated on val fold 1 ONLY,
    with strict pre-May-2024 ontology (go-plus-2023-11-15-elk.json) and GAF cutoff <= 20231231.
    Test fold 0 is NEVER loaded (allow_test=False).
  - Replogle K562 GWPS (strong perturbations p<0.01, fold 0): trained on folds {2,3,4},
    evaluated on val fold 1 ONLY. Test fold 0 is NEVER loaded (allow_test=False).

Zero inner-VI overfitting: whenever Version-Invariant (Prop 1) weights are used, both MKL block
weights and KRR alpha are selected on a strict 3-fold inner split of tr_idx where VI weights are
fitted ONLY inside each inner training fold.

Logs every variant to results/gate1_change_log.tsv and results/gate1_results.json.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears, load_nadig_dev_fold, load_replogle_gwps, GEARS_DIR
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics, pearson_rows
from ckg_perturb.models import (
    build_feature_matrix,
    idf_cosine_kernel,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
    apply_readout_ckg_smoothing,
    curveball_shuffle_features,
)

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GAF = ROOT / "implementation/go_perturb/data/goa_human.gaf.gz"
CPX = ROOT / "data/complexes/complexportal_9606.tsv"
OMNI = ROOT / "data/omnipath_20261027/omnipath_interactions.tsv"
GO_PLUS_2025 = ROOT / "data/go/go-plus-2025-10-10-elk.json"
GO_PLUS_2023 = ROOT / "data/go/go-plus-2023-11-15-elk.json"
STRING_PARQUET = ROOT / "literature/ismb_2027_perturb/repos/TxPert/data/graphs/string/v11.5.parquet"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"


def load_string_feats(genes: List[str], top_k: int = 30) -> Dict[str, Dict[str, float]]:
    """Load STRINGdb v11.5 top-k neighbors (matching TxPert public graph) as normalized weights."""
    import pandas as pd
    df = pd.read_parquet(STRING_PARQUET)
    src_col = "regulator" if "regulator" in df.columns else "source"
    w_col = "importance" if "importance" in df.columns else "weight"
    gset = set(genes)
    sub = df[df["target"].isin(gset) | df[src_col].isin(gset)]
    adj: Dict[str, List[Tuple[str, float]]] = {}
    for s, t, w in zip(sub[src_col].values, sub["target"].values, sub[w_col].values):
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


def other_screen_kernel(genes: List[str], source_datasets: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Continuous cosine kernel from other cell line(s) perturbation delta profiles."""
    n = len(genes)
    K_sum = np.zeros((n, n), dtype=np.float64)
    has_any = np.zeros(n, dtype=bool)
    for ds in source_datasets:
        z = np.load(GEARS_DIR / ds / "pseudobulk.npz", allow_pickle=True)
        oconds = [str(c).replace("+ctrl", "") for c in z["conditions"]]
        oraw = z["P"].astype(np.float64)
        ocpos = {c: i for i, c in enumerate(oconds)}
        octrl = oraw[ocpos["ctrl"]]
        D = np.zeros((n, oraw.shape[1]), dtype=np.float64)
        present = np.zeros(n, dtype=bool)
        for i, g in enumerate(genes):
            if g in ocpos:
                D[i] = oraw[ocpos[g]] - octrl
                present[i] = True
        has_any |= present
        Dc = D - D.mean(axis=1, keepdims=True)
        nrm = np.linalg.norm(Dc, axis=1, keepdims=True)
        Dc = np.where(nrm > 1e-12, Dc / np.maximum(nrm, 1e-12), 0.0)
        K_sum += Dc @ Dc.T
    return K_sum / float(max(len(source_datasets), 1)), has_any


def build_inner_cv_kernels(
    X_train_blocks: Dict[str, np.ndarray],
    D_train_full: np.ndarray,
    vi_blocks: Tuple[str, ...],
    extra_K_train: Dict[str, np.ndarray],
    n_inner: int = 3,
    seed: int = 20261208,
    vi_power: float = 1.0,
    vi_odds: bool = False,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Tuple[np.ndarray, np.ndarray]]]]:
    """Precompute strict leak-free inner-CV kernels (fitting VI weights ONLY on inner_tr)."""
    n = len(D_train_full)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    inner_splits = [
        (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
        for f in range(n_inner)
    ]
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]] = []
    for itr, iva in inner_splits:
        fk: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for bname, Xb in X_train_blocks.items():
            if bname in vi_blocks:
                _, w = version_invariant_kernel_loo(
                    Xb[itr], D_train_full[itr], power=vi_power, use_odds=vi_odds, with_idf=True
                )
                Kb = apply_weighted_kernel(Xb, w)
            else:
                Kb = idf_cosine_kernel(Xb, itr)
            fk[bname] = (Kb[np.ix_(itr, itr)], Kb[np.ix_(iva, itr)])
        for ename, Ke in extra_K_train.items():
            fk[ename] = (Ke[np.ix_(itr, itr)], Ke[np.ix_(iva, itr)])
        fold_Ks.append(fk)
    return inner_splits, fold_Ks


def eval_inner_cv_oof_fast(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    weights: Dict[str, float],
    alphas: Tuple[float, ...] = (0.5, 2.0, 8.0),
) -> Tuple[float, float]:
    """Fast Cholesky-based inner-CV evaluation (~30x faster than full eigh) for MKL search."""
    preds_by_a = {a: np.zeros_like(Y_train) for a in alphas}
    for (itr, iva), fk in zip(inner_splits, fold_Ks):
        n_tr = len(itr)
        K_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
        K_va = np.zeros((len(iva), n_tr), dtype=np.float64)
        for b, v in weights.items():
            if v > 0 and b in fk:
                ktr_b, kva_b = fk[b]
                K_tr += v * ktr_b
                K_va += v * kva_b
        K_tr += 1e4
        K_va_s = K_va + 1e4
        Y_itr = Y_train[itr]
        diag_idx = np.arange(n_tr)
        for a in alphas:
            K_a = K_tr.copy()
            K_a[diag_idx, diag_idx] += a
            c, low = cho_factor(K_a, overwrite_a=True, check_finite=False)
            W = cho_solve((c, low), Y_itr, check_finite=False)
            preds_by_a[a][iva] = K_va_s @ W

    best_r, best_a = -1e9, alphas[0]
    for a in alphas:
        r = float(pearson_rows(preds_by_a[a], Y_train).mean())
        if r > best_r:
            best_r, best_a = r, float(a)
    return best_r, best_a


def eval_inner_cv_oof(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    weights: Dict[str, float],
    alphas: Tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
) -> Tuple[float, float, np.ndarray]:
    """Evaluate candidate block weights across fine alpha grid on strict inner-CV."""
    preds_by_a = {a: np.zeros_like(Y_train) for a in alphas}
    for (itr, iva), fk in zip(inner_splits, fold_Ks):
        n_tr = len(itr)
        K_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
        K_va = np.zeros((len(iva), n_tr), dtype=np.float64)
        for b, v in weights.items():
            if v > 0 and b in fk:
                ktr_b, kva_b = fk[b]
                K_tr += v * ktr_b
                K_va += v * kva_b
        K_tr += 1e4
        K_va_s = K_va + 1e4
        Y_itr = Y_train[itr]
        diag_idx = np.arange(n_tr)
        for a in alphas:
            K_a = K_tr.copy()
            K_a[diag_idx, diag_idx] += a
            c, low = cho_factor(K_a, overwrite_a=True, check_finite=False)
            W = cho_solve((c, low), Y_itr, check_finite=False)
            preds_by_a[a][iva] = K_va_s @ W

    best_r, best_a = -1e9, alphas[0]
    for a in alphas:
        r = float(pearson_rows(preds_by_a[a], Y_train).mean())
        if r > best_r:
            best_r, best_a = r, float(a)
    return best_r, best_a, preds_by_a[best_a]


def optimize_mkl_inner_cv(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_order: List[str],
) -> Tuple[Dict[str, float], float, np.ndarray]:
    """Leak-free coordinate descent over non-negative MKL weights using fast Cholesky inner 3-fold CV."""
    weights = {b: (1.0 if b in ("complex", "direct_go", "_other", "string") else 0.0) for b in block_order}
    if sum(weights.values()) == 0:
        weights[block_order[0]] = 1.0
    search_alphas = (0.5, 2.0)
    best_r, _ = eval_inner_cv_oof_fast(inner_splits, fold_Ks, Y_train, weights, search_alphas)
    grid = [0.0, 0.2, 0.5, 1.0, 2.0]
    for _pass in range(2):
        improved = False
        for b in block_order:
            cur = weights[b]
            best_v = cur
            for v in grid:
                if v == cur:
                    continue
                cand = dict(weights)
                cand[b] = v
                if sum(cand.values()) <= 0:
                    continue
                r, _ = eval_inner_cv_oof_fast(inner_splits, fold_Ks, Y_train, cand, search_alphas)
                if r > best_r + 5e-5:
                    best_r, best_v = r, v
                    improved = True
            weights[b] = best_v
        if not improved:
            break
    # Final fine alpha sweep + exact inner-OOF predictions
    _, best_a, best_oof = eval_inner_cv_oof(inner_splits, fold_Ks, Y_train, weights)
    return weights, float(best_a), best_oof


def run_benchmark_dev(
    tag: str,
    fold,
    ckg: OntologyCKG,
    source_screens: List[str],
    use_inner_cv_mode: bool,
    string_feats_all: Dict[str, Dict[str, float]],
) -> List[Dict]:
    t0 = time.time()
    if use_inner_cv_mode:
        all_genes = list(fold.train_genes)
        n_all = len(all_genes)
        D_full_all = fold.D_train_full
        Y_all = fold.D_train_top
        rng = np.random.default_rng(20261208)
        perm = rng.permutation(n_all)
        splits = [
            (np.concatenate([perm[j::5] for j in range(5) if j != f]), perm[f::5])
            for f in range(5)
        ]
    else:
        all_genes = list(fold.train_genes) + list(fold.eval_genes)
        n_tr = len(fold.train_genes)
        n_all = len(all_genes)
        D_full_all = np.zeros((n_all, fold.D_train_full.shape[1]), dtype=np.float64)
        D_full_all[:n_tr] = fold.D_train_full
        Y_all = np.vstack([fold.D_train_top, fold.D_eval_top])
        splits = [(np.arange(n_tr), np.arange(n_tr, n_all))]

    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]

    # Extract typed CKG blocks (signed vs unsigned)
    blk_s = ckg.extract_typed_gene_features(all_genes, signed=True)
    blk_uns = ckg.extract_typed_gene_features(all_genes, signed=False)

    # Flat/untyped & curveball-shuffled controls
    blk_untyped_go = {
        g: {**blk_s["direct_go"][g], **blk_s["part_of"][g], **blk_s["tax_go"][g]}
        for g in all_genes
    }
    blk_flat_dir_cpx = {
        g: {**blk_s["direct_go"][g], **blk_s["complex"][g]}
        for g in all_genes
    }
    all_ckg_names = (
        "complex", "direct_go", "part_of", "tax_go",
        "mech_go", "goplus_bridge", "mech_goplus", "goplus_ext", "goplus_chebi_signed", "omnipath",
    )
    blk_shuf = {
        k: curveball_shuffle_features(all_genes, blk_s[k], seed=20261208 + idx)
        for idx, k in enumerate(all_ckg_names)
    }
    blk_string = {g: string_feats_all.get(g, {}) for g in all_genes}

    # Readout-side CKG kernel (constitutive complexes + direct GO + GO-Plus bridges on top-1000 readouts)
    ro_blk = ckg.extract_typed_gene_features(top_readouts, signed=True)
    ro_idx = np.arange(len(top_readouts))
    X_ro_cpx, _ = build_feature_matrix(top_readouts, ro_blk["complex"], ro_idx, min_train_df=2)
    X_ro_dir, _ = build_feature_matrix(top_readouts, ro_blk["direct_go"], ro_idx, min_train_df=2)
    X_ro_br, _ = build_feature_matrix(top_readouts, ro_blk["goplus_bridge"], ro_idx, min_train_df=2)
    K_readout = (
        idf_cosine_kernel(X_ro_cpx, ro_idx)
        + 0.5 * idf_cosine_kernel(X_ro_dir, ro_idx)
        + 0.25 * idf_cosine_kernel(X_ro_br, ro_idx)
    )

    # Other-screen continuous kernel (Track B)
    K_other, _ = other_screen_kernel(all_genes, source_screens) if source_screens else (None, None)

    # Strata mask on evaluated genes: no_cpx (has < 2 complex mates in training)
    eval_indices_all = np.concatenate([va for _, va in splits])
    Y_eval_true = Y_all[eval_indices_all]
    train_mean_ref = np.zeros_like(Y_eval_true)
    no_cpx_mask = np.zeros(len(eval_indices_all), dtype=bool)
    pos = 0
    for tr_idx, va_idx in splits:
        mu = Y_all[tr_idx].mean(axis=0)
        train_mean_ref[pos : pos + len(va_idx)] = mu[None, :]
        tr_set = {all_genes[i] for i in tr_idx}
        for k_i, gi in enumerate(va_idx):
            g = all_genes[gi]
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_mask[pos + k_i] = not mates
        pos += len(va_idx)

    # Pre-cache inner-CV splits and block kernels per outer split to make the whole sweep lightning fast!
    # Cache key: (split_idx, block_id, use_vi) -> (full_K, inner_fold_Ks_list)
    block_registry: Dict[str, Dict[str, Dict[str, float]]] = {
        **{f"s:{k}": blk_s[k] for k in all_ckg_names},
        **{f"u:{k}": blk_uns[k] for k in ("mech_go", "mech_goplus", "goplus_chebi_signed")},
        **{f"sh:{k}": blk_shuf[k] for k in all_ckg_names},
        "untyped_go": blk_untyped_go,
        "flat_dir_cpx": blk_flat_dir_cpx,
        "string": blk_string,
    }

    n_inner = 3
    outer_inner_splits = []
    for s_i, (tr_idx, _va_idx) in enumerate(splits):
        rng = np.random.default_rng(20261208 + s_i)
        perm = rng.permutation(len(tr_idx))
        outer_inner_splits.append([
            (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
            for f in range(n_inner)
        ])

    kernel_cache: Dict[Tuple[int, str, bool], Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]] = {}

    def get_block_kernels(s_i: int, reg_key: str, use_vi: bool) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        ckey = (s_i, reg_key, use_vi)
        if ckey in kernel_cache:
            return kernel_cache[ckey]
        tr_idx, _ = splits[s_i]
        Xb, _ = build_feature_matrix(all_genes, block_registry[reg_key], tr_idx, min_train_df=2, max_train_df=250)
        if use_vi:
            _, w = version_invariant_kernel_loo(Xb[tr_idx], D_full_all[tr_idx], power=1.0, use_odds=False, with_idf=True)
            K_full = apply_weighted_kernel(Xb, w)
        else:
            K_full = idf_cosine_kernel(Xb, tr_idx)
        X_tr = Xb[tr_idx]
        D_tr = D_full_all[tr_idx]
        inner_list = []
        for itr, iva in outer_inner_splits[s_i]:
            if use_vi:
                _, wi = version_invariant_kernel_loo(X_tr[itr], D_tr[itr], power=1.0, use_odds=False, with_idf=True)
                Ki = apply_weighted_kernel(X_tr, wi)
            else:
                Ki = idf_cosine_kernel(X_tr, itr)
            inner_list.append((Ki[np.ix_(itr, itr)], Ki[np.ix_(iva, itr)]))
        kernel_cache[ckey] = (K_full, inner_list)
        return K_full, inner_list

    fit_cache: Dict[Tuple, Tuple[np.ndarray, List[Dict], List[np.ndarray]]] = {}

    def eval_recipe(
        recipe_name: str,
        block_map: Dict[str, str],  # local_name -> block_registry key
        weights_or_mkl,
        vi_blocks: Tuple[str, ...] = (),
        add_other: bool = False,
        fixed_other_weight: float = 1.0,
        do_self_kd: bool = False,
        do_readout_smooth: bool = False,
    ) -> Tuple[Dict, np.ndarray]:
        wkey = "MKL" if weights_or_mkl == "MKL" else tuple(sorted(weights_or_mkl.items()))
        fkey = (tuple(sorted(block_map.items())), wkey, tuple(sorted(set(vi_blocks) & set(block_map.keys()))), add_other, fixed_other_weight)
        if fkey in fit_cache:
            base_preds_list, base_learned, base_oof_list = fit_cache[fkey]
        else:
            base_preds_list, base_learned, base_oof_list = [], [], []
            for s_i, (tr_idx, va_idx) in enumerate(splits):
                Ks_full: Dict[str, np.ndarray] = {}
                fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]] = [{} for _ in range(n_inner)]
                for bname, reg_key in block_map.items():
                    Kf, in_list = get_block_kernels(s_i, reg_key, bname in vi_blocks)
                    Ks_full[bname] = Kf
                    for f_i in range(n_inner):
                        fold_Ks[f_i][bname] = in_list[f_i]
                if add_other and K_other is not None:
                    Ks_full["_other"] = K_other
                    K_o_tr = K_other[np.ix_(tr_idx, tr_idx)]
                    for f_i, (itr, iva) in enumerate(outer_inner_splits[s_i]):
                        fold_Ks[f_i]["_other"] = (K_o_tr[np.ix_(itr, itr)], K_o_tr[np.ix_(iva, itr)])

                if weights_or_mkl == "MKL":
                    bnames = list(Ks_full.keys())
                    w_sel, alpha_sel, oof_tr = optimize_mkl_inner_cv(
                        outer_inner_splits[s_i], fold_Ks, Y_all[tr_idx], bnames
                    )
                else:
                    w_sel = dict(weights_or_mkl)
                    if add_other and K_other is not None:
                        w_sel["_other"] = fixed_other_weight
                    _, alpha_sel, oof_tr = eval_inner_cv_oof(
                        outer_inner_splits[s_i], fold_Ks, Y_all[tr_idx], w_sel
                    )
                K_comb = sum(v * Ks_full[b] for b, v in w_sel.items() if v > 0 and b in Ks_full)
                K_tr = K_comb[np.ix_(tr_idx, tr_idx)]
                K_va = K_comb[np.ix_(va_idx, tr_idx)]
                pred_va = krr_fit_predict(K_tr, K_va, Y_all[tr_idx], alpha_sel)
                base_preds_list.append(pred_va)
                base_learned.append({"w": w_sel, "alpha": alpha_sel})
                base_oof_list.append(oof_tr)
            fit_cache[fkey] = (base_preds_list, base_learned, base_oof_list)

        preds_all = np.zeros_like(Y_eval_true)
        learned_info = []
        offset = 0
        for s_i, (tr_idx, va_idx) in enumerate(splits):
            pred_va = base_preds_list[s_i].copy()
            info = dict(base_learned[s_i])
            if do_readout_smooth:
                pred_va, g_sm = apply_readout_ckg_smoothing(pred_va, base_oof_list[s_i], Y_all[tr_idx], K_readout)
                info["readout_gamma"] = g_sm
            if do_self_kd:
                pred_va = apply_self_knockdown_intervention(
                    pred_va,
                    [all_genes[i] for i in va_idx],
                    top_readouts,
                    [all_genes[i] for i in tr_idx],
                    Y_all[tr_idx],
                )
            learned_info.append(info)
            preds_all[offset : offset + len(va_idx)] = pred_va
            offset += len(va_idx)

        m = evaluate_predictions(preds_all, Y_eval_true, train_mean_ref)
        all_s = summarize_metrics(m)
        nc_s = summarize_metrics(m, no_cpx_mask) if no_cpx_mask.sum() > 0 else {}
        row = {
            "dataset": tag,
            "variant": recipe_name,
            "n_eval": int(len(eval_indices_all)),
            "n_no_cpx": int(no_cpx_mask.sum()),
            "all": all_s,
            "no_cpx": nc_s,
            "learned": learned_info[0] if learned_info else {},
        }
        print(
            f"  [{tag:15s}] {recipe_name:32s} | "
            f"r_d={all_s['r_delta']:.4f} r_sys={all_s['r_sys']:.4f} r_s20={all_s['r_sys20']:.4f} "
            f"cent={all_s['centroid_acc']:.4f} retr={all_s['retrieval']:.4f} L2={all_s['l2']:.3f} | "
            f"noCPX r_sys={nc_s.get('r_sys', 0):.4f}",
            flush=True,
        )
        return row, preds_all

    print(f"\n==================== {tag} (n_eval={len(eval_indices_all)}, n_no_cpx={int(no_cpx_mask.sum())}) ====================")
    rows: List[Dict] = []

    # 0. Train mean
    m_mean = evaluate_predictions(train_mean_ref, Y_eval_true, train_mean_ref)
    s_mean = summarize_metrics(m_mean)
    s_mean_nc = summarize_metrics(m_mean, no_cpx_mask) if no_cpx_mask.sum() > 0 else {}
    rows.append({"dataset": tag, "variant": "00_train_mean", "n_eval": len(eval_indices_all), "n_no_cpx": int(no_cpx_mask.sum()), "all": s_mean, "no_cpx": s_mean_nc, "learned": {}})
    print(f"  [{tag:15s}] {'00_train_mean':32s} | r_d={s_mean['r_delta']:.4f} r_sys={s_mean['r_sys']:.4f} r_s20={s_mean['r_sys20']:.4f} cent={s_mean['centroid_acc']:.4f} retr={s_mean['retrieval']:.4f} L2={s_mean['l2']:.3f}")

    vi_all = ("complex", "direct_go", "part_of", "tax_go", "mech_go", "goplus_bridge", "mech_goplus", "goplus_ext", "goplus_chebi_signed", "omnipath")

    # 1. Untyped GO (GEARS/TxPert-style)
    rows.append(eval_recipe("01_B1_untyped_go_krr", {"u": "untyped_go"}, {"u": 1.0})[0])

    # 2. Flat direct GO + Complex Portal
    rows.append(eval_recipe("02_B2_flat_dirGO_cpx", {"f": "flat_dir_cpx"}, {"f": 1.0})[0])

    # 3. C1a: Constitutive separation (Complex Portal + direct_go + part_of)
    rows.append(eval_recipe(
        "03_C1a_constitutive_sep",
        {"complex": "s:complex", "direct_go": "s:direct_go", "part_of": "s:part_of"},
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5},
    )[0])

    # 4. C1b: + Proposition 1 residual-agreement VI gating on go.obo + Complex Portal ONLY
    go_obo_blks = {"complex": "s:complex", "direct_go": "s:direct_go", "part_of": "s:part_of", "tax_go": "s:tax_go"}
    rows.append(eval_recipe(
        "04_C1b_vi_go_obo_only",
        go_obo_blks,
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5},
        vi_blocks=vi_all,
    )[0])

    # 5a/5b. C1c: + Theorem 2 Early-Response signed reg (go.obo) vs unsigned control
    rows.append(eval_recipe(
        "05a_C1c_plus_mech_go_signed",
        {**go_obo_blks, "mech_go": "s:mech_go"},
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5, "mech_go": 0.5},
        vi_blocks=vi_all,
    )[0])
    rows.append(eval_recipe(
        "05b_CTRL_mech_go_unsigned",
        {**go_obo_blks, "mech_go": "u:mech_go"},
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5, "mech_go": 0.5},
        vi_blocks=vi_all,
    )[0])

    # 6. C1d: + GO-Plus BP<->CC<->MF bridges & GO-Plus signed mechanisms (100% absent from go.obo!)
    goplus_br_blks = {**go_obo_blks, "goplus_bridge": "s:goplus_bridge", "mech_goplus": "s:mech_goplus"}
    rows.append(eval_recipe(
        "06_C1d_plus_goplus_bridges",
        goplus_br_blks,
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5, "goplus_bridge": 0.5, "mech_goplus": 0.5},
        vi_blocks=vi_all,
    )[0])

    # 7. C1e: + GO-Plus cross-ontology external definitions (ChEBI/PR/CL/UBERON + has_participant + ChEBI roles + signed ChEBI)
    full_goplus_blks = {**goplus_br_blks, "goplus_ext": "s:goplus_ext", "goplus_chebi_signed": "s:goplus_chebi_signed"}
    rows.append(eval_recipe(
        "07_C1e_plus_goplus_ext_chebi",
        full_goplus_blks,
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5, "goplus_bridge": 0.5, "mech_goplus": 0.5, "goplus_ext": 0.5, "goplus_chebi_signed": 0.5},
        vi_blocks=vi_all,
    )[0])

    # 8. C1f: + OmniPath signed signaling
    full_ckg_blks = {**full_goplus_blks, "omnipath": "s:omnipath"}
    rows.append(eval_recipe(
        "08_C1f_plus_omnipath_vi",
        full_ckg_blks,
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5, "goplus_bridge": 0.5, "mech_goplus": 0.5, "goplus_ext": 0.5, "goplus_chebi_signed": 0.5, "omnipath": 0.5},
        vi_blocks=vi_all,
    )[0])

    # 9a-d. C1g: Relation-Typed MKL (strict leak-free inner 3-fold CV!)
    rows.append(eval_recipe("09a_C1g_MKL_CKG_VI", full_ckg_blks, "MKL", vi_blocks=vi_all)[0])
    rows.append(eval_recipe("09b_ABL_MKL_CKG_noVI_IDF", full_ckg_blks, "MKL", vi_blocks=())[0])
    rows.append(eval_recipe("09c_C1g_MKL_GOPlus_only_VI", full_goplus_blks, "MKL", vi_blocks=vi_all)[0])
    rows.append(eval_recipe(
        "09d_ABL_MKL_go_obo_only_VI",
        {**go_obo_blks, "mech_go": "s:mech_go"},
        "MKL",
        vi_blocks=vi_all,
    )[0])

    # 10 & 11. C2a (self do(g down)) and C2b (readout CKG smoothing)
    rows.append(eval_recipe("10_C2a_MKL_CKG_VI_selfDO", full_ckg_blks, "MKL", vi_blocks=vi_all, do_self_kd=True)[0])
    rows.append(eval_recipe("11_C2b_MKL_CKG_VI_selfDO_roCKG", full_ckg_blks, "MKL", vi_blocks=vi_all, do_self_kd=True, do_readout_smooth=True)[0])

    # 12. Curveball-shuffled CKG control
    shuf_blks = {k: f"sh:{k}" for k in full_ckg_blks}
    rows.append(eval_recipe(
        "12_CTRL_shuffled_CKG_VI",
        shuf_blks,
        {"complex": 1.0, "direct_go": 1.0, "part_of": 0.5, "tax_go": 0.5, "goplus_bridge": 0.5, "mech_goplus": 0.5, "goplus_ext": 0.5, "goplus_chebi_signed": 0.5, "omnipath": 0.5},
        vi_blocks=vi_all,
    )[0])

    # 13. STRINGdb comparison (fair match for TxPert public graph!)
    rows.append(eval_recipe("13a_STRINGdb_only_krr", {"string": "string"}, {"string": 1.0})[0])
    rows.append(eval_recipe("13b_STRINGdb_plus_untypedGO", {"string": "string", "u": "untyped_go"}, {"string": 1.0, "u": 1.0})[0])
    rows.append(eval_recipe(
        "13c_STRINGdb_plus_CKG_MKL_VI",
        {**full_ckg_blks, "string": "string"},
        "MKL",
        vi_blocks=vi_all + ("string",),
        do_self_kd=True,
    )[0])

    # 14. Track B (Cross-cell-line continuous + CKG fusion)
    if K_other is not None:
        rows.append(eval_recipe("14a_TrackB_other_screen_only", {}, {}, add_other=True, fixed_other_weight=1.0)[0])
        rows.append(eval_recipe("14b_TrackB_other_plus_CKG_MKL", full_ckg_blks, "MKL", vi_blocks=vi_all, add_other=True, do_self_kd=True)[0])

    print(f"  Completed {tag} in {time.time() - t0:.1f}s")
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading GO-Plus 2025-10-10 & 2023-11-15 (pre-Nadig)...")
    ckg_2025 = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    ckg_2023_pre_nadig = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")

    # Preload datasets (ALL strictly dev/train — allow_test=False!)
    f_k562 = load_replogle_gears("replogle_k562_essential", seed=1, allow_test=False)
    f_rpe1 = load_replogle_gears("replogle_rpe1_essential", seed=1, allow_test=False)
    f_hepg2 = load_nadig_dev_fold("hepg2", fold=0, allow_test=False)
    f_jurkat = load_nadig_dev_fold("jurkat", fold=0, allow_test=False)
    f_gwps = load_replogle_gwps(fold=0, strong_only=True, allow_test=False)

    all_g = sorted(
        set(f_k562.train_genes) | set(f_rpe1.train_genes)
        | set(f_hepg2.train_genes) | set(f_hepg2.eval_genes)
        | set(f_jurkat.train_genes) | set(f_jurkat.eval_genes)
        | set(f_gwps.train_genes) | set(f_gwps.eval_genes)
    )
    print(f"Loading STRINGdb v11.5 for {len(all_g)} unique genes...")
    string_feats = load_string_feats(all_g, top_k=30)

    all_rows: List[Dict] = []
    all_rows += run_benchmark_dev("K562_ess_trCV", f_k562, ckg_2025, ["replogle_rpe1_essential"], True, string_feats)
    all_rows += run_benchmark_dev("RPE1_ess_trCV", f_rpe1, ckg_2025, ["replogle_k562_essential"], True, string_feats)
    all_rows += run_benchmark_dev("HepG2_valF1", f_hepg2, ckg_2023_pre_nadig, ["replogle_k562_essential", "replogle_rpe1_essential"], False, string_feats)
    all_rows += run_benchmark_dev("Jurkat_valF1", f_jurkat, ckg_2023_pre_nadig, ["replogle_k562_essential", "replogle_rpe1_essential"], False, string_feats)
    all_rows += run_benchmark_dev("K562_gwps_valF1", f_gwps, ckg_2025, ["replogle_rpe1_essential"], False, string_feats)

    (OUT_DIR / "gate1_results.json").write_text(json.dumps(all_rows, indent=2))
    with open(OUT_DIR / "gate1_change_log.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["dataset", "variant", "n_eval", "r_delta", "r_sys", "r_sys20", "centroid_acc", "retrieval", "l2", "no_cpx_r_delta", "no_cpx_r_sys"])
        for row in all_rows:
            a, nc = row["all"], row["no_cpx"]
            w.writerow([
                row["dataset"], row["variant"], row["n_eval"],
                f"{a['r_delta']:.5f}", f"{a['r_sys']:.5f}", f"{a['r_sys20']:.5f}",
                f"{a['centroid_acc']:.5f}", f"{a['retrieval']:.5f}", f"{a['l2']:.4f}",
                f"{nc.get('r_delta', float('nan')):.5f}", f"{nc.get('r_sys', float('nan')):.5f}",
            ])
    print(f"\nSaved Gate 1 change log to {OUT_DIR / 'gate1_change_log.tsv'}")


if __name__ == "__main__":
    main()
