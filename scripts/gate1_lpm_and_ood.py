"""Additional Gate 1 Dev Benchmarks (strictly allow_test=False):
  1. Ahlmann-Eltze (2025) `lpm_selftrained` baseline across ALL 5 dev splits
     (exact bilinear/SVD coexpression perturbation linear model: embed perturbed genes
     by their readout expression profile across training perturbations, fit ridge regression).
  2. Complex-held-out OOD split on K562_gwps (hold out ENTIRE Complex Portal complexes
     so NO eval gene has any training mate in the same complex — directly testing whether
     GO-Plus logical definitions generalize when direct complex-mate transfer is impossible!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears, load_nadig_dev_fold, load_replogle_gwps
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    idf_cosine_kernel,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
)
from scripts.gate1_round2_goplus import extract_round2_blocks
from scripts.gate1_round3_cosnorm import optimize_mkl_mse, combine_kernels, combine_inner_fold

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GAF = ROOT / "implementation/go_perturb/data/goa_human.gaf.gz"
CPX = ROOT / "data/complexes/complexportal_9606.tsv"
OMNI = ROOT / "data/omnipath_20261027/omnipath_interactions.tsv"
GO_PLUS_2025 = ROOT / "data/go/go-plus-2025-10-10-elk.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"


def eval_lpm_selftrained(tag: str, fold, inner_cv: bool) -> Dict:
    """Ahlmann-Eltze (2025) linear perturbation model using training co-expression embeddings:
    For each perturbation gene g that appears among the measured readout genes, represent g by
    its column vector of training perturbation responses D_train_full[:, col(g)] (PCA-k / cosine kernel),
    then predict Y_eval via ridge regression (genes not measured as readouts fall back to train mean).
    """
    if inner_cv:
        all_genes = list(fold.train_genes)
        D_full_all = fold.D_train_full
        Y_all = fold.D_train_top
        rng = np.random.default_rng(20261208)
        perm = rng.permutation(len(all_genes))
        splits = [(np.concatenate([perm[j::5] for j in range(5) if j != f]), perm[f::5]) for f in range(5)]
    else:
        all_genes = list(fold.train_genes) + list(fold.eval_genes)
        n_tr = len(fold.train_genes)
        D_full_all = np.zeros((len(all_genes), fold.D_train_full.shape[1]), dtype=np.float64)
        D_full_all[:n_tr] = fold.D_train_full
        Y_all = np.vstack([fold.D_train_top, fold.D_eval_top])
        splits = [(np.arange(n_tr), np.arange(n_tr, len(all_genes)))]

    ro_pos = {g: j for j, g in enumerate(fold.readout_genes)}
    eval_indices_all = np.concatenate([va for _, va in splits])
    Y_eval_true = Y_all[eval_indices_all]
    train_mean_ref = np.zeros_like(Y_eval_true)
    preds_all = np.zeros_like(Y_eval_true)
    preds_selfdo = np.zeros_like(Y_eval_true)
    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]

    cov_count = 0
    off = 0
    for tr_idx, va_idx in splits:
        mu = Y_all[tr_idx].mean(axis=0)
        train_mean_ref[off : off + len(va_idx)] = mu[None, :]
        # Build gene co-expression embeddings strictly from D_full_all[tr_idx] (shape n_tr x n_readouts)!
        # Column j is gene j's expression delta across the training perturbations (zero leakage!).
        D_tr = D_full_all[tr_idx]
        D_tr_c = D_tr - D_tr.mean(axis=0, keepdims=True)
        # Top-32 SVD of readout genes on training perturbations (matches Ahlmann-Eltze k=10..32)
        U, S, Vt = np.linalg.svd(D_tr_c, full_matrices=False)
        k = min(32, len(S))
        gene_emb = (Vt[:k].T * S[:k][None, :])  # (n_readouts, k)
        nrm = np.linalg.norm(gene_emb, axis=1, keepdims=True)
        gene_emb = np.where(nrm > 1e-12, gene_emb / np.maximum(nrm, 1e-12), 0.0)

        E = np.zeros((len(all_genes), k), dtype=np.float64)
        for i, g in enumerate(all_genes):
            j = ro_pos.get(g)
            if j is not None:
                E[i] = gene_emb[j]
        cov_count += sum(1 for i in va_idx if all_genes[i] in ro_pos)

        K = E @ E.T
        K_tr = K[np.ix_(tr_idx, tr_idx)]
        eigvals, Q = np.linalg.eigh(K_tr + 1e4)
        eigvals = np.maximum(eigvals, 0.0)
        Y_tr = Y_all[tr_idx]
        best_a, best_mse = 1.0, 1e18
        for a in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            M = (Q * (1.0 / (eigvals + a))) @ Q.T
            loo = Y_tr - (M @ Y_tr) / np.diag(M)[:, None]
            mse = float(np.mean((loo - Y_tr) ** 2))
            if mse < best_mse:
                best_mse, best_a = mse, a
        p_va = krr_fit_predict(K_tr, K[np.ix_(va_idx, tr_idx)], Y_tr, best_a)
        preds_all[off : off + len(va_idx)] = p_va
        preds_selfdo[off : off + len(va_idx)] = apply_self_knockdown_intervention(
            p_va, [all_genes[i] for i in va_idx], top_readouts, [all_genes[i] for i in tr_idx], Y_tr
        )
        off += len(va_idx)

    m = evaluate_predictions(preds_all, Y_eval_true, train_mean_ref)
    m_do = evaluate_predictions(preds_selfdo, Y_eval_true, train_mean_ref)
    s, s_do = summarize_metrics(m), summarize_metrics(m_do)
    print(
        f"  [{tag:15s}] lpm_selftrained (cov={cov_count}/{len(eval_indices_all)}) | "
        f"r_d={s['r_delta']:.4f} r_sys={s['r_sys']:.4f} r_s20={s['r_sys20']:.4f} cent={s['centroid_acc']:.4f} retr={s['retrieval']:.4f} L2={s['l2']:.3f} | "
        f"+selfDO r_d={s_do['r_delta']:.4f} r_sys={s_do['r_sys']:.4f}",
        flush=True,
    )
    return {"dataset": tag, "lpm_selftrained": s, "lpm_selftrained_selfDO": s_do, "coverage": cov_count, "n_eval": int(len(eval_indices_all))}


def eval_gwps_complex_heldout_ood(ckg: OntologyCKG) -> List[Dict]:
    """Hard OOD test strictly inside K562_gwps dev folds {1,2,3,4} (test fold 0 NEVER loaded!):
    Group all genes connected by shared Complex Portal complexes into connected components;
    assign ENTIRE connected components to train vs OOD-val so ZERO eval gene has ANY complex
    mate in training! Directly isolates ontology + GO-Plus generalization without Complex Portal lookup!
    """
    fold = load_replogle_gwps(fold=0, strong_only=True, allow_test=False)
    all_genes = list(fold.train_genes) + list(fold.eval_genes)
    # Build combined D_top and D_full? Wait: fold.D_eval_top only has top_idx, while we ONLY need
    # D_full for inner training genes! Let's run strictly inside fold.train_genes (2,187 genes,
    # where D_train_full is fully available AND zero val/test genes are touched!).
    genes = list(fold.train_genes)
    D_full = fold.D_train_full
    Y_top = fold.D_train_top
    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]

    # Connected components by shared Complex Portal complex
    parent = {g: g for g in genes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    gset = set(genes)
    for _cid, syms in ckg.complex_members.items():
        present = [g for g in syms if g in gset]
        for x in present[1:]:
            union(present[0], x)
    comps: Dict[str, List[int]] = {}
    for i, g in enumerate(genes):
        comps.setdefault(find(g), []).append(i)

    # Sort multi-gene complex components vs singletons, assign 20% of complex components + 20% singletons to OOD-val
    rng = np.random.default_rng(20261208)
    comp_keys = list(comps.keys())
    rng.shuffle(comp_keys)
    va_idx_list, tr_idx_list = [], []
    target_va = int(0.25 * len(genes))
    for ck in comp_keys:
        if len(va_idx_list) < target_va:
            va_idx_list.extend(comps[ck])
        else:
            tr_idx_list.extend(comps[ck])
    tr_idx = np.array(sorted(tr_idx_list), dtype=int)
    va_idx = np.array(sorted(va_idx_list), dtype=int)
    # Verify ZERO complex overlap between tr_idx and va_idx!
    tr_set = {genes[i] for i in tr_idx}
    va_set = {genes[i] for i in va_idx}
    leaked_cpx = sum(1 for g in va_set if any(ckg.complex_members[c] & tr_set for c in ckg.gene_complexes.get(g, ())))
    assert leaked_cpx == 0, f"Complex OOD leak: {leaked_cpx}"
    n_va_in_cpx = sum(1 for g in va_set if ckg.gene_complexes.get(g))
    print(f"\n=== K562_gwps Complex-Held-Out OOD (n_tr={len(tr_idx)}, n_va={len(va_idx)}, va_with_heldout_cpx={n_va_in_cpx}, leaked_mates={leaked_cpx}) ===", flush=True)

    blks = extract_round2_blocks(ckg, genes)
    blk_untyped = {g: {**blks["direct_go"][g], **blks["part_of"][g], **blks["tax_go"][g]} for g in genes}
    blks["untyped_go"] = blk_untyped

    # Inner 3-fold split on tr_idx
    perm = rng.permutation(len(tr_idx))
    inner_splits = [(np.concatenate([perm[j::3] for j in range(3) if j != f]), perm[f::3]) for f in range(3)]

    cache = {}
    def get_k(bname: str, use_vi: bool):
        key = (bname, use_vi)
        if key in cache:
            return cache[key]
        Xb, _ = build_feature_matrix(genes, blks[bname], tr_idx, min_train_df=2, max_train_df=250)
        if use_vi:
            _, w = version_invariant_kernel_loo(Xb[tr_idx], D_full[tr_idx], power=1.0, with_idf=True)
            Kf = apply_weighted_kernel(Xb, w)
        else:
            Kf = idf_cosine_kernel(Xb, tr_idx)
        Xtr = Xb[tr_idx]; Dtr = D_full[tr_idx]
        inl = []
        for itr, iva in inner_splits:
            if use_vi:
                _, wi = version_invariant_kernel_loo(Xtr[itr], Dtr[itr], power=1.0, with_idf=True)
                Ki = apply_weighted_kernel(Xtr, wi)
            else:
                Ki = idf_cosine_kernel(Xtr, itr)
            dk = np.diag(Ki)
            inl.append((Ki[np.ix_(itr, itr)], Ki[np.ix_(iva, itr)], dk[itr], dk[iva]))
        cache[key] = (Kf, inl)
        return Kf, inl

    mu = Y_top[tr_idx].mean(axis=0)
    Y_va = Y_top[va_idx]
    cpx_mask = np.array([bool(ckg.gene_complexes.get(genes[i])) for i in va_idx])

    def run_v(vname: str, bnames: List[str], use_vi: bool = True, self_do: bool = False):
        Ks_full = {}
        fold_Ks = [{} for _ in range(3)]
        for b in bnames:
            Kf, inl = get_k(b, use_vi)
            Ks_full[b] = Kf
            for fi in range(3):
                fold_Ks[fi][b] = inl[fi]
        if len(bnames) == 1:
            w_sel = {bnames[0]: 1.0}
            alphas = (0.3, 1.0, 2.0, 3.0, 6.0, 10.0)
            pf = {a: np.zeros_like(Y_top[tr_idx]) for a in alphas}
            for (itr, iva), fk in zip(inner_splits, fold_Ks):
                kt, kv = combine_inner_fold(fk, w_sel, False)
                diag = np.arange(len(itr))
                for a in alphas:
                    Ka = kt + 1e4; Ka[diag, diag] += a
                    c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                    pf[a][iva] = (kv + 1e4) @ cho_solve((c, low), Y_top[tr_idx][itr], check_finite=False)
            a_sel = float(min(alphas, key=lambda a: float(np.mean((pf[a] - Y_top[tr_idx]) ** 2))))
        else:
            w_sel, a_sel = optimize_mkl_mse(inner_splits, fold_Ks, Y_top[tr_idx], bnames, cos_norm=False)
        K_comb = combine_kernels(Ks_full, w_sel, cos_norm=False)
        pred = krr_fit_predict(K_comb[np.ix_(tr_idx, tr_idx)], K_comb[np.ix_(va_idx, tr_idx)], Y_top[tr_idx], a_sel)
        if self_do:
            pred = apply_self_knockdown_intervention(
                pred, [genes[i] for i in va_idx], top_readouts, [genes[i] for i in tr_idx], Y_top[tr_idx]
            )
        m = evaluate_predictions(pred, Y_va, mu)
        sa = summarize_metrics(m)
        sc = summarize_metrics(m, cpx_mask)
        print(
            f"  [GWPS_CPX_OOD   ] {vname:28s} | r_d={sa['r_delta']:.4f} r_sys={sa['r_sys']:.4f} "
            f"r_s20={sa['r_sys20']:.4f} cent={sa['centroid_acc']:.4f} retr={sa['retrieval']:.4f} L2={sa['l2']:.3f} | "
            f"heldoutCPX r_sys={sc['r_sys']:.4f} | a={a_sel} w={w_sel}",
            flush=True,
        )
        return {"variant": vname, "all": sa, "heldout_cpx": sc, "alpha": a_sel, "w": w_sel}

    rows = []
    rows.append(run_v("OOD_01_untyped_go_IDF", ["untyped_go"], use_vi=False))
    rows.append(run_v("OOD_02_flat_goplus_VI", ["flat_all_goplus"], use_vi=True))
    rows.append(run_v("OOD_03_MKL_go_obo_VI", ["complex", "direct_go", "part_of", "tax_go", "reg1_go_unsigned"], use_vi=True))
    rows.append(run_v("OOD_04_MKL_GOPlus_VI", ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned", "goplus_ext"], use_vi=True))
    rows.append(run_v("OOD_05_MKL_GOPlus_noVI", ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned", "goplus_ext"], use_vi=False))
    rows.append(run_v("OOD_06_MKL_GOPlus_VI_selfDO", ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned", "goplus_ext"], use_vi=True, self_do=True))
    return rows


def main():
    t0 = time.time()
    print("=== Ahlmann-Eltze (2025) lpm_selftrained across all 5 dev splits ===", flush=True)
    lpm_rows = [
        eval_lpm_selftrained("K562_ess_trCV", load_replogle_gears("replogle_k562_essential", 1, allow_test=False), True),
        eval_lpm_selftrained("RPE1_ess_trCV", load_replogle_gears("replogle_rpe1_essential", 1, allow_test=False), True),
        eval_lpm_selftrained("HepG2_valF1", load_nadig_dev_fold("hepg2", 0, allow_test=False), False),
        eval_lpm_selftrained("Jurkat_valF1", load_nadig_dev_fold("jurkat", 0, allow_test=False), False),
        eval_lpm_selftrained("K562_gwps_valF1", load_replogle_gwps(0, strong_only=True, allow_test=False), False),
    ]
    ckg = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    ood_rows = eval_gwps_complex_heldout_ood(ckg)
    out = {"lpm_selftrained": lpm_rows, "gwps_complex_heldout_ood": ood_rows}
    (OUT_DIR / "gate1_lpm_and_ood.json").write_text(json.dumps(out, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {OUT_DIR / 'gate1_lpm_and_ood.json'}")


if __name__ == "__main__":
    main()
