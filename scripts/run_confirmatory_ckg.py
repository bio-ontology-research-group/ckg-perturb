"""Confirmatory Evaluation (Step 2): Frozen CKG-Pert v1.0, Controlled Ablations,
Linear/STRING/Cross-Screen Baselines, and Complex-Held-Out OOD Evaluation.

Implements CONFIRMATORY_CONTRACT.json v1.0.0 (frozen at Git commit 25e16157 prior to
touching any confirmatory test split). Every benchmark's untouched test split is scored
ONCE with frozen hyperparameters and zero test leakage.

Saves:
  - <out_dir>/ckg_confirmatory_<dataset>.json  (summaries, per-fold metrics, learned MKL weights)
  - <out_dir>/ckg_confirmatory_<dataset>_per_pert.npz  (per-perturbation metric vectors + gene IDs
    for exact paired gene-cluster bootstrap 95% CIs and Holm-Bonferroni sign-flip p-values)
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

ORIX_BASE = Path("/mnt/data/u/hohndor/ckg_perturb")
LOCAL_BASE = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
ON_ORIX = ORIX_BASE.exists() and not (LOCAL_BASE / "data/go/go-plus-2025-10-10-elk.json").exists()

if ON_ORIX:
    DATA_ROOT = ORIX_BASE / "data"
    GO_PLUS_2025 = DATA_ROOT / "go/go-plus-2025-10-10-elk.json"
    GO_PLUS_2023 = DATA_ROOT / "go/go-plus-2023-11-15-elk.json"
    GAF = DATA_ROOT / "complexes/goa_human.gaf.gz"
    CPX = DATA_ROOT / "complexes/complexportal_9606.tsv"
    OMNI = DATA_ROOT / "omnipath/omnipath_interactions.tsv"
    STRING_PARQUET = ORIX_BASE / "repos/TxPert/data/graphs/string/v11.5.parquet"
    DEFAULT_OUT = ORIX_BASE / "results/confirmatory"
else:
    DATA_ROOT = LOCAL_BASE / "data"
    GO_PLUS_2025 = DATA_ROOT / "go/go-plus-2025-10-10-elk.json"
    GO_PLUS_2023 = DATA_ROOT / "go/go-plus-2023-11-15-elk.json"
    GAF = LOCAL_BASE / "implementation/go_perturb/data/goa_human.gaf.gz"
    CPX = DATA_ROOT / "complexes/complexportal_9606.tsv"
    OMNI = DATA_ROOT / "omnipath_20261027/omnipath_interactions.tsv"
    STRING_PARQUET = LOCAL_BASE / "literature/ismb_2027_perturb/repos/TxPert/data/graphs/string/v11.5.parquet"
    DEFAULT_OUT = PKG_DIR / "results/confirmatory"

import ckg_perturb.datasets as ds_mod

if ON_ORIX:
    ds_mod.GEARS_DIR = DATA_ROOT / "gears_pert_data"
    ds_mod.PERT_DIR = DATA_ROOT / "perturbseq"
    ds_mod.NADIG_DIR = DATA_ROOT / "nadig"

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
)

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")
ALPHAS_FULL = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0)


def load_string_feats(genes: List[str], top_k: int = 30) -> Dict[str, Dict[str, float]]:
    """STRINGdb v11.5 top-k normalized neighbors (identical to TxPert public graph)."""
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


def other_screen_kernel(genes: List[str], source_datasets: List[str]) -> np.ndarray:
    """Continuous cosine kernel from other cell-line perturbation screens (Track B)."""
    n = len(genes)
    K_sum = np.zeros((n, n), dtype=np.float64)
    for ds in source_datasets:
        z = np.load(ds_mod.GEARS_DIR / ds / "pseudobulk.npz", allow_pickle=True)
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


def fit_predict_lpm_selftrained(fold: PerturbFold) -> Tuple[np.ndarray, int]:
    """Ahlmann-Eltze (2025) linear perturbation model using training co-expression embeddings."""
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


def run_benchmark(
    ds_name: str,
    folds: List[PerturbFold],
    ckg: OntologyCKG,
    source_screens: List[str],
    out_dir: Path,
) -> Dict:
    t0 = time.time()
    print(f"\n================ CONFIRMATORY: {ds_name} ({len(folds)} splits) ================", flush=True)

    # Universe of genes across all splits for one-time ontology & STRING extraction
    all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    blks_all = ckg.extract_ckg_v1_blocks(all_u_genes)
    # Curveball-shuffled version of the 7 frozen CKG v1.0 blocks (preserving exact degree sequences)
    shuf_blks_all = {
        f"shuf_{b}": curveball_shuffle_features(all_u_genes, blks_all[b], seed=20261208 + i)
        for i, b in enumerate(CKG_V1_BLOCKS)
    }
    str_feats_all = load_string_feats(all_u_genes, top_k=30)
    K_other_u = other_screen_kernel(all_u_genes, source_screens) if source_screens else None
    u2i = {g: i for i, g in enumerate(all_u_genes)}

    # Collect per-variant per-perturbation metric vectors across all folds/seeds
    variant_names = [
        "train_mean",
        "lpm_selftrained",
        "lpm_selftrained_selfDO",
        "untyped_go_krr",
        "flat_goplus_vi",
        "mkl_go_obo_vi",
        "mkl_goplus_no_vi",
        "ckg_pert_no_selfdo",
        "ckg_pert",
        "shuffled_ckg",
        "string_only",
        "string_plus_untyped_go",
        "string_plus_ckg_pert",
        "track_b_other_only",
        "track_b_other_plus_ckg_pert",
    ]
    per_var_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {
        v: {mk: [] for mk in METRIC_KEYS} for v in variant_names
    }
    per_var_details: Dict[str, List[Dict]] = {v: [] for v in variant_names}

    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    has_cpx_all: List[bool] = []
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

        # Strata masks for this split
        tr_set = set(fold.train_genes)
        for g in fold.eval_genes:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            has_cpx_all.append(bool(ckg.gene_complexes.get(g)))
        eval_genes_all.extend(fold.eval_genes)
        fold_ids_all.extend([f_i] * len(fold.eval_genes))

        # Inner 3-fold split strictly inside tr_idx (frozen seed 20261208 + f_i)
        rng = np.random.default_rng(20261208 + f_i)
        perm = rng.permutation(n_tr)
        n_inner = 3
        inner_splits = [
            (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
            for f in range(n_inner)
        ]

        # Build feature block dictionary for this split's gene ordering
        blk_reg: Dict[str, Dict[str, Dict[str, float]]] = {
            **{k: blks_all[k] for k in blks_all},
            **shuf_blks_all,
            "string": str_feats_all,
        }
        k_cache: Dict[Tuple[str, bool], Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = {}

        def get_k(bname: str, use_vi: bool):
            key = (bname, use_vi)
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
            Xb, _ = build_feature_matrix(all_genes, blk_reg[bname], tr_idx, min_train_df=2, max_train_df=250)
            if use_vi:
                _, w = version_invariant_kernel_loo(Xb[tr_idx], fold.D_train_full, power=1.0, use_odds=False, with_idf=True)
                K_full = apply_weighted_kernel(Xb, w)
            else:
                K_full = idf_cosine_kernel(Xb, tr_idx)
            X_tr = Xb[tr_idx]
            D_tr = fold.D_train_full
            inl = []
            for itr, iva in inner_splits:
                if use_vi:
                    _, wi = version_invariant_kernel_loo(X_tr[itr], D_tr[itr], power=1.0, use_odds=False, with_idf=True)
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

        def run_krr(vname: str, bspecs: List[Tuple[str, bool]], self_do: bool = False):
            Ks_full = {}
            fold_Ks = [{} for _ in range(n_inner)]
            bnames = []
            for bname, use_vi in bspecs:
                Kf, inl = get_k(bname, use_vi)
                Ks_full[bname] = Kf
                for fi in range(n_inner):
                    fold_Ks[fi][bname] = inl[fi]
                bnames.append(bname)
            if len(bnames) == 1:
                w_sel = {bnames[0]: 1.0}
                a_sel = select_single_alpha_mse(inner_splits, fold_Ks, Y_tr, bnames[0], alphas_full=ALPHAS_FULL)
            else:
                w_sel, a_sel = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, bnames, cos_norm=False, alphas_full=ALPHAS_FULL)
            K_comb = combine_kernels(Ks_full, w_sel, cos_norm=False)
            pred = krr_fit_predict(K_comb[np.ix_(tr_idx, tr_idx)], K_comb[np.ix_(va_idx, tr_idx)], Y_tr, a_sel)
            if self_do:
                pred = apply_self_knockdown_intervention(pred, fold.eval_genes, top_readouts, fold.train_genes, Y_tr)
            record(vname, pred, {"alpha": a_sel, "w": w_sel})
            return pred, w_sel, a_sel

        # 1. train_mean
        record("train_mean", np.broadcast_to(mu_tr[None, :], Y_ev.shape).copy(), {})

        # 2. lpm_selftrained (+ selfDO)
        pred_lpm, cov = fit_predict_lpm_selftrained(fold)
        lpm_cov_total += cov
        record("lpm_selftrained", pred_lpm, {"coverage": cov})
        pred_lpm_do = apply_self_knockdown_intervention(pred_lpm, fold.eval_genes, top_readouts, fold.train_genes, Y_tr)
        record("lpm_selftrained_selfDO", pred_lpm_do, {"coverage": cov})

        # 3. untyped_go_krr (IDF-cosine, no VI)
        run_krr("untyped_go_krr", [("untyped_go", False)], self_do=False)

        # 4. flat_goplus_vi (identical materialized facts, NO block separation, WITH VI)
        run_krr("flat_goplus_vi", [("flat_all_goplus", True)], self_do=False)

        # 5. mkl_go_obo_vi (go.obo + Complex Portal MKL + VI, NO GO-Plus)
        run_krr("mkl_go_obo_vi", [(b, True) for b in GO_OBO_V1_BLOCKS], self_do=False)

        # 6. mkl_goplus_no_vi (7-block GO-Plus CKG MKL, NO VI)
        run_krr("mkl_goplus_no_vi", [(b, False) for b in CKG_V1_BLOCKS], self_do=False)

        # 7 & 8. ckg_pert_no_selfdo and ckg_pert (FROZEN CKG-Pert v1.0!)
        pred_ckg, w_ckg, a_ckg = run_krr("ckg_pert_no_selfdo", [(b, True) for b in CKG_V1_BLOCKS], self_do=False)
        pred_ckg_do = apply_self_knockdown_intervention(pred_ckg, fold.eval_genes, top_readouts, fold.train_genes, Y_tr)
        record("ckg_pert", pred_ckg_do, {"alpha": a_ckg, "w": w_ckg})

        # 9. shuffled_ckg (degree-preserving curveball-shuffled 7-block CKG + VI + MKL)
        run_krr("shuffled_ckg", [(f"shuf_{b}", True) for b in CKG_V1_BLOCKS], self_do=False)

        # 10-12. STRING + GO/CKG fusion
        run_krr("string_only", [("string", False)], self_do=False)
        run_krr("string_plus_untyped_go", [("string", False), ("untyped_go", False)], self_do=False)
        run_krr("string_plus_ckg_pert", [("string", False)] + [(b, True) for b in CKG_V1_BLOCKS], self_do=True)

        # 13-14. Track B cross-screen continuous kernel + CKG-Pert
        if K_other_u is not None:
            run_krr("track_b_other_only", [("_other", False)], self_do=False)
            run_krr("track_b_other_plus_ckg_pert", [("_other", False)] + [(b, True) for b in CKG_V1_BLOCKS], self_do=True)

        print(f"  Finished split {f_i + 1}/{len(folds)} ({fold.name}, n_tr={n_tr}, n_ev={len(fold.eval_genes)}) in {time.time() - ft0:.1f}s", flush=True)

    # Concatenate per-perturbation vectors and summarize
    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    has_cpx_arr = np.array(has_cpx_all, dtype=bool)
    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
        "has_cpx_mask": has_cpx_arr,
    }
    summary_rows: Dict[str, Dict] = {}
    print(f"\n--- Summary: {ds_name} (n_obs={len(eval_genes_all)}, n_no_cpx={int(no_cpx_arr.sum())}, lpm_cov={lpm_cov_total}) ---", flush=True)
    for v in variant_names:
        if not per_var_metrics[v]["r_sys"]:
            continue
        m_cat = {mk: np.concatenate(per_var_metrics[v][mk]) for mk in METRIC_KEYS}
        for mk, arr in m_cat.items():
            npz_payload[f"{v}__{mk}"] = arr
        s_all = summarize_metrics(m_cat)
        s_nc = summarize_metrics(m_cat, no_cpx_arr) if no_cpx_arr.any() else {}
        s_hc = summarize_metrics(m_cat, has_cpx_arr) if has_cpx_arr.any() else {}
        summary_rows[v] = {
            "all": s_all,
            "no_cpx": s_nc,
            "has_cpx": s_hc,
            "per_split": per_var_details[v],
        }
        print(
            f"  {v:28s} | r_sys={s_all['r_sys']:.4f} r_s20={s_all['r_sys20']:.4f} "
            f"r_d={s_all['r_delta']:.4f} cent={s_all['centroid_acc']:.4f} retr={s_all['retrieval']:.4f} "
            f"L2={s_all['l2']:.3f} top20MSE={s_all['top20_mse']:.4f} | noCPX r_sys={s_nc.get('r_sys', float('nan')):.4f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"ckg_confirmatory_{ds_name}.json"
    out_npz = out_dir / f"ckg_confirmatory_{ds_name}_per_pert.npz"
    out_json.write_text(json.dumps({
        "dataset": ds_name,
        "contract_version": "1.0.0",
        "n_obs": len(eval_genes_all),
        "n_unique_genes": len(set(eval_genes_all)),
        "n_no_cpx": int(no_cpx_arr.sum()),
        "n_has_cpx": int(has_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "variants": summary_rows,
    }, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    print(f"Saved {out_json} and {out_npz} ({time.time() - t0:.1f}s)", flush=True)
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
    ckg_2025 = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI) if need_2025 else None
    ckg_2023 = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231") if need_2023 else None

    for ds in args.datasets:
        if ds == "replogle_k562_essential":
            folds = [load_replogle_gears("replogle_k562_essential", s, allow_test=True) for s in (1, 2)]
            run_benchmark(ds, folds, ckg_2025, ["replogle_rpe1_essential"], args.out_dir)
        elif ds == "replogle_rpe1_essential":
            folds = [load_replogle_gears("replogle_rpe1_essential", s, allow_test=True) for s in (1, 2)]
            run_benchmark(ds, folds, ckg_2025, ["replogle_k562_essential"], args.out_dir)
        elif ds == "nadig_hepg2":
            folds = load_nadig_outer_folds("hepg2", allow_test=True)
            run_benchmark(ds, folds, ckg_2023, ["replogle_k562_essential", "replogle_rpe1_essential"], args.out_dir)
        elif ds == "nadig_jurkat":
            folds = load_nadig_outer_folds("jurkat", allow_test=True)
            run_benchmark(ds, folds, ckg_2023, ["replogle_k562_essential", "replogle_rpe1_essential"], args.out_dir)
        elif ds == "replogle_k562_gwps":
            folds = load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208)
            run_benchmark(ds, folds, ckg_2025, ["replogle_rpe1_essential"], args.out_dir)
        elif ds == "replogle_k562_gwps_cpx_ood":
            folds = load_replogle_gwps_cpx_ood_folds(ckg_2025, strong_only=True, allow_test=True, seed=20261208)
            run_benchmark(ds, folds, ckg_2025, ["replogle_rpe1_essential"], args.out_dir)
        else:
            raise ValueError(f"Unknown dataset: {ds}")


if __name__ == "__main__":
    main()
