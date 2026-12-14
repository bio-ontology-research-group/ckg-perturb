"""Full confirmatory & cross-screen evaluation of:
  1. OWL-Complex & GAF 2.2 RO-qualifier ontology kernel (OWL_RO_5BLOCKS: Complex Portal,
     ELK-entailed GO:0032991 protein-containing complex subtree + complex-targeted GO-Plus
     EquivalentClasses bridges, GAF involved_in/acts_upstream_of BP, enables MF, located_in CC)
  2. Mean-Orthogonalized Direction-Magnitude Decoupled MKL (DM-OrthMKL) with zero mean-axis
     shrinkage inflation (exact MSE parallel component + 1-parameter L2-optimal orthogonal scale).

Evaluates a clean factorial suite across all eight Perturb-seq screens (5 active screens,
complex-held-out GWPS OOD, Orion HEK293T, and Orion HCT116) on exact matched folds and readouts:
  - owl_ro_5blk_mse[_selfDO]
  - flat_owl_ro_concat_mse_selfDO                  (strict information-matched flat control, MSE)
  - cpx_vs_rest_2block_dmorth_selfDO               (DM-OrthMKL on 2-block IDF)
  - flat_owl_ro_concat_dmorth_selfDO               (strict information-matched flat control, DM-Orth)
  - owl_ro_nobridge_dmorth_selfDO                  (ablation without GO-Plus complex bridges)
  - owl_ro_5blk_dmorth[_selfDO]                    (CKG-Orth: OWL_RO_5BLOCKS + DM-OrthMKL)
  - KRR_PRESAGE_F40_TierMKL_DMOrth_selfDO          (multi-source DM-OrthMKL, zero new sources)
  - KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_DMOrth_selfDO
  - KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO
  - KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO (Tier-MKL + CKG-Orth)

Supports --fold <int> and --merge for parallel per-fold execution on cluster CPU nodes.
Writes separate files `ckg_owl_dmorth_<dataset>.{json,_per_pert.npz,_predictions.npz}` without
modifying any prior confirmatory or registered prospective files.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import load_replogle_gwps_cpx_ood_folds
from ckg_perturb.metrics import (
    evaluate_predictions,
    mean_orth_pearson_rows,
    summarize_metrics,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    idf_cosine_kernel,
    krr_fit_predict,
    make_component_grouped_inner_splits,
    make_random_feature_partition,
    optimize_mkl_dm_orth,
    optimize_mkl_mse,
    predict_dm_orth,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import OWL_RO_5BLOCKS, OntologyCKG
from scripts.run_fusion_controls import _load_presage_kernels, load_dataset_and_ckg
from scripts.run_hct116_prospective import load_orion_hct116
from scripts.run_orion_prospective import load_orion_hek293t
from scripts.run_presage_reweight_controls import PRESAGE_TIERS, TIER_NAMES

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys_orth", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def _build_idf_family(
    all_g: List[str],
    n_tr: int,
    blks: Dict[str, Dict[str, Dict[str, float]]],
    block_names: List[str],
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    tr_idx = np.arange(n_tr)
    K_full: Dict[str, np.ndarray] = {}
    for b in block_names:
        X, _ = build_feature_matrix(all_g, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        K_full[b] = idf_cosine_kernel(X, tr_idx) if X.shape[1] > 0 else np.zeros((len(all_g), len(all_g)))
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for itr, iva in inner_splits:
        ones_tr = np.ones(len(itr), dtype=np.float64)
        ones_va = np.ones(len(iva), dtype=np.float64)
        fk: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for b in block_names:
            X, _ = build_feature_matrix(all_g[:n_tr], blks[b], itr, min_train_df=2, max_train_df=250)
            Kb = idf_cosine_kernel(X, itr) if X.shape[1] > 0 else np.zeros((n_tr, n_tr))
            fk[b] = (Kb[np.ix_(itr, itr)], Kb[np.ix_(iva, itr)], ones_tr, ones_va)
        fold_Ks.append(fk)
    return K_full, fold_Ks


def run_screen(
    dataset: str,
    orion_dir: Optional[Path] = None,
    only_fold: Optional[int] = None,
    merge_only: bool = False,
    stage: str = "all",
    pre2022: bool = False,
) -> Dict:
    t0 = time.time()
    is_replogle = dataset.startswith("replogle_")
    use_pre2022 = bool(pre2022 and is_replogle)
    tag_pre = "_pre2022" if use_pre2022 else ""
    print(f"\n=== OWL-RO + DM-OrthMKL EVALUATION on {dataset} (pre2022={use_pre2022}, fold={only_fold}, stage={stage}, merge={merge_only}) ===", flush=True)
    is_hek = dataset == "orion_hek293t"
    is_hct = dataset == "orion_hct116"
    is_orion = is_hek or is_hct
    is_ood = dataset == "replogle_k562_gwps_cpx_ood"
    cache_dir = OUT_DIR / f"owl_dmorth{tag_pre}_cache_{dataset}"
    go_2022_p = PATHS.go_plus_2025.parent / "go-plus-2022-05-16.json"

    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    if is_orion:
        assert orion_dir is not None
        if is_hek:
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
        u2i = {g: i for i, g in enumerate(all_u_genes)}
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
        ckg_split = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True)
        folds = load_replogle_gwps_cpx_ood_folds(ckg_split, strong_only=True, allow_test=True, seed=20261208)
        if use_pre2022:
            ckg = OntologyCKG.load(go_2022_p, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20220531", include_ldefs=True)
        else:
            ckg = ckg_split
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        fold_specs = []
        for fi, fl in enumerate(folds):
            fold_specs.append({
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            })
    else:
        folds, ckg = load_dataset_and_ckg(dataset)
        if use_pre2022:
            ckg = OntologyCKG.load(go_2022_p, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20220531", include_ldefs=True)
        all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
        u2i = {g: i for i, g in enumerate(all_u_genes)}
        fold_specs = []
        for fi, fl in enumerate(folds):
            fold_specs.append({
                "fold_i": fi,
                "train_genes": list(fl.train_genes),
                "eval_genes": list(fl.eval_genes),
                "top_readouts": [fl.readout_genes[i] for i in fl.top_idx],
                "D_train_top": fl.D_train_top,
                "D_eval_top": fl.D_eval_top,
                "untouched": (fi == 0),
                "inner_seed": 20261208 + fi,
            })

    run_standalone = stage in ("all", "standalone")
    run_presage = (not is_ood) and (not merge_only) and stage in ("all", "presage")
    has_presage = run_presage
    if not merge_only:
        blks_owl = ckg.extract_owl_ro_blocks(all_u_genes)
        if run_standalone:
            blks_v1 = ckg.extract_ckg_v1_blocks(all_u_genes)
            owl_block_sizes = [
                len({k for g in all_u_genes for k in blks_owl[b].get(g, ())}) for b in OWL_RO_5BLOCKS
            ]
            rand5_owl = make_random_feature_partition(
                all_u_genes,
                blks_owl["flat_owl_ro_concat"],
                n_groups=5,
                seed=20261213,
                block_sizes=owl_block_sizes,
            )
            blks_u = {
                **blks_owl,
                **rand5_owl,
                "flat_non_cpx_goplus": blks_v1["flat_non_cpx_goplus"],
                "untyped_go": blks_v1["untyped_go"],
            }
            del blks_v1, rand5_owl
        else:
            blks_u = {"complex": blks_owl["complex"], "owl_go_cpx_bridged": blks_owl["owl_go_cpx_bridged"]}
    else:
        blks_u = {}
    K_tiers_u = {t: _load_presage_kernels(all_u_genes, fl) for t, fl in PRESAGE_TIERS.items()} if run_presage else {}

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    v_preds: Dict[str, List[np.ndarray]] = {}
    v_meta: Dict[str, List[dict]] = {}
    obs_all: List[np.ndarray] = []
    mu_all: List[np.ndarray] = []
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    in_cp_all: List[bool] = []
    in_owl_cpx_all: List[bool] = []
    no_cpx_all: List[bool] = []
    untouched_all: List[bool] = []
    readout_genes_ref: Optional[List[str]] = None

    go_cpx_set = ckg.owl_protein_complex_classes()

    if merge_only:
        for fs in fold_specs:
            fi = fs["fold_i"]
            stage_files = []
            if (cache_dir / f"fold_{fi}.npz").exists():
                stage_files.append((cache_dir / f"fold_{fi}.npz", cache_dir / f"fold_{fi}_meta.json"))
            else:
                for st in ("standalone", "presage"):
                    p_st = cache_dir / f"fold_{fi}_{st}.npz"
                    if p_st.exists():
                        stage_files.append((p_st, cache_dir / f"fold_{fi}_{st}_meta.json"))
            assert stage_files, f"Missing cached fold {fi} files in {cache_dir}"
            for s_idx, (zp, mp) in enumerate(stage_files):
                zf = np.load(zp, allow_pickle=True)
                jm = json.loads(mp.read_text())
                if s_idx == 0:
                    eval_genes_all.extend([str(g) for g in zf["genes"]])
                    fold_ids_all.extend(zf["fold_ids"].astype(int).tolist())
                    in_cp_all.extend(zf["in_cp_mask"].astype(bool).tolist())
                    in_owl_cpx_all.extend(zf["in_owl_cpx_mask"].astype(bool).tolist())
                    no_cpx_all.extend(zf["no_cpx_mask"].astype(bool).tolist())
                    untouched_all.extend(zf["untouched_mask"].astype(bool).tolist())
                    obs_all.append(zf["obs_delta"])
                    mu_all.append(zf["train_mean_delta"])
                    if readout_genes_ref is None and "readout_genes" in zf.files:
                        readout_genes_ref = [str(g) for g in zf["readout_genes"]]
                for v, mlist in jm.items():
                    v_metrics.setdefault(v, {mk: [] for mk in METRIC_KEYS})
                    for mk in METRIC_KEYS:
                        v_metrics[v][mk].append(zf[f"{v}__{mk}"])
                    v_preds.setdefault(v, []).append(zf[f"pred__{v}"])
                    v_meta.setdefault(v, []).extend(mlist)
        run_specs = []
    else:
        run_specs = [fs for fs in fold_specs if only_fold is None or fs["fold_i"] == only_fold]

    RAND5_BLOCKS = [f"rand_grp_{b}" for b in range(5)]
    block_list = (
        list(OWL_RO_5BLOCKS) + RAND5_BLOCKS + ["owl_go_cpx", "flat_owl_ro_concat", "flat_non_cpx_goplus", "untyped_go"]
        if run_standalone
        else ["complex", "owl_go_cpx_bridged"]
    )

    for fs in run_specs:
        t_f = time.time()
        fi = fs["fold_i"]
        tr_g = fs["train_genes"]
        ev_g = fs["eval_genes"]
        all_g = tr_g + ev_g
        idx_u = np.array([u2i[g] for g in all_g], dtype=np.int64)
        n_tr = len(tr_g)
        Y_tr_top = fs["D_train_top"]
        Y_ev_top = fs["D_eval_top"]
        tr_mean = Y_tr_top.mean(axis=0)
        top_readouts = fs["top_readouts"]
        if readout_genes_ref is None:
            readout_genes_ref = list(top_readouts)

        obs_all.append(Y_ev_top.astype(np.float16))
        mu_all.append(np.broadcast_to(tr_mean[None, :], Y_ev_top.shape).astype(np.float32))

        tr_set = set(tr_g)
        for g in ev_g:
            in_cp_all.append(bool(ckg.gene_complexes.get(g)))
            in_owl_cpx_all.append(bool(ckg.gene_gaf_partof.get(g, set()) & go_cpx_set))
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            untouched_all.append(fs["untouched"])
        eval_genes_all.extend(ev_g)
        fold_ids_all.extend([fi] * len(ev_g))

        # Exact inner splits matching confirmatory / Orion scripts
        if is_ood:
            inner_standalone, _ = make_component_grouped_inner_splits(
                tr_g, ckg.gene_complexes, ckg.complex_members, n_splits=3, seed=fs["inner_seed"]
            )
            inner_tier = inner_standalone
        elif is_orion:
            irng = np.random.default_rng(fs["inner_seed"])
            iperm = irng.permutation(n_tr)
            ibins = np.array_split(iperm, 3)
            inner_standalone = [(np.setdiff1d(np.arange(n_tr), c), np.sort(c)) for c in ibins]
            inner_tier = inner_standalone
        else:
            irng_s = np.random.default_rng(fs["inner_seed"])
            iperm_s = irng_s.permutation(n_tr)
            inner_standalone = [
                (np.concatenate([iperm_s[j::3] for j in range(3) if j != k]), iperm_s[k::3])
                for k in range(3)
            ]
            irng_t = np.random.default_rng(fs["inner_seed"])
            iperm_t = irng_t.permutation(n_tr)
            ibins_t = np.array_split(iperm_t, 3)
            inner_tier = [(np.concatenate([ibins_t[j] for j in range(3) if j != k]), ibins_t[k]) for k in range(3)]

        def with_do(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, ev_g, top_readouts, tr_g, Y_tr_top)

        def record(name: str, pred: np.ndarray, meta: dict) -> None:
            m = evaluate_predictions(pred, Y_ev_top, tr_mean)
            m["r_sys_orth"] = mean_orth_pearson_rows(pred, Y_ev_top, tr_mean)
            v_metrics.setdefault(name, {mk: [] for mk in METRIC_KEYS})
            for mk in METRIC_KEYS:
                v_metrics[name][mk].append(m[mk])
            v_preds.setdefault(name, []).append(pred.astype(np.float16))
            v_meta.setdefault(name, []).append(meta)

        blks_g = {b: {g: blks_u[b][g] for g in all_g} for b in block_list}
        K_full, fold_Ks = _build_idf_family(all_g, n_tr, blks_g, block_list, inner_standalone)

        if run_standalone:
            # 1. OWL_RO_5BLOCKS under standard MSE MKL (pure representation gain)
            w_om, a_om = optimize_mkl_mse(inner_standalone, fold_Ks, Y_tr_top, list(OWL_RO_5BLOCKS))
            K_om = combine_kernels(K_full, w_om)
            p_om = krr_fit_predict(K_om[:n_tr, :n_tr], K_om[n_tr:, :n_tr], Y_tr_top, a_om)
            record("owl_ro_5blk_mse", p_om, {"fold": fi, "w": w_om, "alpha": a_om})
            record("owl_ro_5blk_mse_selfDO", with_do(p_om), {"fold": fi, "w": w_om, "alpha": a_om})

            # 1b. Fixed equal-weight block-normalized OWL_RO_5BLOCKS (isolates block norm from MKL weight tuning)
            w_eq = {b: 1.0 for b in OWL_RO_5BLOCKS}
            K_eq = combine_kernels(K_full, w_eq)
            eq_folds = []
            for k_i, (itr, iva) in enumerate(inner_standalone):
                K_tr_eq = sum(fold_Ks[k_i][b][0] for b in OWL_RO_5BLOCKS) / float(len(OWL_RO_5BLOCKS))
                K_va_eq = sum(fold_Ks[k_i][b][1] for b in OWL_RO_5BLOCKS) / float(len(OWL_RO_5BLOCKS))
                eq_folds.append({"eq": (K_tr_eq, K_va_eq, np.ones(len(itr)), np.ones(len(iva)))})
            a_eq = select_single_alpha_mse(inner_standalone, eq_folds, Y_tr_top, "eq")
            p_eq = krr_fit_predict(K_eq[:n_tr, :n_tr], K_eq[n_tr:, :n_tr], Y_tr_top, a_eq)
            record("owl_ro_5blk_eqnorm_mse_selfDO", with_do(p_eq), {"fold": fi, "w": w_eq, "alpha": a_eq})
            del K_eq, eq_folds

            # 1c. Information-identical randomized 5-block partition (exact feature content, block sizes, & 5-weight tuning budget)
            w_r5, a_r5 = optimize_mkl_mse(inner_standalone, fold_Ks, Y_tr_top, RAND5_BLOCKS)
            K_r5 = combine_kernels(K_full, w_r5)
            p_r5 = krr_fit_predict(K_r5[:n_tr, :n_tr], K_r5[n_tr:, :n_tr], Y_tr_top, a_r5)
            record("rand_5blk_owl_mse_selfDO", with_do(p_r5), {"fold": fi, "w": w_r5, "alpha": a_r5})
            fit_r5d = optimize_mkl_dm_orth(inner_standalone, fold_Ks, Y_tr_top, RAND5_BLOCKS, fit_mse_alpha=False)
            p_r5d = predict_dm_orth(K_full, n_tr, Y_tr_top, fit_r5d, pred_mse_base=p_r5)
            record("rand_5blk_owl_dmorth_selfDO", with_do(p_r5d), {"fold": fi, **fit_r5d})
            del K_r5

            # 2. Strict information-matched flat union control under MSE
            a_fl = select_single_alpha_mse(inner_standalone, fold_Ks, Y_tr_top, "flat_owl_ro_concat")
            p_fl = krr_fit_predict(
                K_full["flat_owl_ro_concat"][:n_tr, :n_tr],
                K_full["flat_owl_ro_concat"][n_tr:, :n_tr],
                Y_tr_top,
                a_fl,
            )
            record("flat_owl_ro_concat_mse_selfDO", with_do(p_fl), {"fold": fi, "alpha": a_fl})

            # 3. DM-OrthMKL on existing 2-block Complex | flat GO (IDF), parallel-locked to its MSE baseline
            w_2m, a_2m = optimize_mkl_mse(inner_standalone, fold_Ks, Y_tr_top, ["complex", "flat_non_cpx_goplus"])
            K_2m = combine_kernels(K_full, w_2m)
            p_2m = krr_fit_predict(K_2m[:n_tr, :n_tr], K_2m[n_tr:, :n_tr], Y_tr_top, a_2m)
            if use_pre2022:
                record("cpx_vs_rest_2block_idf_selfDO", with_do(p_2m), {"fold": fi, "w": w_2m, "alpha": a_2m})
                a_ug = select_single_alpha_mse(inner_standalone, fold_Ks, Y_tr_top, "untyped_go")
                p_ug = krr_fit_predict(K_full["untyped_go"][:n_tr, :n_tr], K_full["untyped_go"][n_tr:, :n_tr], Y_tr_top, a_ug)
                record("untyped_go_krr_selfDO", with_do(p_ug), {"fold": fi, "alpha": a_ug})
            fit_2d = optimize_mkl_dm_orth(inner_standalone, fold_Ks, Y_tr_top, ["complex", "flat_non_cpx_goplus"], fit_mse_alpha=False)
            p_2d = predict_dm_orth(K_full, n_tr, Y_tr_top, fit_2d, pred_mse_base=p_2m)
            record("cpx_vs_rest_2block_dmorth_selfDO", with_do(p_2d), {"fold": fi, **fit_2d})
            del K_2m

            # 4. Strict information-matched flat union control under DM-OrthMKL (parallel-locked to p_fl)
            fit_fd = optimize_mkl_dm_orth(inner_standalone, fold_Ks, Y_tr_top, ["flat_owl_ro_concat"], fit_mse_alpha=False)
            p_fd = predict_dm_orth(K_full, n_tr, Y_tr_top, fit_fd, pred_mse_base=p_fl)
            record("flat_owl_ro_concat_dmorth_selfDO", with_do(p_fd), {"fold": fi, **fit_fd})

            # 5. Ablation: OWL_RO_5BLOCKS WITHOUT GO-Plus complex-targeted bridges under DM-OrthMKL (parallel-locked to its MSE baseline)
            nobridge_blocks = ["complex", "owl_go_cpx", "gaf_bp_up", "gaf_mf", "gaf_loc"]
            w_nbm, a_nbm = optimize_mkl_mse(inner_standalone, fold_Ks, Y_tr_top, nobridge_blocks)
            K_nbm = combine_kernels(K_full, w_nbm)
            p_nbm = krr_fit_predict(K_nbm[:n_tr, :n_tr], K_nbm[n_tr:, :n_tr], Y_tr_top, a_nbm)
            fit_nb = optimize_mkl_dm_orth(inner_standalone, fold_Ks, Y_tr_top, nobridge_blocks, fit_mse_alpha=False)
            p_nb = predict_dm_orth(K_full, n_tr, Y_tr_top, fit_nb, pred_mse_base=p_nbm)
            record("owl_ro_nobridge_dmorth_selfDO", with_do(p_nb), {"fold": fi, **fit_nb})
            del K_nbm

            # 5b. Untempered (power=0) correlation-selected DM-OrthMKL control (isolates power tempering from orthogonal MKL)
            fit_od_p0 = optimize_mkl_dm_orth(inner_standalone, fold_Ks, Y_tr_top, list(OWL_RO_5BLOCKS), powers=(0.0,), fit_mse_alpha=False)
            p_od_p0 = predict_dm_orth(K_full, n_tr, Y_tr_top, fit_od_p0, pred_mse_base=p_om)
            record("owl_ro_5blk_dmorth_p0_selfDO", with_do(p_od_p0), {"fold": fi, **fit_od_p0})

            # 6. OWL-Orth standalone: OWL_RO_5BLOCKS + DM-OrthMKL (exact parallel lock to p_om)
            fit_od = optimize_mkl_dm_orth(inner_standalone, fold_Ks, Y_tr_top, list(OWL_RO_5BLOCKS), fit_mse_alpha=False)
            p_od = predict_dm_orth(K_full, n_tr, Y_tr_top, fit_od, pred_mse_base=p_om)
            record("owl_ro_5blk_dmorth", p_od, {"fold": fi, **fit_od})
            record("owl_ro_5blk_dmorth_selfDO", with_do(p_od), {"fold": fi, **fit_od})

            del K_om
            for bk_del in list(K_full.keys()):
                if bk_del not in ("complex", "owl_go_cpx_bridged"):
                    del K_full[bk_del]
                    for fk in fold_Ks:
                        fk.pop(bk_del, None)
            gc.collect()

        # 7. Multi-source PRESAGE Tier-MKL + OWL-Complex + DM-OrthMKL
        if has_presage:
            K_full_t: Dict[str, np.ndarray] = {t: K_tiers_u[t][np.ix_(idx_u, idx_u)] for t in TIER_NAMES}
            K_full_t["complex_idf"] = K_full.pop("complex")
            K_full_t["owl_cpx_br"] = K_full.pop("owl_go_cpx_bridged")

            if inner_tier is inner_standalone:
                tier_folds = []
                for k_i, (itr, iva) in enumerate(inner_tier):
                    ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
                    fk = {t: (K_full_t[t][np.ix_(itr, itr)], K_full_t[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
                    fk["complex_idf"] = fold_Ks[k_i]["complex"]
                    fk["owl_cpx_br"] = fold_Ks[k_i]["owl_go_cpx_bridged"]
                    tier_folds.append(fk)
            else:
                # Active screens use ibins_t for Tier-MKL to match run_presage_reweight_controls / run_idf_core_models
                K_cpx_ti, folds_cpx_ti = _build_idf_family(
                    all_g, n_tr, blks_g, ["complex", "owl_go_cpx_bridged"], inner_tier
                )
                tier_folds = []
                for k_i, (itr, iva) in enumerate(inner_tier):
                    ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
                    fk = {t: (K_full_t[t][np.ix_(itr, itr)], K_full_t[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
                    fk["complex_idf"] = folds_cpx_ti[k_i]["complex"]
                    fk["owl_cpx_br"] = folds_cpx_ti[k_i]["owl_go_cpx_bridged"]
                    tier_folds.append(fk)
                del K_cpx_ti, folds_cpx_ti

            # 7a. Tier-MKL + Complex Portal + OWL Complex/Bridges (MSE)
            w_tco, a_tco = optimize_mkl_mse(inner_tier, tier_folds, Y_tr_top, TIER_NAMES + ["complex_idf", "owl_cpx_br"])
            K_tco = combine_kernels(K_full_t, w_tco)
            p_tco = krr_fit_predict(K_tco[:n_tr, :n_tr], K_tco[n_tr:, :n_tr], Y_tr_top, a_tco)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", with_do(p_tco), {"fold": fi, "w": w_tco, "alpha": a_tco})
            del K_tco

            # 7b. Tier-MKL alone under DM-OrthMKL (parallel-locked to Tier-MKL MSE baseline)
            w_tm_b, a_tm_b = optimize_mkl_mse(inner_tier, tier_folds, Y_tr_top, list(TIER_NAMES))
            K_tm_b = combine_kernels(K_full_t, w_tm_b)
            p_tm_b = krr_fit_predict(K_tm_b[:n_tr, :n_tr], K_tm_b[n_tr:, :n_tr], Y_tr_top, a_tm_b)
            if use_pre2022:
                record("KRR_PRESAGE_F40_TierMKL_selfDO", with_do(p_tm_b), {"fold": fi, "w": w_tm_b, "alpha": a_tm_b})
            fit_tm = optimize_mkl_dm_orth(inner_tier, tier_folds, Y_tr_top, list(TIER_NAMES), init_block=TIER_NAMES[0], fit_mse_alpha=False)
            p_tm = predict_dm_orth(K_full_t, n_tr, Y_tr_top, fit_tm, pred_mse_base=p_tm_b)
            record("KRR_PRESAGE_F40_TierMKL_DMOrth_selfDO", with_do(p_tm), {"fold": fi, **fit_tm})
            del K_tm_b

            # 7c. Tier-MKL + IDF Complex Portal under DM-OrthMKL (parallel-locked to Tier-MKL+CpxIDF MSE)
            w_tmc_b, a_tmc_b = optimize_mkl_mse(inner_tier, tier_folds, Y_tr_top, list(TIER_NAMES) + ["complex_idf"])
            K_tmc_b = combine_kernels(K_full_t, w_tmc_b)
            p_tmc_b = krr_fit_predict(K_tmc_b[:n_tr, :n_tr], K_tmc_b[n_tr:, :n_tr], Y_tr_top, a_tmc_b)
            if use_pre2022:
                record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", with_do(p_tmc_b), {"fold": fi, "w": w_tmc_b, "alpha": a_tmc_b})
            fit_tmc = optimize_mkl_dm_orth(
                inner_tier, tier_folds, Y_tr_top, list(TIER_NAMES) + ["complex_idf"], init_block=TIER_NAMES[0], fit_mse_alpha=False
            )
            p_tmc = predict_dm_orth(K_full_t, n_tr, Y_tr_top, fit_tmc, pred_mse_base=p_tmc_b)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_DMOrth_selfDO", with_do(p_tmc), {"fold": fi, **fit_tmc})
            del K_tmc_b

            # 7c2. Tier-MKL + OWL-RO untempered (power=0) correlation-selected DM-OrthMKL control (parallel-locked to p_tco)
            fit_tmco_p0 = optimize_mkl_dm_orth(
                inner_tier,
                tier_folds,
                Y_tr_top,
                list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"],
                init_block=TIER_NAMES[0],
                powers=(0.0,),
                fit_mse_alpha=False,
            )
            p_tmco_p0 = predict_dm_orth(K_full_t, n_tr, Y_tr_top, fit_tmco_p0, pred_mse_base=p_tco)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_p0_selfDO", with_do(p_tmco_p0), {"fold": fi, **fit_tmco_p0})

            # 7d. Tier-MKL + OWL-Orth (Complex Portal + OWL Complex/Bridges + DM-OrthMKL, parallel-locked to p_tco)
            fit_tmco = optimize_mkl_dm_orth(
                inner_tier,
                tier_folds,
                Y_tr_top,
                list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"],
                init_block=TIER_NAMES[0],
                fit_mse_alpha=False,
            )
            p_tmco = predict_dm_orth(K_full_t, n_tr, Y_tr_top, fit_tmco, pred_mse_base=p_tco)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", with_do(p_tmco), {"fold": fi, **fit_tmco})

            del K_full_t, tier_folds

        del K_full, fold_Ks
        gc.collect()
        parts = [f"  [{dataset} f{fi} {stage}] done ({time.time()-t_f:.1f}s)"]
        if "owl_ro_5blk_dmorth_selfDO" in v_metrics:
            s_od = v_metrics["owl_ro_5blk_dmorth_selfDO"]
            parts.append(
                f"OWL5_MSE={v_metrics['owl_ro_5blk_mse_selfDO']['r_sys_orth'][-1].mean():.4f} | "
                f"OWL5_DMOrth orth={s_od['r_sys_orth'][-1].mean():.4f} sys={s_od['r_sys'][-1].mean():.4f} "
                f"mse={s_od['top20_mse'][-1].mean():.4f} retr={s_od['retrieval'][-1].mean():.4f}"
            )
        if "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO" in v_metrics:
            s_tm = v_metrics["KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"]
            parts.append(
                f"TierMKL+CpxOWL_DMOrth orth={s_tm['r_sys_orth'][-1].mean():.4f} "
                f"sys={s_tm['r_sys'][-1].mean():.4f} mse={s_tm['top20_mse'][-1].mean():.4f} "
                f"retr={s_tm['retrieval'][-1].mean():.4f}"
            )
        print(" | ".join(parts), flush=True)

    if only_fold is not None and not merge_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fold_payload: Dict[str, np.ndarray] = {
            "genes": np.array(eval_genes_all, dtype=object),
            "fold_ids": np.array(fold_ids_all, dtype=np.int32),
            "in_cp_mask": np.array(in_cp_all, dtype=bool),
            "in_owl_cpx_mask": np.array(in_owl_cpx_all, dtype=bool),
            "no_cpx_mask": np.array(no_cpx_all, dtype=bool),
            "untouched_mask": np.array(untouched_all, dtype=bool),
            "obs_delta": np.vstack(obs_all),
            "train_mean_delta": np.vstack(mu_all),
            "readout_genes": np.array(readout_genes_ref or [], dtype=object),
        }
        for v, md in v_metrics.items():
            for mk in METRIC_KEYS:
                fold_payload[f"{v}__{mk}"] = np.concatenate(md[mk])
            fold_payload[f"pred__{v}"] = np.vstack(v_preds[v])
        stem = f"fold_{only_fold}" if stage == "all" else f"fold_{only_fold}_{stage}"
        np.savez_compressed(cache_dir / f"{stem}.npz", **fold_payload)
        (cache_dir / f"{stem}_meta.json").write_text(json.dumps(v_meta, indent=2))
        print(f"Cached {stem} to {cache_dir} ({time.time()-t0:.1f}s)", flush=True)
        return {"dataset": dataset, "fold": only_fold, "stage": stage, "cached": True}

    in_cp_arr = np.array(in_cp_all, dtype=bool)
    in_owl_arr = np.array(in_owl_cpx_all, dtype=bool)
    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    has_cpx_arr = ~no_cpx_arr
    untouched_arr = np.array(untouched_all, dtype=bool)
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg.gene_complexes, ckg.complex_members)

    summary: Dict[str, Dict] = {}
    npz_metrics: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "in_cp_mask": in_cp_arr,
        "in_owl_cpx_mask": in_owl_arr,
        "no_cpx_mask": no_cpx_arr,
        "untouched_mask": untouched_arr,
        "comp_ids": np.array(comp_ids, dtype=object),
    }
    npz_preds: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "in_cp_mask": in_cp_arr,
        "in_owl_cpx_mask": in_owl_arr,
        "no_cpx_mask": no_cpx_arr,
        "untouched_mask": untouched_arr,
        "obs_delta": np.vstack(obs_all),
        "train_mean_delta": np.vstack(mu_all),
        "readout_genes": np.array(readout_genes_ref or [], dtype=object),
    }
    for v, md in v_metrics.items():
        cat = {mk: np.concatenate(md[mk]) for mk in METRIC_KEYS}
        for mk, arr in cat.items():
            npz_metrics[f"{v}__{mk}"] = arr
        npz_preds[f"pred__{v}"] = np.vstack(v_preds[v])
        out_cp_owl = (~in_cp_arr) & in_owl_arr
        summary[v] = {
            "all": summarize_metrics(cat),
            "untouched_all": summarize_metrics(cat, untouched_arr),
            "in_cp": summarize_metrics(cat, in_cp_arr) if in_cp_arr.any() else {},
            "out_cp": summarize_metrics(cat, ~in_cp_arr) if (~in_cp_arr).any() else {},
            "out_cp_owl": summarize_metrics(cat, out_cp_owl) if out_cp_owl.any() else {},
            "has_cpx": summarize_metrics(cat, has_cpx_arr) if has_cpx_arr.any() else {},
            "no_cpx": summarize_metrics(cat, no_cpx_arr) if no_cpx_arr.any() else {},
            "fold_meta": v_meta[v],
        }

    out_npz = OUT_DIR / f"ckg_owl_dmorth{tag_pre}_{dataset}_per_pert.npz"
    out_pred = OUT_DIR / f"ckg_owl_dmorth{tag_pre}_{dataset}_predictions.npz"
    out_json = OUT_DIR / f"ckg_owl_dmorth{tag_pre}_{dataset}.json"
    np.savez_compressed(out_npz, **npz_metrics)
    np.savez_compressed(out_pred, **npz_preds)
    rep = {
        "dataset": dataset,
        "pre2022": use_pre2022,
        "n_obs": len(eval_genes_all),
        "n_untouched": int(untouched_arr.sum()),
        "n_in_cp": int(in_cp_arr.sum()),
        "n_out_cp_owl": int(((~in_cp_arr) & in_owl_arr).sum()),
        "n_has_cpx": int(has_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
    }
    out_json.write_text(json.dumps(rep, indent=2))
    print(f"Saved {out_json}, {out_npz}, and {out_pred} ({time.time()-t0:.1f}s)", flush=True)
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
    ap.add_argument(
        "--orion-dir",
        type=Path,
        default=Path(os.environ.get("CKG_ORION_DIR", str(PATHS.data_root / "orion" / "preprocessed"))),
    )
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--stage", choices=("all", "standalone", "presage"), default="all")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--pre2022", action="store_true", help="Use pre-June-2022 GO-Plus (2022-05-16) and GAF (<=2022-05-31) on Replogle screens.")
    args = ap.parse_args()
    for ds in args.datasets:
        run_screen(
            ds,
            orion_dir=args.orion_dir if ds in ("orion_hek293t", "orion_hct116") else None,
            only_fold=args.fold,
            merge_only=args.merge,
            stage=args.stage,
            pre2022=args.pre2022,
        )


if __name__ == "__main__":
    main()
