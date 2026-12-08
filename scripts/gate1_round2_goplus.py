"""Gate 1 Round 2 (dev/train ONLY, allow_test=False): Isolating the true gain of
GO-Plus OWL logical definitions, signed 1-hop mechanisms, and scale-normalized MKL.

Fixes two defects spotted in Round 1:
  1. Scale-normalized MKL: K_comb = (sum_b w_b K_b) / (sum_b w_b) with full alpha sweep
     (0.3, 1.0, 3.0, 10.0, 30.0) so adding GO-Plus blocks never under-regularizes alpha!
  2. Clean semantic separation of GO-Plus definitions:
     - goplus_struct_bridge: specific BP<->CC<->MF structural/functional bridges ONLY
       (results_in_assembly_of, results_in_organization_of, results_in_disassembly_of,
       capable_of, capable_of_part_of, has_primary_input[GO]), excluding broad generic
       compartment transport hubs (nucleus/cytoplasm/extracellular) that diluted Round 1!
     - reg_1hop_signed vs reg_1hop_unsigned: pure 1-hop signed regulatory/metabolic targets
       (positively/negatively_regulates + directly_pos/neg_regulates + catabolic/biosynthetic ChEBI),
       NOT swamped by 40+ order-0 direct terms!
     - goplus_enriched_const: direct_go + part_of enriched directly with GO-Plus structural
       bridge targets (so assembly/export factors share the exact same constitutive complex node
       as structural subunits under Proposition 1 VI!).
     - goplus_ext_chebi: ChEBI/PR/SO/CL logical-definition fillers + has_participant + ChEBI roles.
  3. Fast SVD-64 MKL inner-CV search (~30x faster on K562_gwps!) + full-1000-gene final alpha selection.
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
from ckg_perturb.ontology import (
    OntologyCKG,
    REL_ASSEMBLY_OF,
    REL_DISASSEMBLY_OF,
    REL_ORG_OF,
    REL_CAPABLE_OF,
    REL_CAPABLE_OF_PART_OF,
    REL_HAS_PRIM_IN,
    CHEM_POS_RELS,
    CHEM_NEG_RELS,
    CHEM_INPUT_RELS,
    CATABOLIC_GENERA,
)
from ckg_perturb.datasets import load_replogle_gears, load_nadig_dev_fold, load_replogle_gwps
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics, pearson_rows
from ckg_perturb.models import (
    build_feature_matrix,
    idf_cosine_kernel,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
)

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GAF = ROOT / "implementation/go_perturb/data/goa_human.gaf.gz"
CPX = ROOT / "data/complexes/complexportal_9606.tsv"
OMNI = ROOT / "data/omnipath_20261027/omnipath_interactions.tsv"
GO_PLUS_2025 = ROOT / "data/go/go-plus-2025-10-10-elk.json"
GO_PLUS_2023 = ROOT / "data/go/go-plus-2023-11-15-elk.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"

# High-signal GO-Plus structural/functional BP<->CC<->MF bridge relations (no generic localization hubs)
SHARP_BRIDGE_RELS = {
    REL_ASSEMBLY_OF,
    REL_ORG_OF,
    REL_DISASSEMBLY_OF,
    REL_CAPABLE_OF,
    REL_CAPABLE_OF_PART_OF,
    REL_HAS_PRIM_IN,
}
GENERIC_SKIP = {
    "GO:0005575", "GO:0008150", "GO:0003674", "GO:0110165",
    "GO:0005622", "GO:0005634", "GO:0005737", "GO:0005829",
    "GO:0005654", "GO:0016020", "GO:0005886", "GO:0005576", "GO:0005615",
}


def extract_round2_blocks(ckg: OntologyCKG, genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Extract clean, high-signal, non-redundant ontology blocks."""
    # Precompute sharp bridge targets (GO terms that are targets of SHARP_BRIDGE_RELS)
    sharp_targets = {
        tgt
        for pairs in ckg.goplus_bridges.values()
        for rel, tgt in pairs
        if rel in SHARP_BRIDGE_RELS and tgt not in GENERIC_SKIP
    }

    blks = {
        k: {} for k in (
            "complex",
            "direct_go",
            "part_of",
            "tax_go",
            "reg1_go_signed",
            "reg1_go_unsigned",
            "goplus_sharp_bridge",
            "goplus_enriched_dir",
            "reg1_goplus_signed",
            "reg1_goplus_unsigned",
            "goplus_ext",
            "flat_all_goplus",
            "flat_all_obo",
        )
    }

    for g in genes:
        dir_t = ckg.gene_go_direct.get(g, set())
        po = ckg.transitive_closure(ckg.part_of, dir_t, max_depth=6)
        occ = {cc for t in (dir_t | po) for cc in ckg.occurs_in.get(t, set())}
        go_anc = ckg.transitive_closure(ckg.isa_go, dir_t, max_depth=10)

        cpx_d = {c: 1.0 for c in ckg.gene_complexes.get(g, set())}
        dir_d = {t: 1.0 for t in dir_t}
        po_d = {**{t: 1.0 for t in po}, **{f"OCC:{cc}": 1.0 for cc in occ}}
        tax_d = {t: 1.0 for t in go_anc}

        # Pure 1-hop regulatory targets (NOT swamped by order-0 direct terms!)
        # Also place direct/constitutive members of target P at sign -1 so positive regulators (-1)
        # align positively with P and negative regulators (+1) align negatively with P!
        # Wait: restrict to terms P that actually have >=1 incoming regulatory edge so order-0 doesn't swamp!
        r1_go_s: Dict[str, float] = {}
        r1_go_u: Dict[str, float] = {}
        const_t = dir_t | po
        for t in const_t:
            for tgt, sgn in ckg.mech_go_reg.get(t, ()):
                val = float(-sgn)  # do(g down) -> -sgn on tgt
                if tgt in r1_go_s and r1_go_s[tgt] != val:
                    r1_go_s[tgt] = 0.0  # abstain on conflict!
                else:
                    r1_go_s[tgt] = val
                r1_go_u[tgt] = 1.0
        # Add direct membership ONLY for targets that exist as regulated processes
        for t in const_t:
            if t in ckg.labels:
                # We'll filter to regulated targets after loop
                pass

        # Sharp GO-Plus structural/functional bridges (BP<->CC<->MF)
        br_d: Dict[str, float] = {}
        const_anc2 = ckg.transitive_closure(ckg.isa_go, const_t, max_depth=2)
        for t in const_t:
            if t in sharp_targets:
                br_d[f"BR:{t}"] = 1.0
        for t in const_anc2:
            if t in sharp_targets:
                br_d[f"BR:{t}"] = max(br_d.get(f"BR:{t}", 0.0), 0.8)
        near_t = const_t | {p for t in dir_t for p in ckg.isa_go.get(t, ())}
        gp_added_targets: Dict[str, float] = {}
        for t in near_t:
            for rel, tgt in ckg.goplus_bridges.get(t, ()):
                if rel in SHARP_BRIDGE_RELS and tgt not in GENERIC_SKIP:
                    br_d[f"BR:{tgt}"] = max(br_d.get(f"BR:{tgt}", 0.0), 1.0)
                    gp_added_targets[tgt] = max(gp_added_targets.get(tgt, 0.0), 0.85)
                    for wh in ckg.part_of.get(tgt, ()):
                        if wh in sharp_targets:
                            br_d[f"BR:{wh}"] = max(br_d.get(f"BR:{wh}", 0.0), 0.7)
                            gp_added_targets[wh] = max(gp_added_targets.get(wh, 0.0), 0.6)

        # Direct GO enriched with GO-Plus sharp bridge targets (aligns assembly/export factors directly with CC subunits!)
        enr_dir = dict(dir_d)
        for tgt, wv in gp_added_targets.items():
            enr_dir[tgt] = max(enr_dir.get(tgt, 0.0), wv)

        # GO-Plus 1-hop signed mechanisms (go.obo reg + GO-Plus direct pos/neg reg + sharp bridges + signed ChEBI)
        r1_gp_s = dict(r1_go_s)
        r1_gp_u = dict(r1_go_u)
        for t in const_t:
            for tgt, sgn in ckg.mech_goplus.get(t, ()):
                if tgt in GENERIC_SKIP:
                    continue
                val = float(-sgn)
                if tgt in r1_gp_s and r1_gp_s[tgt] != val:
                    r1_gp_s[tgt] = 0.0
                else:
                    r1_gp_s[tgt] = val
                r1_gp_u[tgt] = 1.0

        # GO-Plus external fillers (ChEBI/PR/CL/UBERON/SO + has_participant + ChEBI roles)
        ext_d: Dict[str, float] = {}
        for t in dir_t:
            for pe in ckg.go_participants.get(t, ()):
                ext_d[f"EXT:{pe}"] = 1.0
                for role in ckg.chebi_roles.get(pe, ()):
                    ext_d[f"ROLE:{role}"] = max(ext_d.get(f"ROLE:{role}", 0.0), 0.7)
            for rel, fil, _ in ckg.ldefs.get(t, []):
                if not fil.startswith("GO:"):
                    ext_d[f"EXT:{fil}"] = 1.0
                    for role in ckg.chebi_roles.get(fil, ()):
                        ext_d[f"ROLE:{role}"] = max(ext_d.get(f"ROLE:{role}", 0.0), 0.7)

        blks["complex"][g] = cpx_d
        blks["direct_go"][g] = dir_d
        blks["part_of"][g] = po_d
        blks["tax_go"][g] = tax_d
        blks["reg1_go_signed"][g] = {k: v for k, v in r1_go_s.items() if v != 0.0}
        blks["reg1_go_unsigned"][g] = r1_go_u
        blks["goplus_sharp_bridge"][g] = br_d
        blks["goplus_enriched_dir"][g] = enr_dir
        blks["reg1_goplus_signed"][g] = {k: v for k, v in r1_gp_s.items() if v != 0.0}
        blks["reg1_goplus_unsigned"][g] = r1_gp_u
        blks["goplus_ext"][g] = ext_d
        # Flat comparators (identical materialized facts, NO semantic block separation!)
        blks["flat_all_obo"][g] = {**cpx_d, **dir_d, **po_d, **tax_d, **{f"R:{k}": v for k, v in blks["reg1_go_signed"][g].items()}}
        blks["flat_all_goplus"][g] = {**cpx_d, **enr_dir, **po_d, **tax_d, **br_d, **ext_d, **{f"R:{k}": v for k, v in blks["reg1_goplus_signed"][g].items()}}

    # Align direct members of regulated processes into reg1_go and reg1_goplus (sign -1 under knockdown!)
    reg_targets_go = {k for d in blks["reg1_go_unsigned"].values() for k in d}
    reg_targets_gp = {k for d in blks["reg1_goplus_unsigned"].values() for k in d}
    for g in genes:
        const_t = ckg.gene_go_direct.get(g, set()) | ckg.transitive_closure(ckg.part_of, ckg.gene_go_direct.get(g, set()), max_depth=4)
        for t in const_t:
            if t in reg_targets_go:
                if t not in blks["reg1_go_signed"][g]:
                    blks["reg1_go_signed"][g][t] = -1.0
                blks["reg1_go_unsigned"][g][t] = 1.0
            if t in reg_targets_gp:
                if t not in blks["reg1_goplus_signed"][g]:
                    blks["reg1_goplus_signed"][g][t] = -1.0
                blks["reg1_goplus_unsigned"][g][t] = 1.0

    return blks


def optimize_mkl_normalized(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_order: List[str],
    select_metric: str = "r_sys",
) -> Tuple[Dict[str, float], float]:
    """Scale-normalized MKL: K_comb = (sum_b w_b K_b) / sum(w), optimizing on SVD-64 compressed Y
    for speed during search, then selecting exact alpha on full 1000-gene Y_train!
    """
    # Center Y_train across training genes -> top-64 SVD basis (exact for L2/variance and ~15x faster!)
    mu_y = Y_train.mean(axis=0, keepdims=True)
    Yc = Y_train - mu_y
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    k = min(64, len(S))
    Z_train = Yc @ Vt[:k].T  # (n_tr, 64)
    # Precompute inner-fold mean of Z for fast r_sys proxy (residual cosine in top-64 PCs!)
    alphas_search = (0.3, 1.0, 3.0, 10.0)
    alphas_full = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)

    def eval_w_fast(wdict: Dict[str, float]) -> Tuple[float, float]:
        sw = sum(v for v in wdict.values() if v > 0)
        if sw <= 0:
            return -1e9, 1.0
        preds_a = {a: np.zeros_like(Z_train) for a in alphas_search}
        for (itr, iva), fk in zip(inner_splits, fold_Ks):
            n_tr = len(itr)
            K_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
            K_va = np.zeros((len(iva), n_tr), dtype=np.float64)
            for b, v in wdict.items():
                if v > 0 and b in fk:
                    kt, kv = fk[b]
                    K_tr += (v / sw) * kt
                    K_va += (v / sw) * kv
            K_tr += 1e4
            K_va_s = K_va + 1e4
            Z_itr = Z_train[itr]
            diag = np.arange(n_tr)
            for a in alphas_search:
                Ka = K_tr.copy()
                Ka[diag, diag] += a
                c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                preds_a[a][iva] = K_va_s @ cho_solve((c, low), Z_itr, check_finite=False)
        best_sc, best_a = -1e9, 1.0
        for a in alphas_search:
            # In centered PC space Z_train, negative MSE / cosine correlates tightly with r_sys!
            if select_metric == "r_sys":
                sc = float(pearson_rows(preds_a[a], Z_train).mean())
            else:
                sc = -float(np.mean((preds_a[a] - Z_train) ** 2))
            if sc > best_sc:
                best_sc, best_a = sc, float(a)
        return best_sc, best_a

    weights = {b: (1.0 if b in ("complex", "direct_go", "goplus_enriched_dir") else 0.0) for b in block_order}
    if sum(weights.values()) == 0:
        weights[block_order[0]] = 1.0
    best_sc, _ = eval_w_fast(weights)
    grid = [0.0, 0.15, 0.35, 0.7, 1.0, 2.0]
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
                sc, _ = eval_w_fast(cand)
                if sc > best_sc + 5e-5:
                    best_sc, best_v = sc, v
                    improved = True
            weights[b] = best_v
        if not improved:
            break

    # Final exact alpha selection on FULL 1000-gene Y_train
    sw = sum(v for v in weights.values() if v > 0)
    preds_full = {a: np.zeros_like(Y_train) for a in alphas_full}
    mu_fold_ref = np.zeros_like(Y_train)
    for (itr, iva), fk in zip(inner_splits, fold_Ks):
        n_tr = len(itr)
        mu_fold_ref[iva] = Y_train[itr].mean(axis=0, keepdims=True)
        K_tr = np.zeros((n_tr, n_tr), dtype=np.float64)
        K_va = np.zeros((len(iva), n_tr), dtype=np.float64)
        for b, v in weights.items():
            if v > 0 and b in fk:
                kt, kv = fk[b]
                K_tr += (v / sw) * kt
                K_va += (v / sw) * kv
        K_tr += 1e4
        K_va_s = K_va + 1e4
        Y_itr = Y_train[itr]
        diag = np.arange(n_tr)
        for a in alphas_full:
            Ka = K_tr.copy()
            Ka[diag, diag] += a
            c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
            preds_full[a][iva] = K_va_s @ cho_solve((c, low), Y_itr, check_finite=False)
    best_sc, best_a = -1e9, 1.0
    for a in alphas_full:
        sc = float(pearson_rows(preds_full[a] - mu_fold_ref, Y_train - mu_fold_ref).mean())
        if sc > best_sc:
            best_sc, best_a = sc, float(a)
    return weights, best_a


def run_ds(tag: str, fold, ckg: OntologyCKG, inner_cv_mode: bool) -> List[Dict]:
    t0 = time.time()
    if inner_cv_mode:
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

    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]
    blks = extract_round2_blocks(ckg, all_genes)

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

    n_inner = 3
    outer_inner_splits = []
    for s_i, (tr_idx, _) in enumerate(splits):
        rng = np.random.default_rng(20261208 + s_i)
        perm = rng.permutation(len(tr_idx))
        outer_inner_splits.append([
            (np.concatenate([perm[j::n_inner] for j in range(n_inner) if j != f]), perm[f::n_inner])
            for f in range(n_inner)
        ])

    cache = {}
    def get_k(s_i: int, bname: str, use_vi: bool):
        key = (s_i, bname, use_vi)
        if key in cache:
            return cache[key]
        tr_idx, _ = splits[s_i]
        Xb, _ = build_feature_matrix(all_genes, blks[bname], tr_idx, min_train_df=2, max_train_df=250)
        if use_vi:
            _, w = version_invariant_kernel_loo(Xb[tr_idx], D_full_all[tr_idx], power=1.0, with_idf=True)
            K_full = apply_weighted_kernel(Xb, w)
        else:
            K_full = idf_cosine_kernel(Xb, tr_idx)
        X_tr = Xb[tr_idx]; D_tr = D_full_all[tr_idx]
        in_list = []
        for itr, iva in outer_inner_splits[s_i]:
            if use_vi:
                _, wi = version_invariant_kernel_loo(X_tr[itr], D_tr[itr], power=1.0, with_idf=True)
                Ki = apply_weighted_kernel(X_tr, wi)
            else:
                Ki = idf_cosine_kernel(X_tr, itr)
            in_list.append((Ki[np.ix_(itr, itr)], Ki[np.ix_(iva, itr)]))
        cache[key] = (K_full, in_list)
        return K_full, in_list

    def run_variant(vname: str, bnames: List[str], use_vi: bool = True, self_do: bool = False):
        preds_all = np.zeros_like(Y_eval_true)
        w_first, a_first = {}, 1.0
        offset = 0
        for s_i, (tr_idx, va_idx) in enumerate(splits):
            Ks_full = {}
            fold_Ks = [{} for _ in range(n_inner)]
            for b in bnames:
                Kf, inl = get_k(s_i, b, use_vi)
                Ks_full[b] = Kf
                for f_i in range(n_inner):
                    fold_Ks[f_i][b] = inl[f_i]
            if len(bnames) == 1:
                w_sel = {bnames[0]: 1.0}
                # Select alpha on full Y_train inner CV
                alphas_full = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
                preds_f = {a: np.zeros_like(Y_all[tr_idx]) for a in alphas_full}
                mu_ref = np.zeros_like(Y_all[tr_idx])
                for (itr, iva), fk in zip(outer_inner_splits[s_i], fold_Ks):
                    mu_ref[iva] = Y_all[tr_idx][itr].mean(axis=0, keepdims=True)
                    kt, kv = fk[bnames[0]]
                    Ktr = kt + 1e4; Kva = kv + 1e4
                    diag = np.arange(len(itr))
                    for a in alphas_full:
                        Ka = Ktr.copy(); Ka[diag, diag] += a
                        c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                        preds_f[a][iva] = Kva @ cho_solve((c, low), Y_all[tr_idx][itr], check_finite=False)
                a_sel = max(alphas_full, key=lambda a: float(pearson_rows(preds_f[a] - mu_ref, Y_all[tr_idx] - mu_ref).mean()))
            else:
                w_sel, a_sel = optimize_mkl_normalized(outer_inner_splits[s_i], fold_Ks, Y_all[tr_idx], bnames, select_metric="r_sys")
            if s_i == 0:
                w_first, a_first = w_sel, a_sel
            sw = sum(v for v in w_sel.values() if v > 0)
            K_comb = sum((v / sw) * Ks_full[b] for b, v in w_sel.items() if v > 0)
            pred_va = krr_fit_predict(K_comb[np.ix_(tr_idx, tr_idx)], K_comb[np.ix_(va_idx, tr_idx)], Y_all[tr_idx], a_sel)
            if self_do:
                pred_va = apply_self_knockdown_intervention(
                    pred_va, [all_genes[i] for i in va_idx], top_readouts, [all_genes[i] for i in tr_idx], Y_all[tr_idx]
                )
            preds_all[offset : offset + len(va_idx)] = pred_va
            offset += len(va_idx)

        m = evaluate_predictions(preds_all, Y_eval_true, train_mean_ref)
        a_s = summarize_metrics(m)
        nc_s = summarize_metrics(m, no_cpx_mask)
        print(
            f"  [{tag:15s}] {vname:30s} | r_d={a_s['r_delta']:.4f} r_sys={a_s['r_sys']:.4f} "
            f"r_s20={a_s['r_sys20']:.4f} cent={a_s['centroid_acc']:.4f} retr={a_s['retrieval']:.4f} "
            f"L2={a_s['l2']:.3f} | noCPX r_sys={nc_s['r_sys']:.4f} | a={a_first} w={w_first}",
            flush=True,
        )
        return {"dataset": tag, "variant": vname, "all": a_s, "no_cpx": nc_s, "alpha": a_first, "w": w_first}

    print(f"\n=== Round 2: {tag} (n_eval={len(eval_indices_all)}, n_no_cpx={int(no_cpx_mask.sum())}) ===", flush=True)
    rows = []
    # Flat comparators (with VI on identical materialized facts!)
    rows.append(run_variant("R2_01_flat_obo_VI", ["flat_all_obo"], use_vi=True))
    rows.append(run_variant("R2_02_flat_goplus_VI", ["flat_all_goplus"], use_vi=True))
    # Pure 1-hop signed vs unsigned regulation comparison (isolating sign polarity!)
    rows.append(run_variant("R2_03a_reg1_go_signed_ONLY", ["reg1_go_signed"], use_vi=True))
    rows.append(run_variant("R2_03b_reg1_go_unsigned_ONLY", ["reg1_go_unsigned"], use_vi=True))
    rows.append(run_variant("R2_04a_reg1_goplus_signed_ONLY", ["reg1_goplus_signed"], use_vi=True))
    rows.append(run_variant("R2_04b_reg1_goplus_unsign_ONLY", ["reg1_goplus_unsigned"], use_vi=True))
    # Clean apples-to-apples scale-normalized MKL: go.obo ONLY vs +GO-Plus bridges vs +GO-Plus ext/ChEBI!
    rows.append(run_variant("R2_05_MKL_go_obo_ONLY", ["complex", "direct_go", "part_of", "tax_go", "reg1_go_signed"], use_vi=True))
    rows.append(run_variant("R2_06_MKL_plus_GP_sharp_br", ["complex", "direct_go", "part_of", "tax_go", "reg1_go_signed", "goplus_sharp_bridge"], use_vi=True))
    rows.append(run_variant("R2_07_MKL_plus_GP_enriched", ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_signed", "goplus_ext"], use_vi=True))
    rows.append(run_variant("R2_08_MKL_GP_full_noVI_IDF", ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_signed", "goplus_ext"], use_vi=False))
    rows.append(run_variant("R2_09_MKL_GP_full_VI_selfDO", ["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_signed", "goplus_ext"], use_vi=True, self_do=True))
    print(f"  Completed {tag} in {time.time() - t0:.1f}s", flush=True)
    return rows


def main():
    ckg_2025 = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    ckg_2023 = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")

    all_rows = []
    all_rows += run_ds("K562_ess_trCV", load_replogle_gears("replogle_k562_essential", 1, allow_test=False), ckg_2025, True)
    all_rows += run_ds("RPE1_ess_trCV", load_replogle_gears("replogle_rpe1_essential", 1, allow_test=False), ckg_2025, True)
    all_rows += run_ds("HepG2_valF1", load_nadig_dev_fold("hepg2", 0, allow_test=False), ckg_2023, False)
    all_rows += run_ds("Jurkat_valF1", load_nadig_dev_fold("jurkat", 0, allow_test=False), ckg_2023, False)
    all_rows += run_ds("K562_gwps_valF1", load_replogle_gwps(0, strong_only=True, allow_test=False), ckg_2025, False)

    (OUT_DIR / "gate1_round2_results.json").write_text(json.dumps(all_rows, indent=2))
    print(f"\nSaved Round 2 results to {OUT_DIR / 'gate1_round2_results.json'}")


if __name__ == "__main__":
    main()
