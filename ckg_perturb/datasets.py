"""Perturb-seq dataset loaders with strict train/dev/test split isolation.

Supports:
  - replogle_k562_essential (Ahlmann-Eltze / GEARS splits seeds 1 & 2)
  - replogle_rpe1_essential (Ahlmann-Eltze / GEARS splits seeds 1 & 2)
  - nadig_hepg2 & nadig_jurkat (frozen 5-fold splits from GSE264667)
  - replogle_k562_gwps (genome-wide K562 screen: 5-fold random gene split +
    complex-held-out OOD split; never touched before!)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GEARS_DIR = ROOT / "data/gears_pert_data"
PERT_DIR = ROOT / "data/perturbseq"
NADIG_DIR = ROOT / "src/nmi_applications/goal_20261027/perturbseq/part2_external/inputs/external_profiles"


@dataclass
class PerturbFold:
    name: str
    train_genes: List[str]
    eval_genes: List[str]
    readout_genes: List[str]
    top_idx: np.ndarray  # indices of top-1000 high-expression control readouts
    D_train_full: np.ndarray  # (n_train, n_readouts) delta to control
    D_train_top: np.ndarray  # (n_train, len(top_idx)) delta to control
    D_eval_top: Optional[np.ndarray]  # None unless allow_test=True
    ctrl_full: np.ndarray


def _clean(c: str) -> str:
    return c.replace("+ctrl", "")


def load_replogle_gears(
    ds: str,
    seed: int = 1,
    top_k: int = 1000,
    allow_test: bool = False,
) -> PerturbFold:
    """Load GEARS-processed Replogle K562 or RPE1 essential screen."""
    z = np.load(GEARS_DIR / ds / "pseudobulk.npz", allow_pickle=True)
    conds = [str(c) for c in z["conditions"]]
    readouts = [str(g) for g in z["genes"]]
    raw = z["P"].astype(np.float64)
    cpos = {c: i for i, c in enumerate(conds)}
    ctrl = raw[cpos["ctrl"]]
    top_idx = np.argsort(-ctrl)[:top_k]

    split = json.loads((GEARS_DIR / "splits" / f"{ds}_seed{seed}.json").read_text())
    train_conds = [c for c in split["train"] if c in cpos and c != "ctrl"]
    test_conds = [c for c in split["test"] if c in cpos and c != "ctrl"]
    train_genes = [_clean(c) for c in train_conds]
    eval_genes = [_clean(c) for c in test_conds]
    assert not (set(train_genes) & set(eval_genes)), "train/test overlap!"

    D_tr = np.stack([raw[cpos[c]] - ctrl for c in train_conds])
    D_ev = np.stack([raw[cpos[c]] - ctrl for c in test_conds])[:, top_idx] if allow_test else None
    return PerturbFold(
        name=f"{ds}_seed{seed}",
        train_genes=train_genes,
        eval_genes=eval_genes,
        readout_genes=readouts,
        top_idx=top_idx,
        D_train_full=D_tr,
        D_train_top=D_tr[:, top_idx],
        D_eval_top=D_ev,
        ctrl_full=ctrl,
    )


def load_nadig_dev_fold(
    cell_line: str,
    fold: int = 0,
    top_k: int = 1000,
    allow_test: bool = False,
) -> PerturbFold:
    """Load Nadig et al. (2025) HepG2 or Jurkat 5-fold split (identical to frozen contract).

    For fold k: test = fold k, val = fold (k+1)%5, train = remaining 3 folds.
    With allow_test=False, returns ONLY train (3 folds) and val (fold (k+1)%5) for development;
    test fold k is never read!
    """
    pdir = NADIG_DIR / cell_line
    contract = json.loads((pdir / "contract.json").read_text())
    z = np.load(pdir / "pseudobulk.npz", allow_pickle=True)
    # Inspect keys robustly
    keys = set(z.files)
    if "targets" in keys:
        targets = [str(x) for x in z["targets"]]
    elif "conditions" in keys:
        targets = [str(x) for x in z["conditions"]]
    else:
        raise KeyError(f"Unexpected npz keys in {pdir}: {z.files}")
    readouts = [str(x) for x in (z["gene_names"] if "gene_names" in keys else z["genes"])]
    P = z["P"].astype(np.float64) if "P" in keys else z["means"].astype(np.float64)
    ctrl_name = "non-targeting" if "non-targeting" in targets else "ctrl"
    ctrl = z["ctrl"].astype(np.float64) if "ctrl" in keys else P[targets.index(ctrl_name)]
    top_idx = np.argsort(-ctrl)[:top_k]

    # Exact 5-fold assignment from frozen contract.json (target_folds: symbol -> fold_id)
    tpos = {t: i for i, t in enumerate(targets)}
    if "target_folds" in contract:
        tf = contract["target_folds"]
        folds = [[g for g, fi in tf.items() if int(fi) == f] for f in range(5)]
    elif "folds" in contract:
        folds = contract["folds"]
    else:
        elig = sorted(t for t in targets if t not in ("ctrl", "non-targeting"))
        rng = np.random.default_rng(20261024)
        perm = rng.permutation(elig).tolist()
        folds = [perm[i::5] for i in range(5)]

    test_f = set(folds[fold])
    val_f = set(folds[(fold + 1) % 5])
    train_genes = sorted(g for i in range(5) if i not in (fold, (fold + 1) % 5) for g in folds[i] if g in tpos)
    eval_genes = sorted(g for g in (test_f if allow_test else val_f) if g in tpos)
    assert not (set(train_genes) & set(eval_genes)), "train/eval overlap!"
    assert not (set(train_genes) & test_f), "train/test leak!"

    D_tr = np.stack([P[tpos[g]] - ctrl for g in train_genes])
    # Always allow reading val fold in dev mode; only read test fold if allow_test=True
    D_ev = np.stack([P[tpos[g]] - ctrl for g in eval_genes])[:, top_idx]
    return PerturbFold(
        name=f"nadig_{cell_line}_fold{fold}_{'test' if allow_test else 'val'}",
        train_genes=train_genes,
        eval_genes=eval_genes,
        readout_genes=readouts,
        top_idx=top_idx,
        D_train_full=D_tr,
        D_train_top=D_tr[:, top_idx],
        D_eval_top=D_ev,
        ctrl_full=ctrl,
    )


def load_replogle_gwps(
    fold: int = 0,
    min_cells: int = 50,
    top_k: int = 1000,
    strong_only: bool = False,
    allow_test: bool = False,
    seed: int = 20261208,
) -> PerturbFold:
    """Load Replogle K562 genome-wide Perturb-seq (K562_gwps_raw_bulk_01.h5ad).

    Computes log1p(1e4 * raw / sum) pseudobulk to match Ahlmann-Eltze/Nadig scale,
    uses non-targeting controls as ctrl, and assigns unique gene symbols to 5 folds.
    With allow_test=False, returns train (3 folds) and val (fold (k+1)%5); test fold k is untouched.
    """
    import anndata as ad

    a = ad.read_h5ad(PERT_DIR / "K562_gwps_raw_bulk_01.h5ad")
    X = np.asarray(a.X, dtype=np.float64)
    # Library-size normalize to 1e4 + log1p (matching Nadig / Scanpy standard)
    totals = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(1e4 * X / totals)
    obs_names = list(a.obs.index)
    is_nt = np.array(["non-targeting" in s for s in obs_names])
    ctrl = X_log[is_nt].mean(axis=0)
    top_idx = np.argsort(-ctrl)[:top_k]
    readouts = [str(g) for g in a.var["gene_name"].values]

    keep = (~is_nt) & (a.obs["num_cells_filtered"].values >= min_cells)
    if strong_only:
        keep &= (a.obs["energy_test_p_value"].values < 0.01)

    # Aggregate multiple guide sets targeting the same gene symbol
    gene_rows: Dict[str, List[int]] = {}
    for idx in np.where(keep)[0]:
        parts = obs_names[idx].split("_")
        sym = parts[1] if len(parts) >= 2 else obs_names[idx]
        gene_rows.setdefault(sym, []).append(int(idx))

    genes_all = sorted(gene_rows)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(genes_all).tolist()
    folds = [perm[i::5] for i in range(5)]

    test_f = set(folds[fold])
    val_f = set(folds[(fold + 1) % 5])
    train_genes = sorted(g for i in range(5) if i not in (fold, (fold + 1) % 5) for g in folds[i])
    eval_genes = sorted(test_f if allow_test else val_f)
    assert not (set(train_genes) & set(eval_genes))

    def prof(g: str) -> np.ndarray:
        return X_log[gene_rows[g]].mean(axis=0) - ctrl

    D_tr = np.stack([prof(g) for g in train_genes])
    D_ev = np.stack([prof(g) for g in eval_genes])[:, top_idx]
    return PerturbFold(
        name=f"replogle_k562_gwps{'_strong' if strong_only else ''}_fold{fold}_{'test' if allow_test else 'val'}",
        train_genes=train_genes,
        eval_genes=eval_genes,
        readout_genes=readouts,
        top_idx=top_idx,
        D_train_full=D_tr,
        D_train_top=D_tr[:, top_idx],
        D_eval_top=D_ev,
        ctrl_full=ctrl,
    )


def load_nadig_outer_folds(
    cell_line: str,
    top_k: int = 1000,
    allow_test: bool = False,
) -> List[PerturbFold]:
    """Confirmatory 5-fold outer test loader for Nadig HepG2 / Jurkat (GSE264667).

    Requires allow_test=True. For each fold f in 0..4:
      test = frozen contract fold f, train = remaining 4 folds.
    Every perturbation gene appears in exactly one test fold.
    """
    if not allow_test:
        raise ValueError("Confirmatory outer-fold test loader requires explicit allow_test=True!")
    pdir = NADIG_DIR / cell_line
    contract = json.loads((pdir / "contract.json").read_text())
    z = np.load(pdir / "pseudobulk.npz", allow_pickle=True)
    keys = set(z.files)
    if "targets" in keys:
        targets = [str(x) for x in z["targets"]]
    elif "conditions" in keys:
        targets = [str(x) for x in z["conditions"]]
    else:
        raise KeyError(f"Unexpected npz keys in {pdir}: {z.files}")
    readouts = [str(x) for x in (z["gene_names"] if "gene_names" in keys else z["genes"])]
    P = z["P"].astype(np.float64) if "P" in keys else z["means"].astype(np.float64)
    ctrl_name = "non-targeting" if "non-targeting" in targets else "ctrl"
    ctrl = z["ctrl"].astype(np.float64) if "ctrl" in keys else P[targets.index(ctrl_name)]
    top_idx = np.argsort(-ctrl)[:top_k]

    tpos = {t: i for i, t in enumerate(targets)}
    if "target_folds" in contract:
        tf = contract["target_folds"]
        folds = [[g for g, fi in tf.items() if int(fi) == f and g in tpos] for f in range(5)]
    elif "folds" in contract:
        folds = [[g for g in fl if g in tpos] for fl in contract["folds"]]
    else:
        raise KeyError(f"Frozen contract missing target_folds/folds in {pdir}")

    out: List[PerturbFold] = []
    seen_test: set[str] = set()
    for f in range(5):
        eval_genes = sorted(folds[f])
        train_genes = sorted(g for i in range(5) if i != f for g in folds[i])
        assert not (set(train_genes) & set(eval_genes)), f"Nadig {cell_line} fold {f} overlap!"
        assert not (seen_test & set(eval_genes)), f"Nadig {cell_line} duplicate test gene!"
        seen_test |= set(eval_genes)
        D_tr = np.stack([P[tpos[g]] - ctrl for g in train_genes])
        D_ev = np.stack([P[tpos[g]] - ctrl for g in eval_genes])[:, top_idx]
        out.append(
            PerturbFold(
                name=f"nadig_{cell_line}_outer_fold{f}_test",
                train_genes=train_genes,
                eval_genes=eval_genes,
                readout_genes=readouts,
                top_idx=top_idx,
                D_train_full=D_tr,
                D_train_top=D_tr[:, top_idx],
                D_eval_top=D_ev,
                ctrl_full=ctrl,
            )
        )
    return out


def _load_gwps_table(min_cells: int = 50, top_k: int = 1000, strong_only: bool = True):
    import anndata as ad

    a = ad.read_h5ad(PERT_DIR / "K562_gwps_raw_bulk_01.h5ad")
    X = np.asarray(a.X, dtype=np.float64)
    totals = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(1e4 * X / totals)
    obs_names = list(a.obs.index)
    is_nt = np.array(["non-targeting" in s for s in obs_names])
    ctrl = X_log[is_nt].mean(axis=0)
    top_idx = np.argsort(-ctrl)[:top_k]
    readouts = [str(g) for g in a.var["gene_name"].values]

    keep = (~is_nt) & (a.obs["num_cells_filtered"].values >= min_cells)
    if strong_only:
        keep &= (a.obs["energy_test_p_value"].values < 0.01)

    gene_rows: Dict[str, List[int]] = {}
    for idx in np.where(keep)[0]:
        parts = obs_names[idx].split("_")
        sym = parts[1] if len(parts) >= 2 else obs_names[idx]
        gene_rows.setdefault(sym, []).append(int(idx))

    genes_all = sorted(gene_rows)
    D_all = np.stack([X_log[gene_rows[g]].mean(axis=0) - ctrl for g in genes_all])
    return genes_all, D_all, readouts, top_idx, ctrl


def load_replogle_gwps_outer_folds(
    min_cells: int = 50,
    top_k: int = 1000,
    strong_only: bool = True,
    allow_test: bool = False,
    seed: int = 20261208,
) -> List[PerturbFold]:
    """Confirmatory 5-fold outer test loader for Replogle K562 GWPS (strong perturbations)."""
    if not allow_test:
        raise ValueError("Confirmatory outer-fold test loader requires explicit allow_test=True!")
    genes_all, D_all, readouts, top_idx, ctrl = _load_gwps_table(min_cells, top_k, strong_only)
    g2i = {g: i for i, g in enumerate(genes_all)}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(genes_all).tolist()
    folds = [perm[i::5] for i in range(5)]

    out: List[PerturbFold] = []
    for f in range(5):
        eval_genes = sorted(folds[f])
        train_genes = sorted(g for i in range(5) if i != f for g in folds[i])
        assert not (set(train_genes) & set(eval_genes))
        tr_i = [g2i[g] for g in train_genes]
        ev_i = [g2i[g] for g in eval_genes]
        D_tr = D_all[tr_i]
        D_ev = D_all[ev_i][:, top_idx]
        out.append(
            PerturbFold(
                name=f"replogle_k562_gwps{'_strong' if strong_only else ''}_outer_fold{f}_test",
                train_genes=train_genes,
                eval_genes=eval_genes,
                readout_genes=readouts,
                top_idx=top_idx,
                D_train_full=D_tr,
                D_train_top=D_tr[:, top_idx],
                D_eval_top=D_ev,
                ctrl_full=ctrl,
            )
        )
    return out


def load_replogle_gwps_cpx_ood_folds(
    ckg,
    min_cells: int = 50,
    top_k: int = 1000,
    strong_only: bool = True,
    allow_test: bool = False,
    seed: int = 20261208,
) -> List[PerturbFold]:
    """Confirmatory 5-fold Complex-Portal connected-component OOD loader for K562 GWPS.

    Partitions Complex Portal connected components atomically across 5 folds (balanced by
    size) and asserts leaked_mates == 0 on EVERY outer fold!
    """
    if not allow_test:
        raise ValueError("Confirmatory OOD outer-fold loader requires explicit allow_test=True!")
    genes_all, D_all, readouts, top_idx, ctrl = _load_gwps_table(min_cells, top_k, strong_only)
    g2i = {g: i for i, g in enumerate(genes_all)}
    gset = set(genes_all)

    parent = {g: g for g in genes_all}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for _cid, syms in ckg.complex_members.items():
        present = sorted(g for g in syms if g in gset)
        for x in present[1:]:
            union(present[0], x)

    comps: Dict[str, List[str]] = {}
    for g in genes_all:
        comps.setdefault(find(g), []).append(g)

    # Sort components largest-first with deterministic tie-breaking, then greedy balanced bin-packing
    rng = np.random.default_rng(seed)
    comp_list = list(comps.values())
    tie_order = rng.permutation(len(comp_list))
    comp_list = [comp_list[i] for i in sorted(range(len(comp_list)), key=lambda idx: (-len(comp_list[idx]), int(tie_order[idx])))]
    folds: List[List[str]] = [[] for _ in range(5)]
    for comp in comp_list:
        smallest = min(range(5), key=lambda f: len(folds[f]))
        folds[smallest].extend(comp)

    out: List[PerturbFold] = []
    for f in range(5):
        eval_genes = sorted(folds[f])
        train_genes = sorted(g for i in range(5) if i != f for g in folds[i])
        tr_set = set(train_genes)
        ev_set = set(eval_genes)
        assert not (tr_set & ev_set)
        leaked = sum(
            1 for g in ev_set
            if any(ckg.complex_members[c] & tr_set for c in ckg.gene_complexes.get(g, ()))
        )
        assert leaked == 0, f"Complex-held-out OOD fold {f} leaked {leaked} complex mates!"
        tr_i = [g2i[g] for g in train_genes]
        ev_i = [g2i[g] for g in eval_genes]
        D_tr = D_all[tr_i]
        D_ev = D_all[ev_i][:, top_idx]
        out.append(
            PerturbFold(
                name=f"replogle_k562_gwps_cpx_ood_outer_fold{f}_test",
                train_genes=train_genes,
                eval_genes=eval_genes,
                readout_genes=readouts,
                top_idx=top_idx,
                D_train_full=D_tr,
                D_train_top=D_tr[:, top_idx],
                D_eval_top=D_ev,
                ctrl_full=ctrl,
            )
        )
    return out
