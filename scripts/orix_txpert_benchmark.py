"""Orix GPU Benchmark: Exact unmodified TxPert (Exphormer / Exphormer-MG) reproduction
AND plug-in Ontology-Typed GO-Plus CKG upgrade on identical dev/training splits.

STRICT ANTI-LEAKAGE GUARANTEE (allow_test=False):
  - Replogle K562 & RPE1 essential (seed 1): 5-fold CV strictly inside split['train'].
  - Nadig HepG2 & Jurkat (fold 0): trained on folds {2,3,4}, evaluated on val fold 1 ONLY,
    using pre-May-2024 GO-Plus (2023-11-15) and GAF cutoff <= 20231231.
  - Replogle K562 GWPS strong (fold 0): trained on folds {2,3,4}, evaluated on val fold 1 ONLY.
  - Early stopping uses an inner 15% split of tr_idx ONLY (never peeking at va_idx!).
  - CKG Proposition 1 VI weights are fit strictly on tr_idx (never reading va_idx labels!).

Usage:
  python orix_txpert_benchmark.py --dataset K562_ess_trCV --seeds 0 1 2 --out results/txpert_K562.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Allow running both locally and on Orix (/mnt/data/u/hohndor/ckg_perturb)
SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

ORIX_BASE = Path("/mnt/data/u/hohndor/ckg_perturb")
LOCAL_BASE = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
ON_ORIX = ORIX_BASE.exists() and not (LOCAL_BASE / "data/go/go-plus-2025-10-10-elk.json").exists()

if ON_ORIX:
    TXPERT_REPO = ORIX_BASE / "repos/TxPert"
    DATA_ROOT = ORIX_BASE / "data"
    GO_PLUS_2025 = DATA_ROOT / "go/go-plus-2025-10-10-elk.json"
    GO_PLUS_2023 = DATA_ROOT / "go/go-plus-2023-11-15-elk.json"
    GAF = DATA_ROOT / "complexes/goa_human.gaf.gz"
    CPX = DATA_ROOT / "complexes/complexportal_9606.tsv"
    OMNI = DATA_ROOT / "omnipath/omnipath_interactions.tsv"
else:
    TXPERT_REPO = LOCAL_BASE / "literature/ismb_2027_perturb/repos/TxPert"
    DATA_ROOT = LOCAL_BASE / "data"
    GO_PLUS_2025 = DATA_ROOT / "go/go-plus-2025-10-10-elk.json"
    GO_PLUS_2023 = DATA_ROOT / "go/go-plus-2023-11-15-elk.json"
    GAF = LOCAL_BASE / "implementation/go_perturb/data/goa_human.gaf.gz"
    CPX = DATA_ROOT / "complexes/complexportal_9606.tsv"
    OMNI = DATA_ROOT / "omnipath_20261027/omnipath_interactions.tsv"

sys.path.insert(0, str(TXPERT_REPO))

import ckg_perturb.datasets as ds_mod
if ON_ORIX:
    ds_mod.GEARS_DIR = DATA_ROOT / "gears_pert_data"
    ds_mod.PERT_DIR = DATA_ROOT / "perturbseq"
    ds_mod.NADIG_DIR = DATA_ROOT / "nadig"

from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears, load_nadig_dev_fold, load_replogle_gwps
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    apply_self_knockdown_intervention,
    curveball_shuffle_features,
)
from scripts.gate1_round2_goplus import extract_round2_blocks

# Exact unmodified TxPert model from valence-labs/TxPert!
from gspp.models.txpert import TxPert


def kernel_to_pyg_top_k(K: np.ndarray, top_k: int = 20, min_val: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Convert an (N, N) similarity matrix into a PyG edge tuple (edge_index, edge_weight, N)
    matching TxPert's GSPGraph.process_graph(mode='top_20') format (directed src -> tgt, top-k per tgt).
    """
    n = K.shape[0]
    src_list, tgt_list, w_list = [], [], []
    K_off = K.copy()
    np.fill_diagonal(K_off, -1.0)
    for tgt in range(n):
        row = K_off[:, tgt]
        pos = np.where(row > min_val)[0]
        if len(pos) == 0:
            continue
        if len(pos) > top_k:
            top_idx = pos[np.argpartition(-row[pos], top_k)[:top_k]]
        else:
            top_idx = pos
        src_list.append(top_idx)
        tgt_list.append(np.full(len(top_idx), tgt, dtype=np.int64))
        w_list.append(row[top_idx].astype(np.float32))
    if not src_list:
        ei = torch.zeros((2, 0), dtype=torch.long)
        ew = torch.zeros((0,), dtype=torch.float)
        return ei, ew, n
    ei = torch.tensor(np.vstack([np.concatenate(src_list), np.concatenate(tgt_list)]), dtype=torch.long)
    ew = torch.tensor(np.concatenate(w_list), dtype=torch.float)
    return ei, ew, n


def load_txpert_static_graph(
    graph_path: Path,
    all_genes: List[str],
    top_k: int = 20,
    norm_weights: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Load TxPert's exact shipped go_top_50.csv or string/v11.5.parquet on all_genes."""
    g2i = {g: i for i, g in enumerate(all_genes)}
    n = len(all_genes)
    df = pd.read_parquet(graph_path) if graph_path.suffix == ".parquet" else pd.read_csv(graph_path)
    src_col = "regulator" if "regulator" in df.columns else "source"
    w_col = "importance" if "importance" in df.columns else "weight"
    sub = df[df[src_col].isin(g2i) & df["target"].isin(g2i)].copy()
    sub["s"] = sub[src_col].map(g2i).astype(np.int64)
    sub["t"] = sub["target"].map(g2i).astype(np.int64)
    sub["w"] = sub[w_col].astype(np.float32)
    sub = sub[sub["s"] != sub["t"]]
    if norm_weights and len(sub) > 0:
        mx = sub["w"].abs().max()
        if mx > 0:
            sub["w"] = sub["w"].abs() / mx
    if top_k is not None and len(sub) > 0:
        sub = sub.sort_values("w", ascending=False).groupby("t", sort=False).head(top_k)
    if len(sub) == 0:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.float), n
    ei = torch.tensor(np.vstack([sub["s"].to_numpy(), sub["t"].to_numpy()]), dtype=torch.long)
    ew = torch.tensor(sub["w"].to_numpy(), dtype=torch.float)
    return ei, ew, n


def train_and_predict_txpert(
    graph_dict: Dict[str, Tuple[torch.Tensor, torch.Tensor, int]],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    Y_all: np.ndarray,
    seed: int = 0,
    max_epochs: int = 300,
    patience: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cuda",
) -> np.ndarray:
    """Train unmodified TxPert (Exphormer-MG + MLP decoder) strictly on tr_idx with inner 15%
    validation early stopping (NEVER touching va_idx!), then predict va_idx deltas.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Inner 85/15 split of tr_idx for leak-free early stopping
    rng = np.random.default_rng(20261208 + seed)
    perm = rng.permutation(len(tr_idx))
    n_iv = max(16, int(0.15 * len(tr_idx)))
    inner_va = tr_idx[perm[:n_iv]]
    inner_tr = tr_idx[perm[n_iv:]]

    # Center targets by inner_tr mean (exact residual formulation; add back after!)
    mu_tr = Y_all[inner_tr].mean(axis=0, keepdims=True)
    Y_res = (Y_all - mu_tr).astype(np.float32)

    out_dim = Y_all.shape[1]
    graph_obj = SimpleNamespace(graph_dict=graph_dict)

    # Exact Exphormer-MG configuration from TxPert/configs/config-exphormer-mg.yaml
    pert_model_args = {
        "model_type": "exphormer",
        "layer_type": "exphormer_w_mpnn",
        "num_layers": 4,
        "hidden_dim": 128,
        "skip": "skip_cat",
        "dropout": 0.1,
        "num_heads": 2,
        "concat": True,
        "add_self_loops": True,
        "expander_degree": 3,
        "add_reverse_edges": True,
        "use_edge_weight": False,
        "use_struc_feat": False,
        "pos_enc": "none",
        "union_edge_type": "multihot",
        "edge_feat_map_type": "linear",
    }
    cntr_model_args = {"model_type": "mlp", "use_batch_norm": True, "use_layer_norm": False}

    model = TxPert(
        input_dim=out_dim,
        output_dim=out_dim,
        adata_output_dim=out_dim,
        graph=graph_obj,
        cntr_model_args=cntr_model_args,
        pert_model_args=pert_model_args,
        hidden_dim=512,
        latent_dim=64,
        dropout=0.2,
        use_batch_norm=True,
        use_layer_norm=False,
        no_basal_model=True,  # pseudobulk delta prediction directly via Exphormer + TxPert decoder
        no_pert_model=False,
        mse_weight=1.0,
        device=device,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    Y_tr_t = torch.tensor(Y_res[inner_tr], dtype=torch.float32, device=device)
    Y_iv_t = torch.tensor(Y_res[inner_va], dtype=torch.float32, device=device)
    idx_tr_t = torch.tensor(inner_tr, dtype=torch.long, device=device)
    idx_iv_t = torch.tensor(inner_va, dtype=torch.long, device=device)
    idx_va_t = torch.tensor(va_idx, dtype=torch.long, device=device)

    best_loss = float("inf")
    best_state = None
    no_imp = 0

    for _ep in range(max_epochs):
        model.train()
        opt.zero_grad()
        # Fast vectorized forward through exact TxPert.pert_model + TxPert.decoder!
        # (Identical mathematically to TxPert.forward with no_basal_model=True & single-gene pert_idxs,
        # without the Python for-loop over batch_size!)
        z_p = model.pert_model.forward()
        pred_tr = model.decoder(z_p[idx_tr_t])
        loss = F.mse_loss(pred_tr, Y_tr_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            z_p_ev = model.pert_model.forward()
            val_loss = float(F.mse_loss(model.decoder(z_p_ev[idx_iv_t]), Y_iv_t).item())
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        z_p_ev = model.pert_model.forward()
        pred_va = model.decoder(z_p_ev[idx_va_t]).cpu().numpy().astype(np.float64) + mu_tr
    return pred_va


def run_dataset(dataset: str, seeds: List[int], device: str) -> List[Dict]:
    t0 = time.time()
    print(f"\n=== TxPert Benchmark on {dataset} (device={device}, seeds={seeds}) ===", flush=True)
    if dataset == "K562_ess_trCV":
        fold = load_replogle_gears("replogle_k562_essential", 1, allow_test=False)
        ckg = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
        inner_cv = True
    elif dataset == "RPE1_ess_trCV":
        fold = load_replogle_gears("replogle_rpe1_essential", 1, allow_test=False)
        ckg = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
        inner_cv = True
    elif dataset == "HepG2_valF1":
        fold = load_nadig_dev_fold("hepg2", 0, allow_test=False)
        ckg = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
        inner_cv = False
    elif dataset == "Jurkat_valF1":
        fold = load_nadig_dev_fold("jurkat", 0, allow_test=False)
        ckg = OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
        inner_cv = False
    elif dataset == "K562_gwps_valF1":
        fold = load_replogle_gwps(0, strong_only=True, allow_test=False)
        ckg = OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
        inner_cv = False
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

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

    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]
    blks = extract_round2_blocks(ckg, all_genes)

    # Curveball-shuffled control blocks
    ckg_block_names = ("complex", "goplus_enriched_dir", "goplus_sharp_bridge", "reg1_goplus_unsigned", "tax_go", "goplus_ext")
    shuf_blks = {k: curveball_shuffle_features(all_genes, blks[k], seed=20261208 + i) for i, k in enumerate(ckg_block_names)}

    # Static TxPert shipped graphs
    g_go_untyped = load_txpert_static_graph(TXPERT_REPO / "data/graphs/go/go_top_50.csv", all_genes, top_k=20, norm_weights=False)
    g_string = load_txpert_static_graph(TXPERT_REPO / "data/graphs/string/v11.5.parquet", all_genes, top_k=20, norm_weights=True)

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

    # Prebuild fold-specific CKG PyG graphs strictly using tr_idx VI weights (zero leakage!)
    fold_graphs = []
    for tr_idx, _va_idx in splits:
        Ks, Ks_sh = {}, {}
        for b in ckg_block_names:
            Xb, _ = build_feature_matrix(all_genes, blks[b], tr_idx, min_train_df=2, max_train_df=250)
            _, wb = version_invariant_kernel_loo(Xb[tr_idx], D_full_all[tr_idx], power=1.0, with_idf=True)
            Ks[b] = apply_weighted_kernel(Xb, wb)

            Xbs, _ = build_feature_matrix(all_genes, shuf_blks[b], tr_idx, min_train_df=2, max_train_df=250)
            _, wbs = version_invariant_kernel_loo(Xbs[tr_idx], D_full_all[tr_idx], power=1.0, with_idf=True)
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
        fold_graphs.append((ckg_sub, shuf_sub))

    variants = [
        ("TxPert_GO_untyped", lambda fg: {"go": g_go_untyped}, False),
        ("TxPert_CKG_only", lambda fg: fg[0], False),
        ("TxPert_CKG_only_selfDO", lambda fg: fg[0], True),
        ("TxPert_Shuffled_CKG", lambda fg: fg[1], False),
        ("TxPert_STRING_only", lambda fg: {"string": g_string}, False),
        ("TxPert_MG_STRING_untypedGO", lambda fg: {"string": g_string, "go": g_go_untyped}, False),
        ("TxPert_MG_STRING_CKG", lambda fg: {"string": g_string, **fg[0]}, False),
        ("TxPert_MG_STRING_CKG_selfDO", lambda fg: {"string": g_string, **fg[0]}, True),
    ]

    # Cache predictions for identical graph configs before applying selfDO
    raw_pred_cache = {}
    rows = []
    for vname, gfn, do_self in variants:
        base_key = vname.replace("_selfDO", "")
        if base_key in raw_pred_cache:
            seed_preds = raw_pred_cache[base_key]
        else:
            seed_preds = []
            for sd in seeds:
                preds_all = np.zeros_like(Y_eval_true)
                off = 0
                for s_i, (tr_idx, va_idx) in enumerate(splits):
                    gdict = gfn(fold_graphs[s_i])
                    p_va = train_and_predict_txpert(gdict, tr_idx, va_idx, Y_all, seed=sd, device=device)
                    preds_all[off : off + len(va_idx)] = p_va
                    off += len(va_idx)
                seed_preds.append(preds_all)
            raw_pred_cache[base_key] = seed_preds

        # Evaluate each seed individually AND seed-mean ensemble
        per_seed_metrics = []
        adj_preds = []
        for p_raw in seed_preds:
            p = p_raw.copy()
            if do_self:
                off = 0
                for tr_idx, va_idx in splits:
                    p[off : off + len(va_idx)] = apply_self_knockdown_intervention(
                        p[off : off + len(va_idx)],
                        [all_genes[i] for i in va_idx],
                        top_readouts,
                        [all_genes[i] for i in tr_idx],
                        Y_all[tr_idx],
                    )
                    off += len(va_idx)
            adj_preds.append(p)
            m = evaluate_predictions(p, Y_eval_true, train_mean_ref)
            per_seed_metrics.append((summarize_metrics(m), summarize_metrics(m, no_cpx_mask)))

        # Mean across seeds (standard single-run expectation) AND ensemble prediction
        mean_all = {k: float(np.mean([pm[0][k] for pm in per_seed_metrics])) for k in per_seed_metrics[0][0]}
        std_all = {k: float(np.std([pm[0][k] for pm in per_seed_metrics])) for k in per_seed_metrics[0][0]}
        mean_nc = {k: float(np.mean([pm[1][k] for pm in per_seed_metrics])) for k in per_seed_metrics[0][1]}
        ens_m = evaluate_predictions(np.mean(adj_preds, axis=0), Y_eval_true, train_mean_ref)
        ens_all = summarize_metrics(ens_m)
        ens_nc = summarize_metrics(ens_m, no_cpx_mask)

        print(
            f"  [{dataset:15s}] {vname:28s} | "
            f"r_d={mean_all['r_delta']:.4f}±{std_all['r_delta']:.4f} "
            f"r_sys={mean_all['r_sys']:.4f}±{std_all['r_sys']:.4f} "
            f"r_s20={mean_all['r_sys20']:.4f} cent={mean_all['centroid_acc']:.4f} "
            f"retr={mean_all['retrieval']:.4f} L2={mean_all['l2']:.3f} | "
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
    print(f"  Completed TxPert {dataset} in {time.time() - t0:.1f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["K562_ess_trCV", "RPE1_ess_trCV", "HepG2_valF1", "Jurkat_valF1", "K562_gwps_valF1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = run_dataset(args.dataset, args.seeds, args.device)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, indent=2))
    print(f"Saved to {outp}")


if __name__ == "__main__":
    main()
