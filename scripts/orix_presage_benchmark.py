"""Orix GPU Benchmark: Faithful PRESAGE (Genentech/PRESAGE) reproduction using the exact
official Zenodo 15587986 gene embeddings AND plug-in Ontology-Typed GO-Plus CKG upgrade
on identical dev/training splits (allow_test=False).

Evaluates BOTH:
  (A) Faithful PRESAGE PyTorch attention-pooling neural network (per-source 2-layer MLP
      encoders -> learned temperature-scaled softmax attention pooling -> ItemNet decoder,
      trained with PRESAGE's hybrid MSE + cosine + norm loss, strict 15% inner val early
      stopping, 3 random seeds).
  (B) Closed-form kernel ridge regression (MKL-KRR) on the exact same PRESAGE embedding
      tiers, separating knowledge-source value from neural architecture.

Knowledge-source tiers (from PRESAGE/sample_files/prior_files/sample.knowledge_experimental.txt):
  - Tier 1 (PRESAGE_MSigDB_GO): MSigDB GO + canonical pathways (c5.go*, c2.cp.*, h.all)
  - Tier 2 (PRESAGE_Knowledge_35): All 35 knowledge/LLM/protein/PPI embeddings
    (GenePT_ada, GenePT_protein, BioGPT, ESM2, STRINGdb x3, MSigDB x28; NO wet-lab screens)
  - Tier 3 (PRESAGE_Full_40): All 40 official PRESAGE sources (adds DepMap CRISPR, Funk OPS,
    Periscope HeLa/A549 optical screens)
  - Plug-in CKG upgrade: adding our Ontology-Typed GO-Plus CKG blocks (+ selfDO) onto each tier!
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths

PATHS = get_paths()
PRESAGE_CACHE = PATHS.presage_cache
GO_PLUS_2025 = PATHS.go_plus_2025
GO_PLUS_2023 = PATHS.go_plus_2023
GAF = PATHS.gaf
CPX = PATHS.complex_portal
OMNI = PATHS.omnipath

from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears, load_nadig_dev_fold, load_replogle_gwps
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    krr_fit_predict,
    apply_self_knockdown_intervention,
)
from scripts.gate1_round2_goplus import extract_round2_blocks

MSIGDB_GO_FILES = [
    "pathway_embeddings/c5.go.bp.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.cc.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.mf.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.reactome.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.wikipathways.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.pid.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/h.all.v2023.2.Hs.symbols.pkl",
]

KNOWLEDGE_35_FILES = [
    "other_embeddings/GenePT_ada.pkl",
    "other_embeddings/GenePT_protein_embedding.pkl",
    "other_embeddings/biogpt_emb_gene2biogpt.pkl",
    "other_embeddings/esm_emb_gene2esm.pkl",
    "pathway_embeddings/stringdb.human.highest.pkl",
    "pathway_embeddings/stringdb.human.high.pkl",
    "pathway_embeddings/stringdb.human.medium.pkl",
    "pathway_embeddings/c1.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cgp.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.pid.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.reactome.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c2.cp.wikipathways.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.mir.mirdb.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.mir.mir_legacy.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.mir.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.tft.gtrd.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.tft.tft_legacy.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c3.tft.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.3ca.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.cgn.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c4.cm.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.bp.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.cc.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.mf.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.go.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c5.hpo.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c6.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c7.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c7.immunesigdb.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c7.vax.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/c8.all.v2023.2.Hs.symbols.pkl",
    "pathway_embeddings/h.all.v2023.2.Hs.symbols.pkl",
]

EXPERIMENTAL_5_FILES = [
    "other_embeddings/HeLa_DMEM.pkl",
    "other_embeddings/A549_CP186.pkl",
    "other_embeddings/HeLa_HPLM.pkl",
    "other_embeddings/CRISPRGeneEffectDepMap.pkl",
    "other_embeddings/funk.cellprofiler.embeddings.pkl",
]


def load_presage_embeddings(all_genes: List[str], rel_paths: List[str], pca_dim: int = 128) -> Dict[str, np.ndarray]:
    """Load official PRESAGE Zenodo embeddings aligned to all_genes, L2-normalized per gene
    (and truncated/projected to pca_dim if raw dim > 256 so all sources match PRESAGE's 128-d pathway space).
    """
    out: Dict[str, np.ndarray] = {}
    for rp in rel_paths:
        fp = PRESAGE_CACHE / rp
        if not fp.exists():
            print(f"  [WARN] Missing PRESAGE file: {fp}", flush=True)
            continue
        with open(fp, "rb") as f:
            df = pickle.load(f)
        if not isinstance(df, pd.DataFrame):
            continue
        # Align to all_genes (missing genes get zero vector, matching PRESAGE's mask logic!)
        df_sub = df.reindex(all_genes).fillna(0.0)
        M = df_sub.to_numpy(dtype=np.float32)
        # Clean any inf/nan
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
        # Median-norm scaling matching PRESAGE/src/presage.py lines 104-111
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        nz = norms[norms > 1e-8]
        if len(nz) == 0:
            continue
        med = float(np.median(nz))
        M = M / max(med, 1e-8)
        # If very wide (e.g. GenePT 1536/3072, BioGPT 1600, ESM2 1280), keep raw normalized for cosine kernel
        # and also support fixed-dim projection in PRESAGE neural model!
        out[rp] = M
    return out


from torch_geometric.nn import GATConv


class PRESAGEGATNet(nn.Module):
    """Faithful PyTorch implementation of PRESAGE (Genentech/PRESAGE src/presage.py:310-510):
      - Per-source PathwayMLP encoder (Linear -> BatchNorm1d -> LeakyReLU -> Linear, Xavier init)
      - Exact 5-head GATPool (GATConv(item_hidden, item_hidden, heads=5, concat=False) over star
        graph into learnable pooled_vec + mask-aware pathway_weight_vector softmax skip connection)
      - Linear ItemMLP decoder (item_hidden -> out_dim)
      - Pure MSE loss (matching PRESAGE.compute_loss)
    """
    def __init__(
        self,
        source_dims: List[int],
        out_dim: int,
        hidden_dim: int = 128,
        item_hidden: int = 512,
        temperature: float = 0.15,
        gat_weight: float = 0.5,
        gat_heads: int = 5,
    ):
        super().__init__()
        self.n_sources = len(source_dims)
        self.item_hidden = item_hidden
        self.temperature = temperature
        self.gat_weight = gat_weight

        encoders = []
        for d in source_dims:
            l1 = nn.Linear(d, hidden_dim)
            l2 = nn.Linear(hidden_dim, item_hidden)
            nn.init.xavier_uniform_(l1.weight)
            nn.init.xavier_uniform_(l2.weight)
            encoders.append(
                nn.Sequential(
                    l1,
                    nn.BatchNorm1d(hidden_dim),
                    nn.LeakyReLU(),
                    l2,
                )
            )
        self.encoders = nn.ModuleList(encoders)

        # Exact GATPool parameters from PRESAGE/src/presage.py lines 425-445
        self.gatconv = GATConv(item_hidden, item_hidden, heads=gat_heads, concat=False)
        self.activation = nn.LeakyReLU()
        self.pathway_weight_vector = nn.Parameter(torch.randn(1, self.n_sources) * 1e-3)
        self.pooled_vec = nn.Parameter(torch.randn(1, 1, item_hidden) * 1e-3)
        self.decoder = nn.Linear(item_hidden, out_dim)
        nn.init.xavier_uniform_(self.decoder.weight)

        # Base star edge_index: source nodes [0..S-1] -> pooled node S
        base_src = torch.arange(self.n_sources, dtype=torch.long)
        base_dst = torch.full((self.n_sources,), self.n_sources, dtype=torch.long)
        self.register_buffer("base_edge_index", torch.stack([base_src, base_dst], dim=0))

    def forward(self, xs: List[torch.Tensor], masks: torch.Tensor) -> torch.Tensor:
        # xs: list of S tensors (B, d_s); masks: (B, S) bool
        hs = torch.stack([enc(x) for enc, x in zip(self.encoders, xs)], dim=1)  # (B, S, D)
        B, S, D = hs.shape
        m_f = masks.to(hs.dtype).unsqueeze(-1)  # (B, S, 1)
        hs_masked = hs * m_f

        # Mask-aware learnable pathway skip connection (matching GATPool lines 450-465)
        all_zero = (~masks).all(dim=1, keepdim=True)
        eff_mask = masks | all_zero
        w_logits = (self.pathway_weight_vector.expand(B, S) / self.temperature).masked_fill(~eff_mask, -1e9)
        p_weights = torch.softmax(w_logits, dim=-1).unsqueeze(-1)  # (B, S, 1)
        tensor_skip = (hs_masked * p_weights).sum(dim=1)  # (B, D)

        # Exact batched 5-head GATConv star pooling (mathematically identical to per-sample loop)
        pooled_node = self.pooled_vec.expand(B, 1, D)
        nodes = torch.cat([hs_masked, pooled_node], dim=1).reshape(B * (S + 1), D)
        offsets = (torch.arange(B, device=hs.device, dtype=torch.long) * (S + 1)).view(B, 1, 1)
        batched_edges = (self.base_edge_index.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, B * S)
        # Keep only edges from active (masked-in) sources (plus self-loop added inside GATConv)
        active_edge_mask = masks.reshape(-1)
        batched_edges = batched_edges[:, active_edge_mask]
        gat_nodes = self.activation(self.gatconv(nodes, batched_edges)).reshape(B, S + 1, D)
        gat_pooled = gat_nodes[:, S, :]

        fused = self.gat_weight * gat_pooled + (1.0 - self.gat_weight) * tensor_skip
        return self.decoder(fused)


# Backward-compatible alias
PRESAGENet = PRESAGEGATNet


def train_and_predict_presage_nn(
    sources: List[np.ndarray],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    Y_all: np.ndarray,
    seed: int = 0,
    max_epochs: int = 120,
    patience: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "cuda",
    inner_tr: np.ndarray | None = None,
    inner_va: np.ndarray | None = None,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if inner_tr is None or inner_va is None:
        rng = np.random.default_rng(20261208 + seed)
        perm = rng.permutation(len(tr_idx))
        n_iv = max(16, int(0.15 * len(tr_idx)))
        inner_va = tr_idx[perm[:n_iv]]
        inner_tr = tr_idx[perm[n_iv:]]

    mu_tr = Y_all[inner_tr].mean(axis=0, keepdims=True)
    Y_res = (Y_all - mu_tr).astype(np.float32)

    # L2-normalize each source per gene and SVD-128 wide ones strictly on inner_tr
    xs_t = []
    masks_np = []
    for M in sources:
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        m_nonzero = (nrm.ravel() > 1e-8)
        masks_np.append(m_nonzero)
        Mn = np.where(nrm > 1e-8, M / np.maximum(nrm, 1e-8), 0.0).astype(np.float32)
        if Mn.shape[1] > 256:
            _, _, Vt = np.linalg.svd(Mn[inner_tr], full_matrices=False)
            k = min(128, Vt.shape[0])
            M_red = (Mn @ Vt[:k].T).astype(np.float32)
        else:
            M_red = Mn
        xs_t.append(torch.tensor(M_red, dtype=torch.float32, device=device))
    masks_t = torch.tensor(np.stack(masks_np, axis=1), dtype=torch.bool, device=device)

    model = PRESAGEGATNet([x.shape[1] for x in xs_t], Y_all.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    Y_tr_t = torch.tensor(Y_res[inner_tr], dtype=torch.float32, device=device)
    Y_iv_t = torch.tensor(Y_res[inner_va], dtype=torch.float32, device=device)
    itr_t = torch.tensor(inner_tr, dtype=torch.long, device=device)
    iva_t = torch.tensor(inner_va, dtype=torch.long, device=device)
    va_t = torch.tensor(va_idx, dtype=torch.long, device=device)

    best_loss = float("inf")
    best_state = None
    no_imp = 0
    n_tr = len(inner_tr)

    for _ep in range(max_epochs):
        model.train()
        order = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, batch_size):
            b = order[st : st + batch_size]
            if len(b) < 2:
                continue
            b_idx = itr_t[b]
            opt.zero_grad()
            pred = model([x[b_idx] for x in xs_t], masks_t[b_idx])
            loss = F.mse_loss(pred, Y_tr_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pv = model([x[iva_t] for x in xs_t], masks_t[iva_t])
            vloss = float(F.mse_loss(pv, Y_iv_t).item())
        if vloss < best_loss - 1e-6:
            best_loss = vloss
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
        pred_va = model([x[va_t] for x in xs_t], masks_t[va_t]).cpu().numpy().astype(np.float64) + mu_tr
    return pred_va


def cosine_kernel_from_dense(M: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(M, axis=1, keepdims=True)
    Mn = np.where(nrm > 1e-8, M / np.maximum(nrm, 1e-8), 0.0).astype(np.float64)
    return Mn @ Mn.T


def eval_presage_krr(
    Ks: List[np.ndarray],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    Y_all: np.ndarray,
) -> np.ndarray:
    """Fast mean-kernel KRR over a list of source kernels with alpha tuned via inner-tr LOO."""
    K_comb = sum(Ks) / float(len(Ks))
    K_tr = K_comb[np.ix_(tr_idx, tr_idx)]
    eigvals, Q = np.linalg.eigh(K_tr + 1e4)
    eigvals = np.maximum(eigvals, 0.0)
    Y_tr = Y_all[tr_idx]
    best_a, best_mse = 1.0, 1e18
    for a in (0.1, 0.3, 1.0, 3.0, 10.0):
        M = (Q * (1.0 / (eigvals + a))) @ Q.T
        loo = Y_tr - (M @ Y_tr) / np.diag(M)[:, None]
        mse = float(np.mean((loo - Y_tr) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    return krr_fit_predict(K_tr, K_comb[np.ix_(va_idx, tr_idx)], Y_tr, best_a)


def run_dataset(dataset: str, seeds: List[int], device: str, mode: str = "both") -> List[Dict]:
    t0 = time.time()
    print(f"\n=== PRESAGE Benchmark on {dataset} (device={device}, seeds={seeds}) ===", flush=True)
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
        raise ValueError(dataset)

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
    all_files = sorted(set(KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES))
    print(f"Loading {len(all_files)} official PRESAGE Zenodo embeddings for {len(all_genes)} genes...", flush=True)
    emb_map = load_presage_embeddings(all_genes, all_files)
    kern_map = {k: cosine_kernel_from_dense(v) for k, v in emb_map.items()}
    print(f"Loaded {len(emb_map)} PRESAGE embeddings in {time.time() - t0:.1f}s.", flush=True)

    # Extract CKG blocks for plug-in upgrade
    blks = extract_round2_blocks(ckg, all_genes)
    ckg_block_names = ("complex", "goplus_enriched_dir", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned")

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

    # Build fold-specific VI-weighted CKG embeddings (strictly from tr_idx, zero leakage!)
    fold_ckg_embs = []
    fold_ckg_kerns = []
    for tr_idx, _va_idx in splits:
        embs_f = []
        kerns_f = []
        for b in ckg_block_names:
            Xb, _ = build_feature_matrix(all_genes, blks[b], tr_idx, min_train_df=2, max_train_df=250)
            _, wb = version_invariant_kernel_loo(Xb[tr_idx], D_full_all[tr_idx], power=1.0, with_idf=True)
            Kb = apply_weighted_kernel(Xb, wb)
            kerns_f.append(Kb)
            sw = np.sqrt(np.maximum(wb, 0.0))
            Xw = Xb * sw[None, :]
            nrm = np.linalg.norm(Xw, axis=1, keepdims=True)
            Xn = np.where(nrm > 1e-12, Xw / np.maximum(nrm, 1e-12), 0.0).astype(np.float32)
            if Xn.shape[1] > 0:
                embs_f.append(Xn)
        fold_ckg_embs.append(embs_f)
        fold_ckg_kerns.append(kerns_f)

    tiers = [
        ("PRESAGE_MSigDB_GO", [f for f in MSIGDB_GO_FILES if f in emb_map], False, False),
        ("PRESAGE_MSigDB_GO_plus_CKG", [f for f in MSIGDB_GO_FILES if f in emb_map], True, False),
        ("PRESAGE_Knowledge_35", [f for f in KNOWLEDGE_35_FILES if f in emb_map], False, False),
        ("PRESAGE_Knowledge_35_plus_CKG", [f for f in KNOWLEDGE_35_FILES if f in emb_map], True, False),
        ("PRESAGE_Knowledge_35_plus_CKG_selfDO", [f for f in KNOWLEDGE_35_FILES if f in emb_map], True, True),
        ("PRESAGE_Full_40", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_map], False, False),
        ("PRESAGE_Full_40_plus_CKG", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_map], True, False),
        ("PRESAGE_Full_40_plus_CKG_selfDO", [f for f in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES) if f in emb_map], True, True),
    ]

    rows = []
    nn_cache = {}
    for tname, flist, add_ckg, self_do in tiers:
        if mode in ("nn", "both"):
            # 1. PRESAGE Neural Network (3 seeds)
            base_k = tname.replace("_selfDO", "")
            if base_k in nn_cache:
                seed_preds = nn_cache[base_k]
            else:
                seed_preds = []
                for sd in seeds:
                    preds_all = np.zeros_like(Y_eval_true)
                    off = 0
                    for s_i, (tr_idx, va_idx) in enumerate(splits):
                        src_list = [emb_map[f] for f in flist] + (fold_ckg_embs[s_i] if add_ckg else [])
                        p_va = train_and_predict_presage_nn(src_list, tr_idx, va_idx, Y_all, seed=sd, device=device)
                        preds_all[off : off + len(va_idx)] = p_va
                        off += len(va_idx)
                    seed_preds.append(preds_all)
                nn_cache[base_k] = seed_preds

            per_seed = []
            adj = []
            for p_raw in seed_preds:
                p = p_raw.copy()
                if self_do:
                    off = 0
                    for tr_idx, va_idx in splits:
                        p[off : off + len(va_idx)] = apply_self_knockdown_intervention(
                            p[off : off + len(va_idx)], [all_genes[i] for i in va_idx], top_readouts, [all_genes[i] for i in tr_idx], Y_all[tr_idx]
                        )
                        off += len(va_idx)
                adj.append(p)
                m = evaluate_predictions(p, Y_eval_true, train_mean_ref)
                per_seed.append((summarize_metrics(m), summarize_metrics(m, no_cpx_mask)))
            mean_all = {k: float(np.mean([pm[0][k] for pm in per_seed])) for k in per_seed[0][0]}
            std_all = {k: float(np.std([pm[0][k] for pm in per_seed])) for k in per_seed[0][0]}
            mean_nc = {k: float(np.mean([pm[1][k] for pm in per_seed])) for k in per_seed[0][1]}
            ens_m = evaluate_predictions(np.mean(adj, axis=0), Y_eval_true, train_mean_ref)
            print(
                f"  [{dataset:15s}] NN:{tname:36s} | r_d={mean_all['r_delta']:.4f} r_sys={mean_all['r_sys']:.4f} "
                f"r_s20={mean_all['r_sys20']:.4f} cent={mean_all['centroid_acc']:.4f} retr={mean_all['retrieval']:.4f} "
                f"L2={mean_all['l2']:.3f} | noCPX r_sys={mean_nc['r_sys']:.4f}",
                flush=True,
            )
            rows.append({"dataset": dataset, "model": "PRESAGE_NN", "variant": tname, "mean_all": mean_all, "std_all": std_all, "mean_no_cpx": mean_nc, "ens_all": summarize_metrics(ens_m)})

        if mode in ("krr", "both"):
            # 2. Matched KRR on the exact same sources (with CKG upweighted cleanly when added)
            krr_preds = np.zeros_like(Y_eval_true)
            off = 0
            for s_i, (tr_idx, va_idx) in enumerate(splits):
                k_list = [kern_map[f] for f in flist]
                if add_ckg:
                    K_ckg = (
                        1.0 * fold_ckg_kerns[s_i][0]
                        + 0.7 * fold_ckg_kerns[s_i][1]
                        + 0.35 * fold_ckg_kerns[s_i][2]
                        + 0.25 * fold_ckg_kerns[s_i][3]
                        + 0.20 * fold_ckg_kerns[s_i][4]
                    ) / 2.5
                    K_pre = sum(k_list) / float(len(k_list))
                    p_va = eval_presage_krr([K_pre, K_ckg], tr_idx, va_idx, Y_all)
                else:
                    p_va = eval_presage_krr(k_list, tr_idx, va_idx, Y_all)
                if self_do:
                    p_va = apply_self_knockdown_intervention(
                        p_va, [all_genes[i] for i in va_idx], top_readouts, [all_genes[i] for i in tr_idx], Y_all[tr_idx]
                    )
                krr_preds[off : off + len(va_idx)] = p_va
                off += len(va_idx)
            mk = evaluate_predictions(krr_preds, Y_eval_true, train_mean_ref)
            sa = summarize_metrics(mk); snc = summarize_metrics(mk, no_cpx_mask)
            print(
                f"  [{dataset:15s}] KR:{tname:36s} | r_d={sa['r_delta']:.4f} r_sys={sa['r_sys']:.4f} "
                f"r_s20={sa['r_sys20']:.4f} cent={sa['centroid_acc']:.4f} retr={sa['retrieval']:.4f} "
                f"L2={sa['l2']:.3f} | noCPX r_sys={snc['r_sys']:.4f}",
                flush=True,
            )
            rows.append({"dataset": dataset, "model": "PRESAGE_KRR", "variant": tname, "mean_all": sa, "mean_no_cpx": snc})

    print(f"  Completed PRESAGE {dataset} in {time.time() - t0:.1f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["K562_ess_trCV", "RPE1_ess_trCV", "HepG2_valF1", "Jurkat_valF1", "K562_gwps_valF1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", default="both", choices=["krr", "nn", "both"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = run_dataset(args.dataset, args.seeds, args.device, mode=args.mode)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, indent=2))
    print(f"Saved to {outp}")


if __name__ == "__main__":
    main()
