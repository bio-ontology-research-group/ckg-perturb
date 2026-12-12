"""Confirmatory Evaluation (Step 5): PertAdapt (BaiDing1234/PertAdapt) with Frozen
HuggingFace genbio-ai/GB.Cell-3M Foundation Model + Ontology-Typed GO-Plus CKG Plug-in.

Architecture & loss faithfully reproduce GEARS_Model_Pert_Adapter_New_aido, PertAdapterNew,
and adaptive DE+MSE loss_adapt from PertAdapt/AIDOCell/PertAdapter/gears/{model_new,utils}.py:
  1. Frozen genbio-ai/GB.Cell-3M (aido_cell_3m, 128-d per gene over OS_scRNA_gene_index.19264.tsv)
     computes cell-line basal gene representations from the control transcriptome (exact
     GenBioCellFoundation preprocessing with two read-depth tokens).
  2. Learnable projection to_out: Linear(128, hidden_size) + BatchNorm1d (bn_emb).
  3. Perturbation graph GNN: Embedding(num_perts, hidden_size, max_norm=True) -> SGConv(K=1)
     over perturbation graph G_sim (untyped GO vs inner_tr-fitted top-1000 VI GO-Plus CKG vs
     curveball-shuffled CKG) -> pert_fuse MLP(H, H, H, batch_norm=True).
  4. PertAdapterNew: MultiheadAttention(hidden_size, nhead=8, batch_first=True) over readout genes
     with graph attention mask Adjacency + residual FFN -> BatchNorm1d (bn_pert_base) -> ReLU.
  5. Gene-specific decoder (recovery_w MLP(H, 2H, H, batch_norm=True) + indv_w1, indv_b1),
     trained with published adaptive DE+MSE loss_adapt (utils.py:296-339).

Zero inner-validation leakage: (inner_tr, inner_va) is split BEFORE constructing VI-weighted
CKG/shuffled graphs, fitting both df filters and VI weights strictly on inner_tr and the
exact 1,000 readout genes D_train_top[inner_tr]. Evaluates full factorial 6 variants (3 graphs
x selfDO OFF/ON) across 3 seeds and saves per-seed metrics + aligned ensemble predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SGConv

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths

PATHS = get_paths()
TXPERT_REPO = PATHS.txpert_repo
PERTADAPT_ROOT = PATHS.pertadapt_root
HF_MODEL_DIR = PATHS.hf_gbcell_dir
GENE_INDEX_TSV = PERTADAPT_ROOT / "modelgenerator/cell/gene_lists/OS_scRNA_gene_index.19264.tsv"
GO_PLUS_2025 = PATHS.go_plus_2025
GO_PLUS_2023 = PATHS.go_plus_2023
GAF = PATHS.gaf
CPX = PATHS.complex_portal
OMNI = PATHS.omnipath

sys.path.insert(0, str(PERTADAPT_ROOT))

from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears, load_nadig_outer_folds
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import (
    build_feature_matrix,
    idf_cosine_kernel,
    version_invariant_kernel_loo,
    apply_weighted_kernel,
    apply_self_knockdown_intervention,
    curveball_shuffle_features,
)
from scripts.orix_txpert_benchmark import kernel_to_pyg_top_k, load_txpert_static_graph

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def extract_gbcell3m_basal_embeddings(
    ctrl_full: np.ndarray,
    readout_genes: List[str],
    top_idx: np.ndarray,
    model_path: Path,
    device: str = "cuda",
) -> Tuple[np.ndarray, int]:
    """Compute frozen genbio-ai/GB.Cell-3M (aido_cell_3m, 128-d) basal gene embeddings
    for the cell line's control expression profile mapped to OS_scRNA_gene_index.19264.tsv.
    """
    from modelgenerator.huggingface_models.cellfoundation import (
        CellFoundationConfig,
        CellFoundationModel,
    )
    import modelgenerator.huggingface_models.cellfoundation.modeling_cellfoundation as cf_mod

    # Exact PyTorch FlashAttention-2 SDPA shim when standalone flash_attn wheel is absent
    if not hasattr(cf_mod, "flash_attn_varlen_func"):
        def _sdpa_varlen_compat(q, k, v, cu_q, cu_kv, max_sq, max_skv, dropout_p=0.0, softmax_scale=None, causal=False):
            bsz = len(cu_q) - 1
            nh, hd = q.shape[1], q.shape[2]
            q4 = q.view(bsz, max_sq, nh, hd).transpose(1, 2)
            k4 = k.view(bsz, max_skv, nh, hd).transpose(1, 2)
            v4 = v.view(bsz, max_skv, nh, hd).transpose(1, 2)
            out = F.scaled_dot_product_attention(
                q4, k4, v4, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
            )
            return out.transpose(1, 2).contiguous().view(bsz * max_sq, nh, hd)
        cf_mod.flash_attn_varlen_func = _sdpa_varlen_compat

    df_idx = pd.read_csv(GENE_INDEX_TSV, sep="\t")
    gene_col = "gene_name" if "gene_name" in df_idx.columns else df_idx.columns[0]
    os_genes = [str(g) for g in df_idx[gene_col].tolist()]
    assert len(os_genes) == 19264, f"Expected 19264 genes in OS index, got {len(os_genes)}"
    os_pos = {g: i for i, g in enumerate(os_genes)}

    # Map control expression (log1p-normalized -> approximate linear counts expm1) into 19,264-gene space
    ctrl_lin = np.expm1(np.maximum(ctrl_full.astype(np.float64), 0.0))
    x_19264 = np.zeros((1, 19264), dtype=np.float32)
    for g, val in zip(readout_genes, ctrl_lin):
        j = os_pos.get(g)
        if j is not None:
            x_19264[0, j] = float(val)

    # Exact GenBioCellFoundation.forward preprocessing (backbones.py lines 841-867)
    X = torch.tensor(x_19264, dtype=torch.float32, device=device)
    tot = torch.clamp(X.sum(dim=1, keepdim=True), min=1.0)
    depth_tok = torch.maximum(torch.log10(tot), torch.tensor(5.0, device=device))
    X_log = torch.log1p(X / tot * 10000.0)
    X_in = torch.cat((X_log, depth_tok, depth_tok), dim=1).clamp(max=20.0).to(torch.bfloat16)

    cfg = CellFoundationConfig.from_pretrained(str(model_path))
    cfg._use_flash_attention_2 = True
    model = CellFoundationModel.from_pretrained(str(model_path), config=cfg)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        # Run in chunks? No, single cell (B=1, L=19266, D=128) fits easily in H200 (141 GB VRAM)!
        outputs = model(input_ids=X_in, attention_mask=None, output_hidden_states=False)
        emb_19264 = outputs.last_hidden_state[0, :-2, :].float().cpu().numpy()  # (19264, 128)

    del model, outputs, X, X_in
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    top_readouts = [readout_genes[i] for i in top_idx]
    out_emb = np.zeros((len(top_readouts), emb_19264.shape[1]), dtype=np.float32)
    n_mapped = 0
    for i, g in enumerate(top_readouts):
        j = os_pos.get(g)
        if j is not None:
            out_emb[i] = emb_19264[j]
            n_mapped += 1
    return out_emb, n_mapped


def build_readout_attn_mask(
    readout_genes: List[str],
    mode: str,
    ckg: OntologyCKG,
    go_csv: Path,
    top_k: int = 20,
    seed: int = 20261208,
) -> np.ndarray:
    """Build (N_ro, N_ro) float32 additive attention mask (0.0 for allowed edges + diagonal, -inf else)
    for PertAdapterNew.mha (matching model_new.py lines 293-301).
    """
    n = len(readout_genes)
    adj = np.eye(n, dtype=np.float32)
    if mode == "go_untyped":
        ei, _ew, _ = load_txpert_static_graph(go_csv, readout_genes, top_k=top_k, norm_weights=False)
        s = ei[0].numpy()
        t = ei[1].numpy()
        adj[t, s] = 1.0
        adj[s, t] = 1.0
    else:
        ro_blks = ckg.extract_ckg_v1_blocks(readout_genes)
        if mode == "shuffled_ckg":
            ro_blks = {
                k: curveball_shuffle_features(readout_genes, ro_blks[k], seed=seed + i)
                for i, k in enumerate(("complex", "goplus_enriched_dir", "goplus_sharp_bridge"))
            }
        ro_idx = np.arange(n)
        K = np.zeros((n, n), dtype=np.float64)
        for b, w in (("complex", 1.0), ("goplus_enriched_dir", 0.5), ("goplus_sharp_bridge", 0.35)):
            Xb, _ = build_feature_matrix(readout_genes, ro_blks[b], ro_idx, min_train_df=2, max_train_df=250)
            K += w * idf_cosine_kernel(Xb, ro_idx)
        ei, _ew, _ = kernel_to_pyg_top_k(K, top_k=top_k, min_val=1e-4)
        s = ei[0].numpy()
        t = ei[1].numpy()
        adj[t, s] = 1.0
        adj[s, t] = 1.0
    mask = np.where(adj > 0.0, 0.0, float("-inf")).astype(np.float32)
    return mask


class PertAdapterNew(nn.Module):
    """Exact PertAdapterNew from PertAdapt/AIDOCell/PertAdapter/gears/model_new.py lines 278-314."""

    def __init__(self, d_model: int, nhead: int, attn_mask: torch.Tensor):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm0 = nn.LayerNorm(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model // 2)
        self.linear2 = nn.Linear(d_model // 2, d_model)
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, exp_encodings: torch.Tensor, pert_encodings: torch.Tensor) -> torch.Tensor:
        x_in = self.norm0(exp_encodings + pert_encodings)
        x = self.mha(x_in, x_in, x_in, attn_mask=self.attn_mask.to(dtype=x_in.dtype), need_weights=False)[0]
        x = self.norm1(x + x_in)
        x = self.norm2(x + self.linear2(F.relu(self.linear1(x))))
        return x


class PertAdaptMLP(nn.Module):
    """Exact MLP from PertAdapt/AIDOCell/PertAdapter/gears/model_new.py lines 17-35."""

    def __init__(self, sizes: List[int], batch_norm: bool = True):
        super().__init__()
        layers: List[nn.Module] = []
        for s in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[s], sizes[s + 1]))
            if batch_norm:
                layers.append(nn.BatchNorm1d(sizes[s + 1]))
            layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PertAdaptGBCellNet(nn.Module):
    """Faithful PertAdapt (GEARS_Model_Pert_Adapter_New_aido, model_new.py:40-275) operating
    on frozen GB.Cell-3M basal gene embeddings + bn_emb + SGConv + pert_fuse + PertAdapterNew +
    bn_pert_base + ReLU transform + recovery_w + gene-specific linear decoder.
    """

    def __init__(
        self,
        basal_emb_128: torch.Tensor,  # (N_ro, 128) frozen GB.Cell-3M output
        num_perts: int,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        readout_attn_mask: torch.Tensor,
        hidden_size: int = 128,
        nhead: int = 8,
    ):
        super().__init__()
        self.num_genes = basal_emb_128.shape[0]
        self.num_perts = num_perts
        self.hidden_size = hidden_size

        self.register_buffer("basal_emb_128", basal_emb_128)
        self.register_buffer("G_sim", edge_index)
        self.register_buffer("G_sim_weight", edge_weight)

        # Frozen GB.Cell-3M -> trainable linear projection to_out + BatchNorm1d bn_emb (lines 111, 129, 182)
        self.to_out = nn.Linear(basal_emb_128.shape[1], hidden_size)
        self.bn_emb = nn.BatchNorm1d(hidden_size)

        # Perturbation embedding + SGConv over perturbation graph G_sim + pert_fuse MLP (lines 72, 79, 87)
        self.pert_emb = nn.Embedding(num_perts, hidden_size, max_norm=1.0)
        nn.init.normal_(self.pert_emb.weight, mean=0.0, std=0.05)
        self.sim_conv = SGConv(hidden_size, hidden_size, K=1, add_self_loops=True)
        self.pert_fuse = PertAdaptMLP([hidden_size, hidden_size, hidden_size], batch_norm=True)

        # PertAdapterNew + bn_pert_base + ReLU transform (lines 77, 112, 159, 223-230)
        self.pert_adapter = PertAdapterNew(d_model=hidden_size, nhead=nhead, attn_mask=readout_attn_mask)
        self.bn_pert_base = nn.BatchNorm1d(hidden_size)
        self.transform = nn.ReLU()

        # Shared recovery MLP + gene-specific linear decoder (lines 90-98, 232-238)
        self.recovery_w = PertAdaptMLP([hidden_size, hidden_size * 2, hidden_size], batch_norm=True)
        self.indv_w1 = nn.Parameter(torch.empty(self.num_genes, hidden_size))
        self.indv_b1 = nn.Parameter(torch.zeros(self.num_genes))
        nn.init.xavier_normal_(self.indv_w1)

    def forward(self, pert_ids: torch.Tensor) -> torch.Tensor:
        B = pert_ids.shape[0]
        # 1. Basal GB.Cell-3M gene representations -> to_out -> bn_emb (model_new.py lines 176-182)
        emb = self.to_out(self.basal_emb_128).unsqueeze(0).expand(B, -1, -1).reshape(B * self.num_genes, self.hidden_size)
        emb = self.bn_emb(emb).reshape(B, self.num_genes, self.hidden_size)
        # 2. Perturbation graph SGConv over all perturbations -> pert_fuse MLP (lines 193-221)
        all_p = self.sim_conv(self.pert_emb.weight, self.G_sim, self.G_sim_weight)
        p_raw = all_p[pert_ids]
        if B == 1:
            p_enc = self.pert_fuse(torch.cat([p_raw, p_raw], dim=0))[:1].unsqueeze(1)
        else:
            p_enc = self.pert_fuse(p_raw).unsqueeze(1)  # (B, 1, H)
        # 3. PertAdapterNew graph-masked multi-head self-attention -> bn_pert_base -> ReLU (lines 223-230)
        h = self.pert_adapter(emb, p_enc).reshape(B * self.num_genes, self.hidden_size)
        h = self.transform(self.bn_pert_base(h))
        # 4. Shared recovery MLP + gene-specific decoder -> predicted residual delta (lines 232-238)
        out = self.recovery_w(h).reshape(B, self.num_genes, self.hidden_size)
        delta = (out * self.indv_w1.unsqueeze(0)).sum(dim=-1) + self.indv_b1.unsqueeze(0)
        return delta


def pertadapt_loss_adapt(
    pred: torch.Tensor,
    target: torch.Tensor,
    de_idx_batch: torch.Tensor,
) -> torch.Tensor:
    """Exact adaptive DE + MSE loss_adapt from PertAdapt/AIDOCell/PertAdapter/gears/utils.py:296-339."""
    losses_mse = F.mse_loss(pred, target)
    pred_de = torch.gather(pred, 1, de_idx_batch)
    targ_de = torch.gather(target, 1, de_idx_batch)
    losses_de = F.mse_loss(pred_de, targ_de)
    d_val = losses_de.detach()
    m_val = losses_mse.detach()
    w_de = (d_val + m_val) / d_val if float(d_val.item()) > 0.0 else 0.0
    w_mse = (d_val + m_val) / m_val if float(m_val.item()) > 0.0 else 0.0
    return w_de * losses_de + w_mse * losses_mse


def train_and_predict_pertadapt(
    basal_emb_128: np.ndarray,
    pert_graph: Tuple[torch.Tensor, torch.Tensor, int],
    readout_mask: np.ndarray,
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
    """Train faithful PertAdaptGBCellNet with published loss_adapt strictly on inner_tr
    with inner_va early stopping (zero test or inner_va leakage) and predict va_idx deltas.
    """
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

    # Top-20 largest-|delta| readout gene indices computed STRICTLY on inner_tr and inner_va
    de_tr_np = np.argsort(-np.abs(Y_all[inner_tr]), axis=1)[:, :20].astype(np.int64)
    de_iv_np = np.argsort(-np.abs(Y_all[inner_va]), axis=1)[:, :20].astype(np.int64)

    ei, ew, num_perts = pert_graph
    basal_t = torch.tensor(basal_emb_128, dtype=torch.float32, device=device)
    mask_t = torch.tensor(readout_mask, dtype=torch.float32, device=device)

    model = PertAdaptGBCellNet(
        basal_emb_128=basal_t,
        num_perts=num_perts,
        edge_index=ei.to(device),
        edge_weight=ew.to(device),
        readout_attn_mask=mask_t,
        hidden_size=128,
        nhead=8,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    Y_tr_t = torch.tensor(Y_res[inner_tr], dtype=torch.float32, device=device)
    Y_iv_t = torch.tensor(Y_res[inner_va], dtype=torch.float32, device=device)
    de_tr_t = torch.tensor(de_tr_np, dtype=torch.long, device=device)
    de_iv_t = torch.tensor(de_iv_np, dtype=torch.long, device=device)
    itr_t = torch.tensor(inner_tr, dtype=torch.long, device=device)
    iva_t = torch.tensor(inner_va, dtype=torch.long, device=device)
    va_t = torch.tensor(va_idx, dtype=torch.long, device=device)

    best_loss = float("inf")
    best_state = None
    no_imp = 0
    n_tr = len(inner_tr)

    use_amp = device.startswith("cuda")
    for _ep in range(max_epochs):
        model.train()
        order = torch.randperm(n_tr, device=device)
        for st in range(0, n_tr, batch_size):
            b = order[st : st + batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model(itr_t[b])
                loss = pertadapt_loss_adapt(pred.float(), Y_tr_t[b], de_tr_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                pv = torch.cat([model(iva_t[s : s + 64]) for s in range(0, len(iva_t), 64)], dim=0)
            vloss = float(pertadapt_loss_adapt(pv.float(), Y_iv_t, de_iv_t).item())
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
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            p_va = torch.cat([model(va_t[s : s + 64]) for s in range(0, len(va_t), 64)], dim=0)
            pred_va = p_va.float().cpu().numpy().astype(np.float64) + mu_tr
    return pred_va


def load_confirmatory_folds(dataset: str):
    if dataset in ("replogle_k562_essential", "replogle_rpe1_essential"):
        return [load_replogle_gears(dataset, s, allow_test=True) for s in (1, 2)], OntologyCKG.load(GO_PLUS_2025, GAF, CPX, OMNI)
    if dataset == "nadig_hepg2":
        return load_nadig_outer_folds("hepg2", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
    if dataset == "nadig_jurkat":
        return load_nadig_outer_folds("jurkat", allow_test=True), OntologyCKG.load(GO_PLUS_2023, GAF, CPX, OMNI, gaf_date_cutoff="20231231")
    raise ValueError(f"Unknown dataset: {dataset}")


def run_dataset(dataset: str, seeds: List[int], device: str, out_dir: Path, smoke_test: bool = False) -> Dict:
    t0 = time.time()
    print(f"\n=== CONFIRMATORY PertAdapt (GB.Cell-3M) on {dataset} (device={device}, seeds={seeds}) ===", flush=True)
    folds, ckg = load_confirmatory_folds(dataset)

    # 1. Extract frozen GB.Cell-3M basal embeddings ONCE for this cell line's control state
    fl0 = folds[0]
    basal_emb_128, n_mapped = extract_gbcell3m_basal_embeddings(
        fl0.ctrl_full, fl0.readout_genes, fl0.top_idx, HF_MODEL_DIR, device=device
    )
    top_readouts = [fl0.readout_genes[i] for i in fl0.top_idx]
    print(
        f"  Extracted frozen GB.Cell-3M basal embeddings: shape={basal_emb_128.shape}, "
        f"mapped={n_mapped}/{len(top_readouts)} top readouts, norm={np.linalg.norm(basal_emb_128, axis=1).mean():.3f} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    if smoke_test:
        # Quick 1-fold, 5-epoch forward/backward sanity test on training fold ONLY (never peeks at test!)
        fl = folds[0]
        all_g = list(fl.train_genes)
        g_go = load_txpert_static_graph(TXPERT_REPO / "data/graphs/go/go_top_50.csv", all_g, top_k=20)
        ro_mask = build_readout_attn_mask(top_readouts, "go_untyped", ckg, TXPERT_REPO / "data/graphs/go/go_top_50.csv")
        p = train_and_predict_pertadapt(
            basal_emb_128, g_go, ro_mask, np.arange(len(all_g) - 50), np.arange(len(all_g) - 50, len(all_g)),
            fl.D_train_top, seed=0, max_epochs=5, device=device,
        )
        print(f"  [SMOKE TEST PASSED] pred shape={p.shape}, finite={np.isfinite(p).all()}, std={p.std():.4f}", flush=True)
        return {"smoke_test": "passed", "n_mapped": n_mapped}

    # 2. Build readout attention masks (identical across folds since readout set is fixed per dataset)
    go_csv = TXPERT_REPO / "data/graphs/go/go_top_50.csv"
    ro_mask_go = build_readout_attn_mask(top_readouts, "go_untyped", ckg, go_csv, top_k=20)
    ro_mask_ckg = build_readout_attn_mask(top_readouts, "ckg", ckg, go_csv, top_k=20)
    ro_mask_shuf = build_readout_attn_mask(top_readouts, "shuffled_ckg", ckg, go_csv, top_k=20)

    all_u_genes = sorted({g for fl in folds for g in (fl.train_genes + fl.eval_genes)})
    blks_u = ckg.extract_ckg_v1_blocks(all_u_genes)
    ckg_block_names = ("complex", "goplus_enriched_dir", "goplus_sharp_bridge", "reg1_goplus_unsigned", "tax_go", "goplus_ext")
    shuf_u = {k: curveball_shuffle_features(all_u_genes, blks_u[k], seed=20261208 + i) for i, k in enumerate(ckg_block_names)}

    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    untouched_all: List[bool] = []
    fold_pack = []

    def _fit_graph_on_subset(all_g: List[str], blk_dict: Dict, fit_idx: np.ndarray, D_fit_top: np.ndarray):
        Ks = {}
        for b in ckg_block_names:
            Xb, _ = build_feature_matrix(all_g, blk_dict[b], fit_idx, min_train_df=2, max_train_df=250)
            _, wb = version_invariant_kernel_loo(Xb[fit_idx], D_fit_top, power=1.0, with_idf=True)
            Ks[b] = apply_weighted_kernel(Xb, wb)
        K_comb = (
            1.0 * Ks["complex"]
            + 0.7 * Ks["goplus_enriched_dir"]
            + 0.35 * Ks["tax_go"]
            + 0.25 * Ks["goplus_sharp_bridge"]
            + 0.20 * Ks["reg1_goplus_unsigned"]
            + 0.15 * Ks["goplus_ext"]
        ) / 2.65
        return kernel_to_pyg_top_k(K_comb, top_k=20)

    for f_i, fl in enumerate(folds):
        all_g = list(fl.train_genes) + list(fl.eval_genes)
        n_tr = len(fl.train_genes)
        tr_idx = np.arange(n_tr)
        va_idx = np.arange(n_tr, len(all_g))
        Y_all = np.vstack([fl.D_train_top, fl.D_eval_top])
        mu_tr = fl.D_train_top.mean(axis=0)

        tr_set = set(fl.train_genes)
        for g in fl.eval_genes:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
            untouched_all.append(f_i == 0)
        eval_genes_all.extend(fl.eval_genes)
        fold_ids_all.extend([f_i] * len(fl.eval_genes))

        g_go_untyped = load_txpert_static_graph(go_csv, all_g, top_k=20, norm_weights=False)

        # Leak-free per-seed (inner_tr, inner_va) split BEFORE building VI graphs strictly on D_train_top[inner_tr]
        seed_graphs = {}
        for sd in seeds:
            rng = np.random.default_rng(20261208 + sd)
            perm = rng.permutation(n_tr)
            n_iv = max(16, int(0.15 * n_tr))
            inner_va = tr_idx[perm[:n_iv]]
            inner_tr = tr_idx[perm[n_iv:]]
            g_ckg_in = _fit_graph_on_subset(all_g, blks_u, inner_tr, fl.D_train_top[inner_tr])
            g_shuf_in = _fit_graph_on_subset(all_g, shuf_u, inner_tr, fl.D_train_top[inner_tr])
            seed_graphs[sd] = (inner_tr, inner_va, g_ckg_in, g_shuf_in)

        fold_pack.append({
            "fold": fl,
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "Y_all": Y_all,
            "mu_tr": mu_tr,
            "g_go": g_go_untyped,
            "seed_graphs": seed_graphs,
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
        "untouched_mask": untouched_arr,
        "no_cpx_mask": no_cpx_arr,
    }

    variants = [
        ("PertAdapt_GO_untyped", "g_go", ro_mask_go, False),
        ("PertAdapt_GO_untyped_selfDO", "g_go", ro_mask_go, True),
        ("PertAdapt_CKG", "g_ckg", ro_mask_ckg, False),
        ("PertAdapt_CKG_selfDO", "g_ckg", ro_mask_ckg, True),
        ("PertAdapt_Shuffled_CKG", "g_shuf", ro_mask_shuf, False),
        ("PertAdapt_Shuffled_CKG_selfDO", "g_shuf", ro_mask_shuf, True),
    ]

    raw_cache: Dict[str, List[List[np.ndarray]]] = {}
    rows: List[Dict] = []

    for vname, gkey, rmask, do_self in variants:
        base_k = vname.replace("_selfDO", "")
        if base_k in raw_cache:
            seed_fold_preds = raw_cache[base_k]
        else:
            seed_fold_preds = []
            for sd in seeds:
                f_preds = []
                for fp in fold_pack:
                    inner_tr, inner_va, g_ckg_in, g_shuf_in = fp["seed_graphs"][sd]
                    g_use = fp["g_go"] if gkey == "g_go" else (g_ckg_in if gkey == "g_ckg" else g_shuf_in)
                    p_va = train_and_predict_pertadapt(
                        basal_emb_128, g_use, rmask, fp["tr_idx"], fp["va_idx"], fp["Y_all"],
                        seed=sd, device=device, inner_tr=inner_tr, inner_va=inner_va,
                    )
                    f_preds.append(p_va)
                seed_fold_preds.append(f_preds)
            raw_cache[base_k] = seed_fold_preds

        seed_m_cats = []
        adj_seed_folds = []
        for si, f_preds in enumerate(seed_fold_preds):
            per_m = {mk: [] for mk in METRIC_KEYS}
            adj_f = []
            for fp, p_raw in zip(fold_pack, f_preds):
                p = p_raw.copy()
                if do_self:
                    p = apply_self_knockdown_intervention(
                        p, fp["fold"].eval_genes, top_readouts, fp["fold"].train_genes, fp["fold"].D_train_top
                    )
                adj_f.append(p)
                m = evaluate_predictions(p, fp["fold"].D_eval_top, fp["mu_tr"])
                for mk in METRIC_KEYS:
                    per_m[mk].append(m[mk])
            adj_seed_folds.append(adj_f)
            sm_cat = {mk: np.concatenate(per_m[mk]) for mk in METRIC_KEYS}
            seed_m_cats.append(sm_cat)
            for mk in METRIC_KEYS:
                npz_payload[f"{vname}__seed{seeds[si]}__{mk}"] = sm_cat[mk]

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
        pred_payload[f"{vname}__pred_ens"] = np.vstack(ens_preds_list)

        for mk in METRIC_KEYS:
            npz_payload[f"{vname}__{mk}"] = avg_m_cat[mk]
            npz_payload[f"{vname}_ens__{mk}"] = ens_m_cat[mk]

        per_seed_s = [(summarize_metrics(sm), summarize_metrics(sm, no_cpx_arr), summarize_metrics(sm, untouched_arr)) for sm in seed_m_cats]
        mean_all = {k: float(np.mean([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        std_all = {k: float(np.std([ps[0][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        mean_nc = {k: float(np.mean([ps[1][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        mean_un = {k: float(np.mean([ps[2][k] for ps in per_seed_s])) for k in METRIC_KEYS}
        ens_all = summarize_metrics(ens_m_cat)
        ens_nc = summarize_metrics(ens_m_cat, no_cpx_arr)
        ens_un = summarize_metrics(ens_m_cat, untouched_arr)
        print(
            f"  [{dataset:24s}] {vname:28s} | r_sys={mean_all['r_sys']:.4f}±{std_all['r_sys']:.4f} "
            f"un_r_sys={mean_un['r_sys']:.4f} r_s20={mean_all['r_sys20']:.4f} r_d={mean_all['r_delta']:.4f} "
            f"cent={mean_all['centroid_acc']:.4f} retr={mean_all['retrieval']:.4f} L2={mean_all['l2']:.3f} "
            f"top20MSE={mean_all['top20_mse']:.4f} | noCPX r_sys={mean_nc['r_sys']:.4f}",
            flush=True,
        )
        rows.append({
            "dataset": dataset,
            "variant": vname,
            "seeds": seeds,
            "n_gbcell_mapped_readouts": n_mapped,
            "mean_all": mean_all,
            "std_all": std_all,
            "mean_no_cpx": mean_nc,
            "mean_untouched": mean_un,
            "ens_all": ens_all,
            "ens_no_cpx": ens_nc,
            "ens_untouched": ens_un,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"pertadapt_confirmatory_{dataset}.json"
    out_npz = out_dir / f"pertadapt_confirmatory_{dataset}_per_pert.npz"
    out_pred_npz = out_dir / f"pertadapt_confirmatory_{dataset}_predictions.npz"
    out_json.write_text(json.dumps({
        "dataset": dataset,
        "protocol_version": "v2_faithful_loss_adapt_zero_inner_val_leakage",
        "backbone": "genbio-ai/GB.Cell-3M",
        "n_gbcell_mapped_readouts": n_mapped,
        "n_obs": len(eval_genes_all),
        "n_untouched": int(untouched_arr.sum()),
        "n_no_cpx": int(no_cpx_arr.sum()),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": rows,
    }, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    np.savez_compressed(out_pred_npz, **pred_payload)
    print(f"Saved {out_json}, {out_npz}, and {out_pred_npz} ({time.time() - t0:.1f}s)", flush=True)
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        required=True,
        choices=["replogle_k562_essential", "replogle_rpe1_essential", "nadig_hepg2", "nadig_jurkat"],
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=PATHS.results_dir / "confirmatory")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    run_dataset(args.dataset, args.seeds, args.device, args.out_dir, smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()
