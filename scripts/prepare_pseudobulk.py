"""Reconstruct Perturb-seq pseudobulk.npz archives from public raw .h5ad deposits.

Supports exact deterministic reconstruction for:
  1. Replogle K562 essential & RPE1 essential (from GEARS Harvard Dataverse
     ``perturb_processed.h5ad``): computes per-condition mean expression across cells
     grouped by ``obs['condition']`` and writes ``conditions``, ``genes``, ``P`` (float32),
     and ``n_cells`` (int64).
  2. Nadig HepG2 & Jurkat (from GEO GSE264667 raw cell-level ``.h5ad``): normalizes each
     cell by ``log1p(10000 * count / obs['UMI_count'])``, averages cells per designed
     target gene (``obs['gene']``), and writes ``P`` (float32), ``conditions``, ``genes``,
     ``gene_names``, and ``cell_counts`` (int64).

Bundled exact split JSONs live in ``manifests/splits/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import scipy.sparse as sp


def build_gears_pseudobulk(h5ad_path: Path, out_npz: Path) -> None:
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path)
    X = adata.X
    conds_col = adata.obs["condition"].astype(str).to_numpy()
    gene_names = (
        adata.var["gene_name"].astype(str).to_numpy()
        if "gene_name" in adata.var.columns
        else adata.var_names.astype(str).to_numpy()
    )
    uniq_conds = sorted(set(conds_col))
    P = np.zeros((len(uniq_conds), X.shape[1]), dtype=np.float32)
    n_cells = np.zeros(len(uniq_conds), dtype=np.int64)
    for i, c in enumerate(uniq_conds):
        idx = np.where(conds_col == c)[0]
        n_cells[i] = len(idx)
        sub = X[idx]
        P[i] = np.asarray(sub.mean(axis=0)).ravel().astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        conditions=np.array(uniq_conds),
        genes=gene_names,
        P=P,
        n_cells=n_cells,
    )
    print(f"Wrote GEARS pseudobulk {out_npz}: P={P.shape}")


def build_nadig_pseudobulk(h5ad_path: Path, out_npz: Path) -> None:
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path)
    X = adata.X.tocsr() if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    umi = adata.obs["UMI_count"].to_numpy(dtype=np.float64)
    targets = adata.obs["gene"].astype(str).to_numpy()
    gene_ids = adata.var_names.astype(str).to_numpy()
    gene_names = (
        adata.var["gene_name"].astype(str).to_numpy()
        if "gene_name" in adata.var.columns
        else gene_ids
    )
    uniq_t = sorted(set(targets))
    P = np.zeros((len(uniq_t), X.shape[1]), dtype=np.float32)
    counts = np.zeros(len(uniq_t), dtype=np.int64)
    for i, t in enumerate(uniq_t):
        idx = np.where(targets == t)[0]
        counts[i] = len(idx)
        sub = X[idx].toarray().astype(np.float64)
        scale = 10000.0 / np.maximum(umi[idx, None], 1.0)
        norm = np.log1p(sub * scale)
        P[i] = norm.mean(axis=0).astype(np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        P=P,
        conditions=np.array(uniq_t),
        genes=gene_ids,
        gene_names=gene_names,
        cell_counts=counts,
    )
    print(f"Wrote Nadig pseudobulk {out_npz}: P={P.shape}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["gears", "nadig"])
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.mode == "gears":
        build_gears_pseudobulk(args.h5ad, args.out)
    else:
        build_nadig_pseudobulk(args.h5ad, args.out)


if __name__ == "__main__":
    main()
