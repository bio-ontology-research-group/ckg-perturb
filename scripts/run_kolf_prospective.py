"""Pre-registered single-shot confirmatory evaluation on the KOLF2.1J hiPSC Perturb-seq Atlas.

Implements PROSPECTIVE_KOLF_CONTRACT.json (tagged v1.7.0-pre-kolf before download):
  - Screen: KOLF_Strong_Perturbations.h5ad (Doctor et al., Nature Biotechnology 2026;
    Figshare+ DOI 10.25452/figshare.plus.27261219.v1; CC BY 4.0; MD5 28bcfff0679e7c6c35bdd584f3626362).
  - Backed chunked HDF5 preprocessing: per-cell CP10K + log1p (if raw counts), >= 30 cells/target,
    top 1,000 global NTC-expressed readout genes, batch-aware control-subtracted pseudobulk.
  - Pre-publication knowledge snapshots: go-plus-2023-11-15-elk.json + asserted go-basic-2023-11-15.json,
    GAF <= 2023-12-31, pinned Complex Portal, STRING v12.0 (exp+db >= 0.7, top m=32), PRESAGE 40 sources.
  - Deterministic 5-fold CV (seed=20261215), 3-fold strided inner CV (seed=20261215 + fold_i).
  - Primary endpoint: r_sys_orth; 5-contrast primary Holm-Bonferroni family (K1-K5) + secondary diagnostics
    (KS1-KS6, 20-seed Rand 5-blk distribution, off-target-masked r_sys_orth, per-complex recovery).

Supports:
  --preprocess-only  Stream H5AD -> compact pseudobulk cache NPZ (verifies MD5)
  --fold <0..4>      Run a single CV fold in parallel on cluster CPUs
  --rand5-fold <0..4> Run the 20-seed Rand 5-blk distribution for a single fold (optional split)
  --merge            Stitch folds 0..4 and compute all registered & secondary statistics
  (default: run full sequential pipeline end-to-end)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy import sparse

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.metrics import (
    evaluate_predictions,
    holm_bonferroni,
    mean_orth_pearson_rows,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    summarize_metrics,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    build_feature_matrix,
    combine_kernels,
    compute_complex_component_ids,
    idf_cosine_kernel,
    krr_fit_predict,
    make_random_feature_partition,
    optimize_mkl_dm_orth,
    optimize_mkl_mse,
    predict_dm_orth,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import OWL_RO_5BLOCKS, OntologyCKG
from scripts.run_endpoint_audit import top_k_de_sign_acc
from scripts.run_orion_prospective import EXPERIMENTAL_5_FILES
from scripts.run_owl_dmorth_confirmatory import _build_idf_family
from scripts.run_presage_reweight_controls import PRESAGE_TIERS, TIER_NAMES
from scripts.run_r7_audits import mean_orth_pearson_rows_masked
from scripts.run_supplementary_controls import (
    KNOWLEDGE_35_FILES,
    cosine_kernel_dense,
    load_pickle_embedding,
)
from scripts.run_zo1_single_screen import (
    build_string_v12_cosine_kernel,
    load_string_v12_expdb,
    zo1_single_screen_fit_predict,
)

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = (
    "r_delta",
    "r_sys",
    "r_sys_orth",
    "r_sys_orth_offtarget",
    "r_sys20",
    "l2",
    "centroid_acc",
    "retrieval",
    "top20_mse",
    "top20_sign_acc",
)


def load_kolf_contract() -> Dict:
    return json.loads((PKG_DIR / "PROSPECTIVE_KOLF_CONTRACT.json").read_text())


def md5_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _decode_arr(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind in ("S", "O"):
        return np.array(
            [x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr],
            dtype=object,
        )
    return arr.astype(str)


def _read_h5_col(parent: h5py.Group, key: str) -> np.ndarray:
    obj = parent[key]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = _decode_arr(obj["categories"][:])
        codes = np.asarray(obj["codes"][:], dtype=np.int64)
        out = np.empty(len(codes), dtype=object)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        out[~valid] = ""
        return out
    if "__categories" in parent and key in parent["__categories"]:
        cats = _decode_arr(parent["__categories"][key][:])
        codes = np.asarray(obj[:], dtype=np.int64)
        out = np.empty(len(codes), dtype=object)
        valid = codes >= 0
        out[valid] = cats[codes[valid]]
        out[~valid] = ""
        return out
    return _decode_arr(obj[:])


def _resolve_var_symbols(f: h5py.File) -> Tuple[np.ndarray, int]:
    var_g = f["var"]
    idx_key = var_g.attrs.get("_index", "_index")
    if isinstance(idx_key, bytes):
        idx_key = idx_key.decode("utf-8")
    raw_idx = _read_h5_col(var_g, idx_key) if idx_key in var_g else _read_h5_col(var_g, list(var_g.keys())[0])
    n_ensg = sum(1 for x in raw_idx[: min(200, len(raw_idx))] if str(x).startswith("ENSG"))
    if n_ensg > min(100, len(raw_idx) // 2):
        for cand in ("gene_symbols", "gene_name", "feature_name", "symbol", "gene_symbol"):
            if cand in var_g:
                syms = _read_h5_col(var_g, cand)
                if len(syms) == len(raw_idx):
                    return syms, len(syms)
    return raw_idx, len(raw_idx)


def _iter_h5_rows(
    f: h5py.File,
    matrix_key: str,
    n_obs: int,
    n_var: int,
    chunk_size: int = 16384,
):
    """Yield (start, end, csr_matrix) row slices from an AnnData HDF5 matrix."""
    obj = f[matrix_key]
    if isinstance(obj, h5py.Dataset):
        for s in range(0, n_obs, chunk_size):
            e = min(n_obs, s + chunk_size)
            yield s, e, sparse.csr_matrix(np.asarray(obj[s:e], dtype=np.float64))
        return
    enc = obj.attrs.get("encoding-type", "")
    if isinstance(enc, bytes):
        enc = enc.decode("utf-8")
    indptr = obj["indptr"]
    indices = obj["indices"]
    data = obj["data"]
    if enc == "csr_matrix" or len(indptr) == n_obs + 1:
        ip = np.asarray(indptr[:], dtype=np.int64)
        for s in range(0, n_obs, chunk_size):
            e = min(n_obs, s + chunk_size)
            p0, p1 = int(ip[s]), int(ip[e])
            sub_ind = np.asarray(indices[p0:p1], dtype=np.int32)
            sub_dat = np.asarray(data[p0:p1], dtype=np.float64)
            sub_ip = ip[s : e + 1] - p0
            yield s, e, sparse.csr_matrix((sub_dat, sub_ind, sub_ip), shape=(e - s, n_var))
        return
    raise ValueError(f"Unsupported HDF5 matrix layout for {matrix_key}: enc={enc!r}, len(indptr)={len(indptr)}")


def _normalize_chunk_cp10k_log1p(mat: sparse.csr_matrix, do_log1p: bool) -> sparse.csr_matrix:
    if not do_log1p:
        return mat
    m = mat.tocsr(copy=True)
    m.data = np.maximum(m.data, 0.0)
    row_sums = np.asarray(m.sum(axis=1)).ravel()
    nz = row_sums > 0.0
    scale = np.zeros_like(row_sums)
    scale[nz] = 1e4 / row_sums[nz]
    row_idx = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    m.data *= scale[row_idx]
    np.log1p(m.data, out=m.data)
    return m


def preprocess_kolf_h5ad(
    h5ad_path: Path,
    cache_npz: Path,
    min_cells: int = 30,
    top_k: int = 1000,
    verify_md5: bool = True,
    expected_md5: Optional[str] = "28bcfff0679e7c6c35bdd584f3626362",
    chunk_size: int = 16384,
) -> Dict:
    """Stream KOLF_Strong_Perturbations.h5ad to a deterministic batch-aware pseudobulk NPZ."""
    t0 = time.time()
    h5ad_md5 = None
    if verify_md5:
        print(f"Verifying MD5 of {h5ad_path} ...", flush=True)
        h5ad_md5 = md5_file(h5ad_path)
        if expected_md5 and h5ad_md5 != expected_md5:
            raise ValueError(f"MD5 mismatch for {h5ad_path}: got {h5ad_md5}, expected {expected_md5}")
        print(f"  [MD5 OK] {h5ad_md5}", flush=True)

    with h5py.File(h5ad_path, "r") as f:
        obs_g = f["obs"]
        target_col = "gene_target" if "gene_target" in obs_g else ("gene" if "gene" in obs_g else "perturbation")
        targets = _read_h5_col(obs_g, target_col)
        n_obs = len(targets)
        var_syms, n_var = _resolve_var_symbols(f)

        if "perturbed" in obs_g:
            pert_flag = _read_h5_col(obs_g, "perturbed")
            ntc_mask = np.array([str(x).strip().lower() in ("false", "0") for x in pert_flag], dtype=bool)
        else:
            ntc_mask = np.array(
                [str(x).strip().upper() == "NTC" or "non-targeting" in str(x).strip().lower() for x in targets],
                dtype=bool,
            )
        # Also include any row explicitly labeled NTC in gene_target
        ntc_mask |= np.array(
            [str(x).strip().upper() == "NTC" or "non-targeting" in str(x).strip().lower() for x in targets],
            dtype=bool,
        )

        if "batch" in obs_g:
            batches = _read_h5_col(obs_g, "batch")
        elif "channel" in obs_g:
            ch = _read_h5_col(obs_g, "channel")
            batches = np.array([str(x).split("-")[0] for x in ch], dtype=object)
        else:
            batches = np.array(["global"] * n_obs, dtype=object)

        # Count cells per valid single-gene target
        counts_by_target: Dict[str, int] = defaultdict(int)
        for i in range(n_obs):
            if ntc_mask[i]:
                continue
            g = str(targets[i]).strip()
            if not g or g.lower() in ("nan", "none", "unassigned", "ntc") or "|" in g or "," in g:
                continue
            counts_by_target[g] += 1

        valid_targets = sorted(g for g, c in counts_by_target.items() if c >= min_cells)
        t2i = {g: i for i, g in enumerate(valid_targets)}
        cell_tidx = np.full(n_obs, -1, dtype=np.int32)
        for i in range(n_obs):
            if not ntc_mask[i]:
                g = str(targets[i]).strip()
                if g in t2i:
                    cell_tidx[i] = t2i[g]

        uniq_batches = sorted({str(b) for b in batches})
        b2i = {b: i for i, b in enumerate(uniq_batches)}
        cell_bidx = np.array([b2i[str(b)] for b in batches], dtype=np.int32)

        matrix_key = "layers/counts" if ("layers" in f and "counts" in f["layers"]) else "X"
        m_obj = f[matrix_key]
        m_enc = m_obj.attrs.get("encoding-type", "") if isinstance(m_obj, h5py.Group) else "dense"
        if isinstance(m_enc, bytes):
            m_enc = m_enc.decode("utf-8")
        is_csc = isinstance(m_obj, h5py.Group) and (
            m_enc == "csc_matrix" or (m_enc != "csr_matrix" and len(m_obj["indptr"]) == n_var + 1)
        )

        n_b = len(uniq_batches)
        if is_csc:
            ip = np.asarray(m_obj["indptr"][:], dtype=np.int64)
            indices_ds = m_obj["indices"]
            data_ds = m_obj["data"]
            nnz_total = int(ip[-1])
            peek_n = min(100000, nnz_total)
            peek_dat = np.asarray(data_ds[:peek_n], dtype=np.float64) if peek_n > 0 else np.zeros(0, dtype=np.float64)
            raw_max = float(peek_dat.max()) if len(peek_dat) > 0 else 0.0
            is_int_like = (
                len(peek_dat) > 0 and np.allclose(peek_dat[: min(1000, len(peek_dat))], np.round(peek_dat[: min(1000, len(peek_dat))]))
            )
            do_log1p = (raw_max > 50.0) or is_int_like
            print(
                f"  H5AD schema (CSC): n_obs={n_obs}, n_var={n_var}, nnz={nnz_total}, matrix={matrix_key}, "
                f"raw_max={raw_max:.1f}, do_log1p={do_log1p}, n_ntc={int(ntc_mask.sum())}, "
                f"n_targets(>={min_cells} cells)={len(valid_targets)}, n_batches={n_b}",
                flush=True,
            )
            ntc_cnt = int(ntc_mask.sum())
            if ntc_cnt == 0:
                raise ValueError("Zero NTC control cells found in H5AD")

            col_chunk = 2048
            scale = np.ones(n_obs, dtype=np.float64)
            if do_log1p:
                row_sums = np.zeros(n_obs, dtype=np.float64)
                for cs in range(0, n_var, col_chunk):
                    ce = min(n_var, cs + col_chunk)
                    p0, p1 = int(ip[cs]), int(ip[ce])
                    if p1 <= p0:
                        continue
                    r_ind = np.asarray(indices_ds[p0:p1], dtype=np.int32)
                    c_dat = np.maximum(np.asarray(data_ds[p0:p1], dtype=np.float64), 0.0)
                    np.add.at(row_sums, r_ind, c_dat)
                scale = np.zeros(n_obs, dtype=np.float64)
                nz = row_sums > 0.0
                scale[nz] = 1e4 / row_sums[nz]

            # Pass 1 (CSC): global NTC mean across all genes
            ntc_sum = np.zeros(n_var, dtype=np.float64)
            for cs in range(0, n_var, col_chunk):
                ce = min(n_var, cs + col_chunk)
                p0, p1 = int(ip[cs]), int(ip[ce])
                if p1 <= p0:
                    continue
                r_ind = np.asarray(indices_ds[p0:p1], dtype=np.int32)
                c_dat = np.asarray(data_ds[p0:p1], dtype=np.float64)
                col_ids = np.repeat(np.arange(ce - cs, dtype=np.int32), np.diff(ip[cs : ce + 1]))
                m = ntc_mask[r_ind]
                if not m.any():
                    continue
                v = c_dat[m]
                if do_log1p:
                    v = np.log1p(np.maximum(v, 0.0) * scale[r_ind[m]])
                ntc_sum[cs:ce] = np.bincount(col_ids[m], weights=v, minlength=ce - cs)
            ntc_mean_all = ntc_sum / float(ntc_cnt)

            best_col_for_sym: Dict[str, Tuple[float, int]] = {}
            for j, sym in enumerate(var_syms):
                sg = str(sym).strip()
                if not sg or sg.lower() in ("nan", "none"):
                    continue
                v = float(ntc_mean_all[j])
                prev = best_col_for_sym.get(sg)
                if prev is None or v > prev[0]:
                    best_col_for_sym[sg] = (v, j)
            ranked = sorted(best_col_for_sym.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
            top_idx = np.array([kv[1][1] for kv in ranked], dtype=np.int64)
            readout_top = [kv[0] for kv in ranked]
            ctrl_mean_top = ntc_mean_all[top_idx].astype(np.float64)
            k_eff = len(top_idx)

            # Pass 2 (CSC): read ONLY the top-K selected columns for exact batch-aware pseudobulk
            ntc_b_cnt = np.bincount(cell_bidx[ntc_mask], minlength=n_b).astype(np.int64)
            ntc_b_sum = np.zeros((n_b, k_eff), dtype=np.float64)
            pert_sum = np.zeros((len(valid_targets), k_eff), dtype=np.float64)
            for k, j in enumerate(top_idx):
                p0, p1 = int(ip[j]), int(ip[j + 1])
                if p1 <= p0:
                    continue
                r_ind = np.asarray(indices_ds[p0:p1], dtype=np.int32)
                v = np.asarray(data_ds[p0:p1], dtype=np.float64)
                if do_log1p:
                    v = np.log1p(np.maximum(v, 0.0) * scale[r_ind])
                m_n = ntc_mask[r_ind]
                if m_n.any():
                    ntc_b_sum[:, k] = np.bincount(cell_bidx[r_ind[m_n]], weights=v[m_n], minlength=n_b)
                ti_r = cell_tidx[r_ind]
                m_p = ti_r >= 0
                if m_p.any():
                    pert_sum[:, k] = np.bincount(ti_r[m_p], weights=v[m_p], minlength=len(valid_targets))

            ntc_b_mean = np.zeros((n_b, k_eff), dtype=np.float64)
            n_batches_used_local = 0
            for bi in range(n_b):
                if ntc_b_cnt[bi] >= 10:
                    ntc_b_mean[bi] = ntc_b_sum[bi] / float(ntc_b_cnt[bi])
                    n_batches_used_local += 1
                else:
                    ntc_b_mean[bi] = ctrl_mean_top

            pert_cell_mask = cell_tidx >= 0
            C_tb = np.zeros((len(valid_targets), n_b), dtype=np.float64)
            np.add.at(C_tb, (cell_tidx[pert_cell_mask], cell_bidx[pert_cell_mask]), 1.0)
            n_cells_per_pert = C_tb.sum(axis=1).astype(np.int64)
            D_top = (pert_sum - C_tb @ ntc_b_mean) / np.maximum(n_cells_per_pert[:, None], 1).astype(np.float64)
        else:
            # Peek first chunk to decide CP10K + log1p normalization
            first_chunk = next(_iter_h5_rows(f, matrix_key, n_obs, n_var, chunk_size=min(chunk_size, n_obs)))[2]
            raw_max = float(first_chunk.data.max()) if first_chunk.nnz > 0 else 0.0
            is_int_like = (
                first_chunk.nnz > 0 and np.allclose(first_chunk.data[: min(1000, first_chunk.nnz)], np.round(first_chunk.data[: min(1000, first_chunk.nnz)]))
            )
            do_log1p = (raw_max > 50.0) or is_int_like
            print(
                f"  H5AD schema (CSR): n_obs={n_obs}, n_var={n_var}, matrix={matrix_key}, raw_max={raw_max:.1f}, "
                f"do_log1p={do_log1p}, n_ntc={int(ntc_mask.sum())}, n_targets(>={min_cells} cells)={len(valid_targets)}, "
                f"n_batches={n_b}",
                flush=True,
            )

            # Pass 1: global NTC mean across all genes to pick top-K control-expressed unique symbols
            ntc_sum = np.zeros(n_var, dtype=np.float64)
            ntc_cnt = 0
            for s, e, csr in _iter_h5_rows(f, matrix_key, n_obs, n_var, chunk_size=chunk_size):
                m_ntc = ntc_mask[s:e]
                if not m_ntc.any():
                    continue
                sub = _normalize_chunk_cp10k_log1p(csr[m_ntc], do_log1p)
                ntc_sum += np.asarray(sub.sum(axis=0)).ravel()
                ntc_cnt += int(m_ntc.sum())
            if ntc_cnt == 0:
                raise ValueError("Zero NTC control cells found in H5AD")
            ntc_mean_all = ntc_sum / float(ntc_cnt)

            # Deduplicate gene symbols keeping highest NTC expression
            best_col_for_sym: Dict[str, Tuple[float, int]] = {}
            for j, sym in enumerate(var_syms):
                sg = str(sym).strip()
                if not sg or sg.lower() in ("nan", "none"):
                    continue
                v = float(ntc_mean_all[j])
                prev = best_col_for_sym.get(sg)
                if prev is None or v > prev[0]:
                    best_col_for_sym[sg] = (v, j)
            ranked = sorted(best_col_for_sym.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
            top_idx = np.array([kv[1][1] for kv in ranked], dtype=np.int64)
            readout_top = [kv[0] for kv in ranked]
            ctrl_mean_top = ntc_mean_all[top_idx].astype(np.float64)
            k_eff = len(top_idx)

            # Pass 2: batch-aware sums on top-K readout columns
            ntc_b_sum = np.zeros((n_b, k_eff), dtype=np.float64)
            ntc_b_cnt = np.zeros(n_b, dtype=np.int64)
            tb_sum: Dict[Tuple[int, int], np.ndarray] = {}
            tb_cnt: Dict[Tuple[int, int], int] = defaultdict(int)

            for s, e, csr in _iter_h5_rows(f, matrix_key, n_obs, n_var, chunk_size=chunk_size):
                keep = ntc_mask[s:e] | (cell_tidx[s:e] >= 0)
                if not keep.any():
                    continue
                sub_norm = _normalize_chunk_cp10k_log1p(csr[keep], do_log1p)
                sub_top = sub_norm[:, top_idx].toarray()
                loc_ntc = ntc_mask[s:e][keep]
                loc_t = cell_tidx[s:e][keep]
                loc_b = cell_bidx[s:e][keep]

                if loc_ntc.any():
                    for bi in np.unique(loc_b[loc_ntc]):
                        bm = loc_ntc & (loc_b == bi)
                        ntc_b_sum[bi] += sub_top[bm].sum(axis=0)
                        ntc_b_cnt[bi] += int(bm.sum())

                pert_rows = np.where(loc_t >= 0)[0]
                if len(pert_rows) > 0:
                    pairs = np.stack([loc_t[pert_rows], loc_b[pert_rows]], axis=1)
                    uniq_p, inv = np.unique(pairs, axis=0, return_inverse=True)
                    for pi, (ti, bi) in enumerate(uniq_p):
                        rm = pert_rows[inv == pi]
                        key_tb = (int(ti), int(bi))
                        if key_tb not in tb_sum:
                            tb_sum[key_tb] = sub_top[rm].sum(axis=0)
                        else:
                            tb_sum[key_tb] += sub_top[rm].sum(axis=0)
                        tb_cnt[key_tb] += int(len(rm))

            # Batch NTC means (fallback global NTC if < 10 NTC cells in a batch)
            ntc_b_mean = np.zeros((n_b, k_eff), dtype=np.float64)
            n_batches_used_local = 0
            for bi in range(n_b):
                if ntc_b_cnt[bi] >= 10:
                    ntc_b_mean[bi] = ntc_b_sum[bi] / float(ntc_b_cnt[bi])
                    n_batches_used_local += 1
                else:
                    ntc_b_mean[bi] = ctrl_mean_top

            D_top = np.zeros((len(valid_targets), k_eff), dtype=np.float64)
            n_cells_per_pert = np.zeros(len(valid_targets), dtype=np.int64)
            for (ti, bi), svec in tb_sum.items():
                cnt = tb_cnt[(ti, bi)]
                D_top[ti] += svec - float(cnt) * ntc_b_mean[bi]
                n_cells_per_pert[ti] += cnt
            D_top /= np.maximum(n_cells_per_pert[:, None], 1).astype(np.float64)

    meta = {
        "h5ad_path": str(h5ad_path.name),
        "h5ad_md5": h5ad_md5,
        "matrix_key": matrix_key,
        "do_cp10k_log1p": bool(do_log1p),
        "n_obs_total": int(n_obs),
        "n_var_total": int(n_var),
        "n_ntc_cells": int(ntc_cnt),
        "n_targets": len(valid_targets),
        "top_k": int(k_eff),
        "n_batches": int(n_b),
        "n_batches_local_ntc": int(n_batches_used_local),
        "min_cells": int(min_cells),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        pert_genes=np.array(valid_targets, dtype=object),
        readout_top=np.array(readout_top, dtype=object),
        D_top=D_top.astype(np.float64),
        ctrl_mean_top=ctrl_mean_top.astype(np.float64),
        n_cells_per_pert=n_cells_per_pert,
        meta_json=np.array(json.dumps(meta), dtype=object),
    )
    print(f"Saved KOLF pseudobulk cache {cache_npz}: n_targets={len(valid_targets)}, top_k={k_eff} ({time.time()-t0:.1f}s)", flush=True)
    return meta


def _compute_per_complex_recovery(
    genes: List[str],
    metrics_by_m: Dict[str, Dict[str, np.ndarray]],
    cpx_members: Dict[str, set],
    min_subunits: int = 5,
) -> Dict:
    g_to_rows: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(genes):
        g_to_rows[g].append(i)
    base_m = "KRR_PRESAGE_F40_TierMKL_selfDO"
    cpx_m = "KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO"
    orth_m = "KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO"
    if base_m not in metrics_by_m or orth_m not in metrics_by_m:
        return {}
    rows = []
    for cid, members in sorted(cpx_members.items()):
        tested = sorted(g for g in members if g in g_to_rows)
        if len(tested) < min_subunits:
            continue
        ridx = np.array([r for g in tested for r in g_to_rows[g]], dtype=np.int64)
        b_o = float(metrics_by_m[base_m]["r_sys_orth"][ridx].mean())
        o_o = float(metrics_by_m[orth_m]["r_sys_orth"][ridx].mean())
        rec = {
            "complex_id": cid,
            "n_subunits_tested": len(tested),
            "tier_orth": b_o,
            "tier_owlorth_orth": o_o,
            "delta_tier_owlorth_vs_tier": o_o - b_o,
            "tier_retr": float(metrics_by_m[base_m]["retrieval"][ridx].mean()),
            "tier_owlorth_retr": float(metrics_by_m[orth_m]["retrieval"][ridx].mean()),
            "tier_sign": float(metrics_by_m[base_m]["top20_sign_acc"][ridx].mean()),
            "tier_owlorth_sign": float(metrics_by_m[orth_m]["top20_sign_acc"][ridx].mean()),
        }
        if cpx_m in metrics_by_m:
            c_o = float(metrics_by_m[cpx_m]["r_sys_orth"][ridx].mean())
            rec["tier_cpxidf_orth"] = c_o
            rec["delta_tier_cpxidf_vs_tier"] = c_o - b_o
        rows.append(rec)
    rows.sort(key=lambda r: r["delta_tier_owlorth_vs_tier"], reverse=True)
    n_cpx = len(rows)
    return {
        "min_tested_subunits": min_subunits,
        "n_complexes": n_cpx,
        "n_improved_tier_owlorth": sum(1 for r in rows if r["delta_tier_owlorth_vs_tier"] > 0),
        "median_delta_tier_owlorth": float(np.median([r["delta_tier_owlorth_vs_tier"] for r in rows])) if n_cpx else 0.0,
        "n_improved_tier_cpxidf": sum(1 for r in rows if r.get("delta_tier_cpxidf_vs_tier", 0.0) > 0),
        "median_delta_tier_cpxidf": float(np.median([r["delta_tier_cpxidf_vs_tier"] for r in rows if "delta_tier_cpxidf_vs_tier" in r])) if n_cpx else 0.0,
        "top15": rows[:15],
        "bottom5": rows[-5:] if len(rows) >= 5 else rows,
    }


def run_kolf_evaluation(
    cache_npz: Path,
    out_dir: Path = OUT_DIR,
    only_fold: Optional[int] = None,
    merge_only: bool = False,
    n_rand5_seeds: int = 20,
    string_info: Optional[Path] = None,
    string_links: Optional[Path] = None,
    ckg_override: Optional[OntologyCKG] = None,
    ckg_asserted_override: Optional[OntologyCKG] = None,
    presage_kernels_override: Optional[Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]] = None,
    string_adj_override: Optional[Dict[str, List[Tuple[str, float]]]] = None,
) -> Dict:
    """Execute the frozen 5-fold KOLF2.1J prospective contract."""
    t0 = time.time()
    contract = load_kolf_contract()
    zc = np.load(cache_npz, allow_pickle=True)
    pert_genes = [str(g) for g in zc["pert_genes"].tolist()]
    readout_top = [str(g) for g in zc["readout_top"].tolist()]
    D_top = zc["D_top"].astype(np.float64)
    prep_meta = json.loads(str(zc["meta_json"].item())) if "meta_json" in zc.files else {}
    r2i = {g: j for j, g in enumerate(readout_top)}

    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    ckg = ckg_override or OntologyCKG.load(
        PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True
    )
    go_basic_2023 = PATHS.go_plus_2023.parent / "go-basic-2023-11-15.json"
    ckg_asrt = ckg_asserted_override
    if ckg_asrt is None and go_basic_2023.exists():
        ckg_asrt = OntologyCKG.load(
            go_basic_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=False
        )

    cv_seed = int(contract["cv_and_inference"]["outer_cv_seed"])
    rng = np.random.default_rng(cv_seed)
    perm = rng.permutation(len(pert_genes))
    fold_bins = [np.sort(c) for c in np.array_split(perm, 5)]
    u2i = {g: i for i, g in enumerate(pert_genes)}
    fold_specs = []
    for fi in range(5):
        te_i = fold_bins[fi]
        tr_i = np.setdiff1d(np.arange(len(pert_genes)), te_i)
        fold_specs.append({
            "fold_i": fi,
            "train_genes": [pert_genes[i] for i in tr_i],
            "eval_genes": [pert_genes[i] for i in te_i],
            "D_train_top": D_top[tr_i],
            "D_eval_top": D_top[te_i],
            "inner_seed": cv_seed + fi,
        })

    cache_dir = out_dir / "kolf_prospective_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    RAND5_BLOCKS = [f"rand_grp_{b}" for b in range(5)]

    v_metrics: Dict[str, Dict[str, List[np.ndarray]]] = {}
    v_preds: Dict[str, List[np.ndarray]] = {}
    v_meta: Dict[str, List[dict]] = {}
    rand5_seed_metrics: Dict[int, Dict[str, List[np.ndarray]]] = {}
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    in_cp_all: List[bool] = []
    no_cpx_all: List[bool] = []
    self_col_all: List[int] = []
    obs_all: List[np.ndarray] = []
    mu_all: List[np.ndarray] = []

    if merge_only:
        for fi in range(5):
            fp = cache_dir / f"fold_{fi}.npz"
            mp = cache_dir / f"fold_{fi}_meta.json"
            if not fp.exists():
                raise FileNotFoundError(f"Missing fold cache {fp}")
            zf = np.load(fp, allow_pickle=True)
            jm = json.loads(mp.read_text())
            eval_genes_all.extend([str(g) for g in zf["genes"]])
            fold_ids_all.extend(zf["fold_ids"].astype(int).tolist())
            in_cp_all.extend(zf["in_cp_mask"].astype(bool).tolist())
            no_cpx_all.extend(zf["no_cpx_mask"].astype(bool).tolist())
            self_col_all.extend(zf["self_col_idx"].astype(int).tolist())
            obs_all.append(zf["obs_delta"])
            mu_all.append(zf["train_mean_delta"])
            for v, mlist in jm["models"].items():
                v_metrics.setdefault(v, {mk: [] for mk in METRIC_KEYS})
                for mk in METRIC_KEYS:
                    v_metrics[v][mk].append(zf[f"{v}__{mk}"])
                v_preds.setdefault(v, []).append(zf[f"pred__{v}"])
                v_meta.setdefault(v, []).extend(mlist)
            for s_str in jm.get("rand5_seeds", []):
                sd = int(s_str)
                rand5_seed_metrics.setdefault(sd, {mk: [] for mk in ("r_sys_orth", "retrieval", "top20_mse")})
                for mk in ("r_sys_orth", "retrieval", "top20_mse"):
                    rand5_seed_metrics[sd][mk].append(zf[f"rand5_s{sd}__{mk}"])
        run_specs = []
    else:
        # Prepare universe feature blocks & external kernels once
        blks_owl = ckg.extract_owl_ro_blocks(pert_genes)
        blks_v1 = ckg.extract_ckg_v1_blocks(pert_genes)
        owl_block_sizes = [
            len({k for g in pert_genes for k in blks_owl[b].get(g, ())}) for b in OWL_RO_5BLOCKS
        ]
        # Primary Rand 5-blk seed=20261213 (matches all other screens)
        rand_primary = make_random_feature_partition(
            pert_genes,
            blks_owl["flat_owl_ro_concat"],
            n_groups=5,
            seed=20261213,
            block_sizes=owl_block_sizes,
        )
        blks_u = {
            **blks_owl,
            **rand_primary,
            "flat_non_cpx_goplus": blks_v1["flat_non_cpx_goplus"],
            "untyped_go": blks_v1["untyped_go"],
        }
        del blks_v1, rand_primary

        blks_asrt_u = ckg_asrt.extract_owl_ro_blocks(pert_genes) if ckg_asrt is not None else None

        # Precompute STRING v12 graph & kernel
        s_info = string_info or (PATHS.data_root / "string_v12" / "9606.protein.info.v12.0.txt.gz")
        s_links = string_links or (PATHS.data_root / "string_v12" / "9606.protein.links.detailed.v12.0.txt.gz")
        has_string = string_adj_override is not None or (s_info.exists() and s_links.exists())
        adj_str = string_adj_override if string_adj_override is not None else (
            load_string_v12_expdb(s_info, s_links, set(pert_genes), min_score=0.7) if has_string else None
        )
        K_str_u = build_string_v12_cosine_kernel(pert_genes, adj_str, top_m=32) if adj_str is not None else None

        # Precompute PRESAGE kernels (K35, F40, 6 Tiers) in a single pass over the 40 embeddings
        has_presage = False
        K_tiers_u: Dict[str, np.ndarray] = {}
        K_k35_u: Optional[np.ndarray] = None
        K_f40_u: Optional[np.ndarray] = None
        if presage_kernels_override is not None:
            K_tiers_u, K_k35_u, K_f40_u = presage_kernels_override
            has_presage = True
        else:
            try:
                all_p_files = list(dict.fromkeys(list(KNOWLEDGE_35_FILES) + list(EXPERIMENTAL_5_FILES)))
                src_K: Dict[str, np.ndarray] = {}
                for rel in all_p_files:
                    M = load_pickle_embedding(rel, pert_genes)
                    if M is not None:
                        src_K[rel] = cosine_kernel_dense(M)
                if not src_K:
                    raise RuntimeError("No PRESAGE embeddings loaded from cache!")
                for tname in TIER_NAMES:
                    mats = [src_K[fn] for fn in PRESAGE_TIERS[tname] if fn in src_K]
                    K_tiers_u[tname] = (
                        sum(mats) / float(len(mats)) if mats else np.zeros((len(pert_genes), len(pert_genes)))
                    )
                k35_mats = [src_K[fn] for fn in KNOWLEDGE_35_FILES if fn in src_K]
                f40_mats = [src_K[fn] for fn in all_p_files if fn in src_K]
                K_k35_u = sum(k35_mats) / float(len(k35_mats))
                K_f40_u = sum(f40_mats) / float(len(f40_mats))
                del src_K
                gc.collect()
                has_presage = True
            except Exception as exc:
                print(f"  [WARN] PRESAGE unavailable: {exc}", flush=True)

        run_specs = [fs for fs in fold_specs if only_fold is None or fs["fold_i"] == only_fold]

    block_list = list(OWL_RO_5BLOCKS) + RAND5_BLOCKS + ["flat_owl_ro_concat", "flat_non_cpx_goplus", "untyped_go"]

    for fs in run_specs:
        t_f = time.time()
        fi = fs["fold_i"]
        tr_g = fs["train_genes"]
        ev_g = fs["eval_genes"]
        all_g = tr_g + ev_g
        idx_u = np.array([u2i[g] for g in all_g], dtype=np.int64)
        n_tr = len(tr_g)
        Y_tr = fs["D_train_top"]
        Y_ev = fs["D_eval_top"]
        tr_mean = Y_tr.mean(axis=0)
        mu_mat = np.broadcast_to(tr_mean[None, :], Y_ev.shape).astype(np.float64)
        self_col = np.array([r2i.get(g, -1) for g in ev_g], dtype=np.int32)

        obs_all.append(Y_ev.astype(np.float16))
        mu_all.append(mu_mat.astype(np.float32))
        eval_genes_all.extend(ev_g)
        fold_ids_all.extend([fi] * len(ev_g))
        self_col_all.extend(self_col.tolist())
        tr_set = set(tr_g)
        for g in ev_g:
            in_cp_all.append(bool(ckg.gene_complexes.get(g)))
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)

        # Frozen strided 3-fold inner CV (seed = 20261215 + fold_i)
        irng = np.random.default_rng(fs["inner_seed"])
        iperm = irng.permutation(n_tr)
        inner_splits = [
            (np.concatenate([iperm[j::3] for j in range(3) if j != k]), iperm[k::3])
            for k in range(3)
        ]

        def with_do(p: np.ndarray) -> np.ndarray:
            return apply_self_knockdown_intervention(p, ev_g, readout_top, tr_g, Y_tr)

        def record(name: str, pred: np.ndarray, meta: dict) -> None:
            m = evaluate_predictions(pred, Y_ev, tr_mean)
            m["r_sys_orth"] = mean_orth_pearson_rows(pred, Y_ev, tr_mean)
            m["r_sys_orth_offtarget"] = mean_orth_pearson_rows_masked(pred, Y_ev, mu_mat, self_col)
            m["top20_sign_acc"] = top_k_de_sign_acc(pred, Y_ev, k=20)
            v_metrics.setdefault(name, {mk: [] for mk in METRIC_KEYS})
            for mk in METRIC_KEYS:
                v_metrics[name][mk].append(m[mk])
            v_preds.setdefault(name, []).append(pred.astype(np.float16))
            v_meta.setdefault(name, []).append(meta)

        # 0. Null baselines
        record("train_mean", mu_mat.copy(), {"fold": fi})
        record("no_change", np.zeros_like(Y_ev), {"fold": fi})
        record("train_mean_selfDO", with_do(mu_mat.copy()), {"fold": fi})

        # 1. Ontology IDF kernels
        blks_g = {b: {g: blks_u[b][g] for g in all_g} for b in block_list}
        K_full, fold_Ks = _build_idf_family(all_g, n_tr, blks_g, block_list, inner_splits)

        # Untyped GO KRR
        a_ug = select_single_alpha_mse(inner_splits, fold_Ks, Y_tr, "untyped_go")
        p_ug = krr_fit_predict(K_full["untyped_go"][:n_tr, :n_tr], K_full["untyped_go"][n_tr:, :n_tr], Y_tr, a_ug)
        record("untyped_go_krr_selfDO", with_do(p_ug), {"fold": fi, "alpha": a_ug})

        # 2-block IDF (Complex Portal | flat non-complex GO-Plus)
        w_2b, a_2b = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, ["complex", "flat_non_cpx_goplus"])
        K_2b = combine_kernels(K_full, w_2b)
        p_2b = krr_fit_predict(K_2b[:n_tr, :n_tr], K_2b[n_tr:, :n_tr], Y_tr, a_2b)
        record("cpx_vs_rest_2block_idf_selfDO", with_do(p_2b), {"fold": fi, "w": w_2b, "alpha": a_2b})
        del K_2b

        # Flat OWL-RO concat (MSE)
        a_fl = select_single_alpha_mse(inner_splits, fold_Ks, Y_tr, "flat_owl_ro_concat")
        p_fl = krr_fit_predict(
            K_full["flat_owl_ro_concat"][:n_tr, :n_tr], K_full["flat_owl_ro_concat"][n_tr:, :n_tr], Y_tr, a_fl
        )
        record("flat_owl_ro_concat_mse_selfDO", with_do(p_fl), {"fold": fi, "alpha": a_fl})

        # OWL-RO Eq-norm (MSE)
        w_eq = {b: 1.0 for b in OWL_RO_5BLOCKS}
        K_eq = combine_kernels(K_full, w_eq)
        eq_folds = []
        for k_i, (itr, iva) in enumerate(inner_splits):
            K_tr_eq = sum(fold_Ks[k_i][b][0] for b in OWL_RO_5BLOCKS) / float(len(OWL_RO_5BLOCKS))
            K_va_eq = sum(fold_Ks[k_i][b][1] for b in OWL_RO_5BLOCKS) / float(len(OWL_RO_5BLOCKS))
            eq_folds.append({"eq": (K_tr_eq, K_va_eq, np.ones(len(itr)), np.ones(len(iva)))})
        a_eq = select_single_alpha_mse(inner_splits, eq_folds, Y_tr, "eq")
        p_eq = krr_fit_predict(K_eq[:n_tr, :n_tr], K_eq[n_tr:, :n_tr], Y_tr, a_eq)
        record("owl_ro_5blk_eqnorm_mse_selfDO", with_do(p_eq), {"fold": fi, "w": w_eq, "alpha": a_eq})
        del K_eq, eq_folds

        # Primary Rand 5-blk (MSE, seed=20261213)
        w_r5, a_r5 = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, RAND5_BLOCKS)
        K_r5 = combine_kernels(K_full, w_r5)
        p_r5 = krr_fit_predict(K_r5[:n_tr, :n_tr], K_r5[n_tr:, :n_tr], Y_tr, a_r5)
        record("rand_5blk_owl_mse_selfDO", with_do(p_r5), {"fold": fi, "w": w_r5, "alpha": a_r5})
        del K_r5

        # OWL-RO 5-block (MSE) + OWL-Orth (p=0 and full DM-OrthMKL)
        w_om, a_om = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, list(OWL_RO_5BLOCKS))
        K_om = combine_kernels(K_full, w_om)
        p_om = krr_fit_predict(K_om[:n_tr, :n_tr], K_om[n_tr:, :n_tr], Y_tr, a_om)
        record("owl_ro_5blk_mse_selfDO", with_do(p_om), {"fold": fi, "w": w_om, "alpha": a_om})
        del K_om

        fit_p0 = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, list(OWL_RO_5BLOCKS), powers=(0.0,), fit_mse_alpha=False)
        p_p0 = predict_dm_orth(K_full, n_tr, Y_tr, fit_p0, pred_mse_base=p_om)
        record("owl_ro_5blk_dmorth_p0_selfDO", with_do(p_p0), {"fold": fi, **fit_p0})

        fit_od = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, list(OWL_RO_5BLOCKS), fit_mse_alpha=False)
        p_od = predict_dm_orth(K_full, n_tr, Y_tr, fit_od, pred_mse_base=p_om)
        record("owl_ro_5blk_dmorth_selfDO", with_do(p_od), {"fold": fi, **fit_od})

        # Asserted-only go-basic 5-block (MSE)
        if blks_asrt_u is not None:
            blks_ag = {b: {g: blks_asrt_u[b][g] for g in all_g} for b in OWL_RO_5BLOCKS}
            K_af, f_aK = _build_idf_family(all_g, n_tr, blks_ag, list(OWL_RO_5BLOCKS), inner_splits)
            w_ab, a_ab = optimize_mkl_mse(inner_splits, f_aK, Y_tr, list(OWL_RO_5BLOCKS))
            K_ab = combine_kernels(K_af, w_ab)
            p_ab = krr_fit_predict(K_ab[:n_tr, :n_tr], K_ab[n_tr:, :n_tr], Y_tr, a_ab)
            record("asserted_go_basic_5blk_mse_selfDO", with_do(p_ab), {"fold": fi, "w": w_ab, "alpha": a_ab})
            del K_af, f_aK, K_ab

        # 2. STRING v12 KRR & Reimplemented Zo-1 arm
        if adj_str is not None and K_str_u is not None:
            p_zo1, _, cov_ev = zo1_single_screen_fit_predict(tr_g, ev_g, Y_tr, adj_str)
            record("zo1_string_v12_op_selfDO", with_do(p_zo1), {"fold": fi, "cov": cov_ev})
            K_sf = K_str_u[np.ix_(idx_u, idx_u)]
            fk_s = [
                {"s": (K_sf[np.ix_(itr, itr)], K_sf[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
                for itr, iva in inner_splits
            ]
            a_s = select_single_alpha_mse(inner_splits, fk_s, Y_tr, "s")
            p_sk = krr_fit_predict(K_sf[:n_tr, :n_tr], K_sf[n_tr:, :n_tr], Y_tr, a_s)
            record("string_v12_expdb_krr_selfDO", with_do(p_sk), {"fold": fi, "alpha": a_s})
            del K_sf, fk_s

        # 3. PRESAGE K35, F40, Tier-MKL, Tier+CpxIDF, Tier+OWL-RO, Tier+OWL-Orth (p=0 & full)
        if has_presage and K_k35_u is not None and K_f40_u is not None:
            for nm_p, K_u_p in (("KRR_PRESAGE_Knowledge_35_selfDO", K_k35_u), ("KRR_PRESAGE_Full_40_selfDO", K_f40_u)):
                K_pf = K_u_p[np.ix_(idx_u, idx_u)]
                fk_p = [
                    {"p": (K_pf[np.ix_(itr, itr)], K_pf[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))}
                    for itr, iva in inner_splits
                ]
                a_p = select_single_alpha_mse(inner_splits, fk_p, Y_tr, "p")
                p_p = krr_fit_predict(K_pf[:n_tr, :n_tr], K_pf[n_tr:, :n_tr], Y_tr, a_p)
                record(nm_p, with_do(p_p), {"fold": fi, "alpha": a_p})
                del K_pf, fk_p

            K_full_t: Dict[str, np.ndarray] = {t: K_tiers_u[t][np.ix_(idx_u, idx_u)] for t in TIER_NAMES}
            K_full_t["complex_idf"] = K_full["complex"]
            K_full_t["owl_cpx_br"] = K_full["owl_go_cpx_bridged"]
            tier_folds = []
            for k_i, (itr, iva) in enumerate(inner_splits):
                ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
                fk = {t: (K_full_t[t][np.ix_(itr, itr)], K_full_t[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
                fk["complex_idf"] = fold_Ks[k_i]["complex"]
                fk["owl_cpx_br"] = fold_Ks[k_i]["owl_go_cpx_bridged"]
                tier_folds.append(fk)

            w_tm, a_tm = optimize_mkl_mse(inner_splits, tier_folds, Y_tr, list(TIER_NAMES))
            K_tm = combine_kernels(K_full_t, w_tm)
            p_tm = krr_fit_predict(K_tm[:n_tr, :n_tr], K_tm[n_tr:, :n_tr], Y_tr, a_tm)
            record("KRR_PRESAGE_F40_TierMKL_selfDO", with_do(p_tm), {"fold": fi, "w": w_tm, "alpha": a_tm})
            del K_tm

            w_tc, a_tc = optimize_mkl_mse(inner_splits, tier_folds, Y_tr, list(TIER_NAMES) + ["complex_idf"])
            K_tc = combine_kernels(K_full_t, w_tc)
            p_tc = krr_fit_predict(K_tc[:n_tr, :n_tr], K_tc[n_tr:, :n_tr], Y_tr, a_tc)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxIDF_selfDO", with_do(p_tc), {"fold": fi, "w": w_tc, "alpha": a_tc})
            del K_tc

            w_tco, a_tco = optimize_mkl_mse(inner_splits, tier_folds, Y_tr, list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"])
            K_tco = combine_kernels(K_full_t, w_tco)
            p_tco = krr_fit_predict(K_tco[:n_tr, :n_tr], K_tco[n_tr:, :n_tr], Y_tr, a_tco)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_MSE_selfDO", with_do(p_tco), {"fold": fi, "w": w_tco, "alpha": a_tco})
            del K_tco

            fit_tp0 = optimize_mkl_dm_orth(
                inner_splits,
                tier_folds,
                Y_tr,
                list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"],
                init_block=TIER_NAMES[0],
                powers=(0.0,),
                fit_mse_alpha=False,
            )
            p_tp0 = predict_dm_orth(K_full_t, n_tr, Y_tr, fit_tp0, pred_mse_base=p_tco)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_p0_selfDO", with_do(p_tp0), {"fold": fi, **fit_tp0})

            fit_to = optimize_mkl_dm_orth(
                inner_splits,
                tier_folds,
                Y_tr,
                list(TIER_NAMES) + ["complex_idf", "owl_cpx_br"],
                init_block=TIER_NAMES[0],
                fit_mse_alpha=False,
            )
            p_to = predict_dm_orth(K_full_t, n_tr, Y_tr, fit_to, pred_mse_base=p_tco)
            record("KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO", with_do(p_to), {"fold": fi, **fit_to})
            del K_full_t, tier_folds

        del K_full, fold_Ks
        gc.collect()

        # 4. 20-seed Rand 5-blk distribution (seeds 20261213 .. 20261213 + n_rand5_seeds - 1)
        for s_off in range(n_rand5_seeds):
            sd = 20261213 + s_off
            if s_off == 0:
                rand5_seed_metrics.setdefault(sd, {mk: [] for mk in ("r_sys_orth", "retrieval", "top20_mse")})
                for mk in ("r_sys_orth", "retrieval", "top20_mse"):
                    rand5_seed_metrics[sd][mk].append(v_metrics["rand_5blk_owl_mse_selfDO"][mk][-1])
                continue
            rp_s = make_random_feature_partition(
                pert_genes,
                blks_u["flat_owl_ro_concat"],
                n_groups=5,
                seed=sd,
                block_sizes=owl_block_sizes,
            )
            blks_rs = {r_name: {g: rp_s[r_name][g] for g in all_g} for r_name in RAND5_BLOCKS}
            K_rs, f_rs = _build_idf_family(all_g, n_tr, blks_rs, RAND5_BLOCKS, inner_splits)
            w_rs, a_rs = optimize_mkl_mse(inner_splits, f_rs, Y_tr, RAND5_BLOCKS)
            K_comb_s = combine_kernels(K_rs, w_rs)
            p_rs = with_do(krr_fit_predict(K_comb_s[:n_tr, :n_tr], K_comb_s[n_tr:, :n_tr], Y_tr, a_rs))
            ms = evaluate_predictions(p_rs, Y_ev, tr_mean)
            ms["r_sys_orth"] = mean_orth_pearson_rows(p_rs, Y_ev, tr_mean)
            rand5_seed_metrics.setdefault(sd, {mk: [] for mk in ("r_sys_orth", "retrieval", "top20_mse")})
            for mk in ("r_sys_orth", "retrieval", "top20_mse"):
                rand5_seed_metrics[sd][mk].append(ms[mk])
            del K_rs, f_rs, K_comb_s
        gc.collect()
        print(
            f"  [KOLF fold {fi}] done ({time.time()-t_f:.1f}s) | "
            f"OWL-RO={v_metrics['owl_ro_5blk_mse_selfDO']['r_sys_orth'][-1].mean():.4f} | "
            f"Tier+OWL-Orth={v_metrics.get('KRR_PRESAGE_F40_TierMKL_plus_CpxOWL_DMOrth_selfDO', {}).get('r_sys_orth', [np.zeros(1)])[-1].mean():.4f}",
            flush=True,
        )

    if only_fold is not None and not merge_only:
        fold_payload: Dict[str, np.ndarray] = {
            "genes": np.array(eval_genes_all, dtype=object),
            "fold_ids": np.array(fold_ids_all, dtype=np.int32),
            "in_cp_mask": np.array(in_cp_all, dtype=bool),
            "no_cpx_mask": np.array(no_cpx_all, dtype=bool),
            "self_col_idx": np.array(self_col_all, dtype=np.int32),
            "obs_delta": np.vstack(obs_all),
            "train_mean_delta": np.vstack(mu_all),
        }
        for v, md in v_metrics.items():
            for mk in METRIC_KEYS:
                fold_payload[f"{v}__{mk}"] = np.concatenate(md[mk]).astype(np.float32)
            fold_payload[f"pred__{v}"] = np.vstack(v_preds[v]).astype(np.float16)
        for sd, md in rand5_seed_metrics.items():
            for mk in ("r_sys_orth", "retrieval", "top20_mse"):
                fold_payload[f"rand5_s{sd}__{mk}"] = np.concatenate(md[mk]).astype(np.float32)
        np.savez_compressed(cache_dir / f"fold_{only_fold}.npz", **fold_payload)
        (cache_dir / f"fold_{only_fold}_meta.json").write_text(
            json.dumps({"models": v_meta, "rand5_seeds": sorted(rand5_seed_metrics.keys())}, indent=2)
        )
        print(f"Saved KOLF fold {only_fold} cache ({time.time()-t0:.1f}s)", flush=True)
        return {"fold": only_fold, "elapsed_sec": round(time.time() - t0, 1)}

    # Merge / finalize across all 5 folds
    in_cp_arr = np.array(in_cp_all, dtype=bool)
    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    self_col_arr = np.array(self_col_all, dtype=np.int32)
    in_ro_arr = self_col_arr >= 0
    comp_ids = compute_complex_component_ids(eval_genes_all, ckg.gene_complexes, ckg.complex_members)

    cat_metrics: Dict[str, Dict[str, np.ndarray]] = {}
    summary: Dict[str, Dict] = {}
    npz_pp: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "untouched_mask": np.ones(len(eval_genes_all), dtype=bool),
        "in_cp_mask": in_cp_arr,
        "no_cpx_mask": no_cpx_arr,
        "in_readout_mask": in_ro_arr,
        "self_col_idx": self_col_arr,
        "comp_ids": np.array(comp_ids, dtype=object),
    }
    npz_pred: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "readout_genes": np.array(readout_top, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "obs_delta": np.vstack(obs_all).astype(np.float16),
        "train_mean_delta": np.vstack(mu_all).astype(np.float32),
    }
    for v, md in v_metrics.items():
        cat = {mk: np.concatenate(md[mk]).astype(np.float64) for mk in METRIC_KEYS}
        cat_metrics[v] = cat
        for mk in METRIC_KEYS:
            npz_pp[f"{v}__{mk}"] = cat[mk].astype(np.float32)
        npz_pred[f"pred__{v}"] = np.vstack(v_preds[v]).astype(np.float16)
        summary[v] = {
            "all": summarize_metrics(cat),
            "in_cp": summarize_metrics(cat, in_cp_arr) if in_cp_arr.any() else {},
            "out_cp": summarize_metrics(cat, ~in_cp_arr) if (~in_cp_arr).any() else {},
            "has_cpx": summarize_metrics(cat, ~no_cpx_arr) if (~no_cpx_arr).any() else {},
            "no_cpx": summarize_metrics(cat, no_cpx_arr) if no_cpx_arr.any() else {},
        }

    def eval_contrast_family(specs: List[dict], seed_offset: int) -> List[dict]:
        rows_c = []
        raw_ps = []
        valid_idx = []
        for idx, sp in enumerate(specs):
            ma, mb, mk = sp["model_a"], sp["model_b"], sp["metric"]
            if ma not in cat_metrics or mb not in cat_metrics:
                rows_c.append({**sp, "status": "skipped_missing_model"})
                continue
            va = cat_metrics[ma][mk]
            vb = cat_metrics[mb][mk]
            boot = paired_gene_bootstrap(va, vb, comp_ids, n_boot=5000, seed=cv_seed + seed_offset + idx)
            p_raw = paired_gene_signflip_p(va, vb, comp_ids, n_perm=10000, seed=cv_seed + seed_offset + 10000 + idx)
            # Also report off-target-masked delta for r_sys_orth contrasts
            extra = {}
            if mk == "r_sys_orth":
                va_off = cat_metrics[ma]["r_sys_orth_offtarget"]
                vb_off = cat_metrics[mb]["r_sys_orth_offtarget"]
                b_off = paired_gene_bootstrap(va_off, vb_off, comp_ids, n_boot=5000, seed=cv_seed + seed_offset + 20000 + idx)
                p_off = paired_gene_signflip_p(va_off, vb_off, comp_ids, n_perm=10000, seed=cv_seed + seed_offset + 30000 + idx)
                extra["offtarget_delta"] = float(b_off["delta"])
                extra["offtarget_ci_lo"] = float(b_off["ci_lo"])
                extra["offtarget_ci_hi"] = float(b_off["ci_hi"])
                extra["offtarget_p_raw"] = float(p_off)
            rec = {
                **sp,
                "n_obs": int(len(va)),
                "n_clusters": int(len(set(comp_ids))),
                "delta": float(boot["delta"]),
                "ci_lo": float(boot["ci_lo"]),
                "ci_hi": float(boot["ci_hi"]),
                "p_raw": float(p_raw),
                **extra,
            }
            valid_idx.append(len(rows_c))
            raw_ps.append(float(p_raw))
            rows_c.append(rec)
        if raw_ps:
            adj = holm_bonferroni(raw_ps)
            for ri, ph in zip(valid_idx, adj):
                rows_c[ri]["p_holm"] = float(ph)
                rows_c[ri]["passed_alpha05"] = bool(ph < 0.05 and rows_c[ri]["delta"] > 0)
        return rows_c

    primary_res = eval_contrast_family(contract["primary_contrasts"], seed_offset=100)
    secondary_res = eval_contrast_family(contract["secondary_contrasts"], seed_offset=500)

    # Standalone DM-OrthMKL trade-offs on retrieval and top20_mse
    extra_dm_tradeoffs = {}
    if "owl_ro_5blk_dmorth_selfDO" in cat_metrics and "owl_ro_5blk_mse_selfDO" in cat_metrics:
        for mk_i, mk in enumerate(("retrieval", "top20_mse")):
            va = cat_metrics["owl_ro_5blk_dmorth_selfDO"][mk]
            vb = cat_metrics["owl_ro_5blk_mse_selfDO"][mk]
            b = paired_gene_bootstrap(va, vb, comp_ids, n_boot=5000, seed=cv_seed + 900 + mk_i)
            p = paired_gene_signflip_p(va, vb, comp_ids, n_perm=10000, seed=cv_seed + 10900 + mk_i)
            extra_dm_tradeoffs[f"OWLOrth_vs_OWLRO_{mk}"] = {**b, "p_raw": float(p)}

    # 20-seed Rand 5-blk distribution summary
    rand5_summary: Dict[str, Dict] = {}
    per_seed_rows = []
    for sd in sorted(rand5_seed_metrics.keys()):
        row_s = {"seed": sd}
        for mk in ("r_sys_orth", "retrieval", "top20_mse"):
            row_s[mk] = float(np.concatenate(rand5_seed_metrics[sd][mk]).mean())
        per_seed_rows.append(row_s)
    if per_seed_rows and "owl_ro_5blk_mse_selfDO" in summary:
        for mk in ("r_sys_orth", "retrieval", "top20_mse"):
            owl_v = float(summary["owl_ro_5blk_mse_selfDO"]["all"][mk])
            asrt_v = float(summary["asserted_go_basic_5blk_mse_selfDO"]["all"][mk]) if "asserted_go_basic_5blk_mse_selfDO" in summary else None
            vals = np.array([r[mk] for r in per_seed_rows], dtype=np.float64)
            better = (vals > owl_v) if mk == "top20_mse" else (vals < owl_v)
            rand5_summary[mk] = {
                "owl_ro": owl_v,
                "asserted_go_basic": asrt_v,
                "rand_mean": float(np.mean(vals)),
                "rand_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "rand_min": float(np.min(vals)),
                "rand_max": float(np.max(vals)),
                "n_seeds_beaten": int(np.sum(better)),
                "n_seeds": len(vals),
                "delta_vs_rand_mean": float(owl_v - np.mean(vals)),
            }

    per_complex = _compute_per_complex_recovery(eval_genes_all, cat_metrics, ckg.complex_members, min_subunits=5)

    report = {
        "dataset": "kolf21j_hipsc_strong",
        "contract_version": contract["contract_version"],
        "target_tag": contract["target_tag"],
        "preprocessing": prep_meta,
        "n_obs": len(eval_genes_all),
        "n_in_cp": int(in_cp_arr.sum()),
        "n_has_cpx": int((~no_cpx_arr).sum()),
        "n_in_readout": int(in_ro_arr.sum()),
        "n_clusters": int(len(set(comp_ids))),
        "summary": summary,
        "primary_contrasts": primary_res,
        "secondary_contrasts": secondary_res,
        "standalone_dm_tradeoffs": extra_dm_tradeoffs,
        "rand5_20seed_summary": rand5_summary,
        "rand5_per_seed": per_seed_rows,
        "per_complex": per_complex,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "kolf_prospective_hipsc.json"
    out_pp = out_dir / "kolf_prospective_hipsc_per_pert.npz"
    out_pred = out_dir / "kolf_prospective_hipsc_predictions.npz"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out_pp, **npz_pp)
    np.savez_compressed(out_pred, **npz_pred)

    print(f"\n=== KOLF2.1J PRE-REGISTERED PRIMARY RESULTS (n={len(eval_genes_all)}, clusters={len(set(comp_ids))}) ===", flush=True)
    for r in primary_res:
        print(
            f"  {r['id']}: {r['delta']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] "
            f"p_raw={r['p_raw']:.4g} p_Holm={r.get('p_holm', 1.0):.4g} PASS={r.get('passed_alpha05')} "
            f"(offtarget={r.get('offtarget_delta', 0.0):+.4f})",
            flush=True,
        )
    print(f"Saved {out_json}, {out_pp}, {out_pred} ({time.time()-t0:.1f}s)", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", type=Path, default=PATHS.data_root / "kolf" / "KOLF_Strong_Perturbations.h5ad")
    ap.add_argument("--cache-npz", type=Path, default=PATHS.data_root / "kolf" / "kolf_pseudobulk_top1000.npz")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--preprocess-only", action="store_true")
    ap.add_argument("--skip-md5", action="store_true")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--n-rand5-seeds", type=int, default=20)
    ap.add_argument("--string-info", type=Path, default=PATHS.data_root / "string_v12" / "9606.protein.info.v12.0.txt.gz")
    ap.add_argument("--string-links", type=Path, default=PATHS.data_root / "string_v12" / "9606.protein.links.detailed.v12.0.txt.gz")
    args = ap.parse_args()

    contract = load_kolf_contract()
    if args.preprocess_only or (not args.merge and not args.cache_npz.exists()):
        preprocess_kolf_h5ad(
            args.h5ad,
            args.cache_npz,
            min_cells=int(contract["preprocessing"]["min_cells_per_target"]),
            top_k=1000,
            verify_md5=not args.skip_md5,
            expected_md5=contract["dataset"]["expected_md5"],
        )
        if args.preprocess_only:
            return

    run_kolf_evaluation(
        cache_npz=args.cache_npz,
        out_dir=args.out_dir,
        only_fold=args.fold,
        merge_only=args.merge,
        n_rand5_seeds=args.n_rand5_seeds,
        string_info=args.string_info,
        string_links=args.string_links,
    )


if __name__ == "__main__":
    main()
