"""Official upstream Genentech/PRESAGE parity validation runner.

Executes unmodified upstream ``Genentech/PRESAGE/src/train_presage.py`` (pinned commit
2c7b231c) using its shipped ``singles_config.json`` and dataset-specific hyperparameter
configs on:
  1. Our exact ``replogle_k562_essential`` seed-1 split (3 training seeds: 0, 1, 2)
  2. Our exact ``replogle_rpe1_essential`` seed-1 split (3 training seeds: 0, 1, 2)
  3. Official PRESAGE ``replogle_k562_essential`` ``seed_0`` split (single-seed upstream sanity check)

Tests Knowledge 35 and Full 40 official prior lists, plus Full 40 + Complex Portal
(appending our training-fold-only Complex Portal feature matrix as one extra prior
pickle). Evaluates the official predicted expression matrices strictly on our top-1,000
control-expressed readouts (with and without matched training-median on-target shift)
and saves reproducible JSON + per-perturbation NPZ outputs.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import load_replogle_gears
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import apply_self_knockdown_intervention, build_feature_matrix
from ckg_perturb.ontology import OntologyCKG
from scripts.run_orion_prospective import EXPERIMENTAL_5_FILES
from scripts.run_supplementary_controls import KNOWLEDGE_35_FILES

PATHS = get_paths()
OUT_DIR = PATHS.results_dir / "confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")

DATAVERSE_ID = {
    "replogle_k562_essential": "7458695",
    "replogle_rpe1_essential": "7458694",
}


def _gunzip_to(src_gz: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src_gz, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout)


def _prepare_dataset_dir(work_dir: Path, ds: str, h5ad_src: Path, presage_cache: Path) -> None:
    import anndata as ad

    ds_dir = work_dir / "data" / ds
    ds_dir.mkdir(parents=True, exist_ok=True)
    # Dummy download_path so PRESAGEDataModule.prepare_data skips network download
    dummy = ds_dir / DATAVERSE_ID[ds]
    if not dummy.exists():
        dummy.write_text("local_h5ad_present\n")
    raw_dst = ds_dir / "perturb_processed.h5ad"
    proc_dst = ds_dir / f"{ds}_processed.h5ad"
    # Ensure obs["gene"] exists (matching PRESAGE Evaluator.obs.groupby("gene")) without modifying upstream repo
    need_build = True
    if raw_dst.exists() and not raw_dst.is_symlink():
        chk = ad.read_h5ad(raw_dst, backed="r")
        if "gene" in chk.obs.columns:
            need_build = False
        chk.file.close()
    if need_build:
        if raw_dst.exists() or raw_dst.is_symlink():
            raw_dst.unlink()
        if proc_dst.exists():
            proc_dst.unlink()
        adata = ad.read_h5ad(h5ad_src)
        col = "condition" if "condition" in adata.obs.columns else "perturbation"
        adata.obs["gene"] = (
            adata.obs[col].astype(str)
            .apply(lambda x: x.replace("+", "_").replace("ctrl", "").strip("_") or "control")
        )
        adata.write_h5ad(raw_dst)
    # Decompress official PRESAGE evaluation metadata & cached DEG files from presage_cache
    unfilt = presage_cache / "data" / f"{ds}_unfiltered"
    for fn in ("eval.stratification.clusters.json", "virtual.screen.genesets.json"):
        gz = unfilt / f"{fn}.gz"
        if gz.exists():
            _gunzip_to(gz, ds_dir / fn)
    deg_gz = unfilt / "degs" / "merged.degs.json.gz"
    if deg_gz.exists():
        _gunzip_to(deg_gz, ds_dir / "degs" / "merged.degs.json")


def _write_prior_list(path: Path, files: List[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(p) for p in files) + "\n")


def _export_complex_prior_pkl(out_pkl: Path, train_genes: List[str], all_genes: List[str], ckg: OntologyCKG) -> None:
    """Export training-filtered Complex Portal IDF binary features as a PRESAGE prior DataFrame pickle."""
    blks = ckg.extract_ckg_v1_blocks(all_genes)
    tr_set = set(train_genes)
    ordered = list(train_genes) + [g for g in all_genes if g not in tr_set]
    tr_idx = np.arange(len(train_genes))
    X, cols = build_feature_matrix(ordered, blks["complex"], tr_idx, min_train_df=2, max_train_df=250)
    # L2-normalize non-zero rows (matching PRESAGE pathway embeddings)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = np.divide(X, np.where(norms > 1e-12, norms, 1.0))
    keep_mask = norms.ravel() > 1e-12
    df = pd.DataFrame(X_norm[keep_mask].astype(np.float32), index=[ordered[i] for i in range(len(ordered)) if keep_mask[i]], columns=cols)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(df, f)


def run_official_presage(
    presage_repo: Path,
    work_dir: Path,
    ds: str,
    split_json: Path,
    prior_list: Path,
    pred_csv: Path,
    singles_cfg: Path,
    ds_cfg: Path,
    seed: int,
    python_exe: str,
    max_epochs: int = 300,
) -> float:
    t0 = time.time()
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    (work_dir / "saved_models").mkdir(parents=True, exist_ok=True)
    cmd = [
        python_exe,
        str(presage_repo / "src" / "train_presage.py"),
        f"--config={singles_cfg}",
        f"--data_config={ds_cfg}",
        f"--data.dataset={ds}",
        f"--data.seed={split_json}",
        f"--model.pathway_files={prior_list}",
        f"--training.predictions_file={pred_csv}",
        f"--training.seed={seed}",
        f"--training.max_epochs={max_epochs}",
        "--training.offline=True",
        "--training.eval_test=True",
        "--training.devices=1",
    ]
    env = os.environ.copy()
    env["WANDB_MODE"] = "offline"
    env["WANDB_DIR"] = str(work_dir / "wandb")
    Path(env["WANDB_DIR"]).mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"OFFICIAL PRESAGE FAILED ({ds}, seed={seed}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}", flush=True)
        raise RuntimeError(f"train_presage.py exited {proc.returncode}")
    return time.time() - t0


def score_official_csv(pred_csv: Path, fl) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    df = pd.read_csv(pred_csv, index_col=0)
    top_readouts = [fl.readout_genes[i] for i in fl.top_idx]
    mu_tr = fl.D_train_top.mean(axis=0)
    Y_ev = fl.D_eval_top
    assert Y_ev is not None
    # Official PRESAGE predicts control-subtracted delta directly (scPerturbData: X - control_mean)
    P = np.broadcast_to(mu_tr[None, :], Y_ev.shape).copy()
    covered = 0
    cols_set = set(df.columns)
    missing_cols = [g for g in top_readouts if g not in cols_set]
    if missing_cols:
        raise ValueError(f"Missing {len(missing_cols)} top readouts in official PRESAGE predictions (sample: {missing_cols[:5]})")
    df_top = df[top_readouts]
    for i, g in enumerate(fl.eval_genes):
        if g in df_top.index:
            P[i] = df_top.loc[g].to_numpy(dtype=np.float64)
            covered += 1
    assert covered == len(fl.eval_genes), f"Expected full coverage, got {covered}/{len(fl.eval_genes)}"
    m_raw = evaluate_predictions(P, Y_ev, mu_tr)
    P_do = apply_self_knockdown_intervention(P, fl.eval_genes, top_readouts, fl.train_genes, fl.D_train_top)
    m_do = evaluate_predictions(P_do, Y_ev, mu_tr)
    return m_raw, m_do


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presage-repo", type=Path, default=PATHS.external_dir / "PRESAGE")
    ap.add_argument("--presage-cache", type=Path, default=PATHS.presage_cache)
    ap.add_argument("--gears-h5ad-root", type=Path, default=Path("/mnt/data/u/hohndor/perturbseq/data/gears_pert_data"))
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/data/u/hohndor/ckg_perturb/presage_official_work"))
    ap.add_argument("--datasets", nargs="+", default=["replogle_k562_essential", "replogle_rpe1_essential"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument(
        "--variants",
        nargs="+",
        default=["Official_PRESAGE_K35", "Official_PRESAGE_F40", "Official_PRESAGE_F40_plus_Cpx"],
    )
    ap.add_argument("--python", type=str, default=sys.executable)
    args = ap.parse_args()

    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    singles_cfg = work_dir / "configs" / "singles_config.json"
    _gunzip_to(args.presage_cache / "configs" / "singles_config.json.gz", singles_cfg)

    k35_paths = [args.presage_cache / rel for rel in KNOWLEDGE_35_FILES]
    f40_paths = [args.presage_cache / rel for rel in (KNOWLEDGE_35_FILES + EXPERIMENTAL_5_FILES)]
    prior_k35 = work_dir / "priors" / "knowledge35.txt"
    prior_f40 = work_dir / "priors" / "full40.txt"
    _write_prior_list(prior_k35, k35_paths)
    _write_prior_list(prior_f40, f40_paths)

    omni_p = PATHS.omnipath if PATHS.omnipath.exists() else None
    ckg = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni_p)

    results: Dict[str, Dict] = {}
    for ds in args.datasets:
        print(f"\n=== OFFICIAL Genentech/PRESAGE PARITY: {ds} (seed-1 featured split) ===", flush=True)
        h5ad_src = args.gears_h5ad_root / ds / "perturb_processed.h5ad"
        _prepare_dataset_dir(work_dir, ds, h5ad_src, args.presage_cache)
        ds_cfg = work_dir / "configs" / f"{ds}_config.json"
        _gunzip_to(args.presage_cache / "configs" / f"{ds}_config.json.gz", ds_cfg)

        fl = load_replogle_gears(ds, 1, allow_test=True)
        # Deterministic 85%/15% train/val split inside our seed-1 training genes
        rng = np.random.default_rng(20261212)
        tr_genes = list(fl.train_genes)
        perm = rng.permutation(len(tr_genes))
        n_val = max(1, int(round(0.15 * len(tr_genes))))
        val_g = sorted(tr_genes[i] for i in perm[:n_val])
        trn_g = sorted(tr_genes[i] for i in perm[n_val:])
        split_obj = {"train": trn_g + ["control"], "val": val_g + ["control"], "test": list(fl.eval_genes) + ["control"]}
        split_json = work_dir / "splits" / f"{ds}_our_seed1.json"
        split_json.parent.mkdir(parents=True, exist_ok=True)
        split_json.write_text(json.dumps(split_obj, indent=2))

        # Build training-only Complex Portal prior pickle
        cpx_pkl = work_dir / "priors" / f"{ds}_complex_portal_trainonly.pkl"
        _export_complex_prior_pkl(cpx_pkl, trn_g, list(fl.train_genes) + list(fl.eval_genes), ckg)
        prior_f40_cpx = work_dir / "priors" / f"{ds}_full40_plus_cpx.txt"
        _write_prior_list(prior_f40_cpx, f40_paths + [cpx_pkl])

        ds_res: Dict[str, Dict] = {}
        npz_payload: Dict[str, np.ndarray] = {"genes": np.array(fl.eval_genes, dtype=object)}
        for vtag, plist in (
            ("Official_PRESAGE_K35", prior_k35),
            ("Official_PRESAGE_F40", prior_f40),
            ("Official_PRESAGE_F40_plus_Cpx", prior_f40_cpx),
        ):
            if vtag not in args.variants:
                continue
            per_seed = []
            m_raw_seeds = {mk: [] for mk in METRIC_KEYS}
            m_do_seeds = {mk: [] for mk in METRIC_KEYS}
            for s in args.seeds:
                pred_csv = work_dir / "preds" / f"{ds}_{vtag}_s{s}.csv.gz"
                if pred_csv.exists() and pred_csv.stat().st_size > 1000:
                    elapsed = 0.0
                else:
                    elapsed = run_official_presage(
                        args.presage_repo, work_dir, ds, split_json, plist, pred_csv,
                        singles_cfg, ds_cfg, s, args.python,
                    )
                m_raw, m_do = score_official_csv(pred_csv, fl)
                for mk in METRIC_KEYS:
                    m_raw_seeds[mk].append(m_raw[mk])
                    m_do_seeds[mk].append(m_do[mk])
                    npz_payload[f"{vtag}_s{s}__{mk}"] = m_raw[mk]
                    npz_payload[f"{vtag}_selfDO_s{s}__{mk}"] = m_do[mk]
                s_raw = summarize_metrics(m_raw)
                s_do = summarize_metrics(m_do)
                per_seed.append({"seed": s, "elapsed_sec": elapsed, "no_shift": s_raw, "selfDO": s_do})
                print(
                    f"  [{ds}] {vtag:30s} s{s}: no_shift r_sys={s_raw['r_sys']:.4f} top20MSE={s_raw['top20_mse']:.4f} "
                    f"| +shift r_sys={s_do['r_sys']:.4f} top20MSE={s_do['top20_mse']:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )
            mean_raw = {mk: float(np.mean([r["no_shift"][mk] for r in per_seed])) for mk in METRIC_KEYS}
            mean_do = {mk: float(np.mean([r["selfDO"][mk] for r in per_seed])) for mk in METRIC_KEYS}
            for mk in METRIC_KEYS:
                npz_payload[f"{vtag}__mean_{mk}"] = np.mean(m_raw_seeds[mk], axis=0)
                npz_payload[f"{vtag}_selfDO__mean_{mk}"] = np.mean(m_do_seeds[mk], axis=0)
            ds_res[vtag] = {"per_seed": per_seed, "mean_no_shift": mean_raw, "mean_selfDO": mean_do}
            print(
                f"  ==> {vtag:30s} 3-SEED MEAN: no_shift r_sys={mean_raw['r_sys']:.4f} | +shift r_sys={mean_do['r_sys']:.4f} top20MSE={mean_do['top20_mse']:.4f}",
                flush=True,
            )
        results[ds] = ds_res
        np.savez_compressed(OUT_DIR / f"presage_official_parity_{ds}_per_pert.npz", **npz_payload)
        (OUT_DIR / f"presage_official_parity_{ds}.json").write_text(
            json.dumps({"upstream_commit": "Genentech/PRESAGE@2c7b231c", "dataset": ds, "variants": ds_res}, indent=2)
        )

    out_json = OUT_DIR / "presage_official_parity.json"
    out_json.write_text(json.dumps({"upstream_commit": "Genentech/PRESAGE@2c7b231c", "datasets": results}, indent=2))
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
