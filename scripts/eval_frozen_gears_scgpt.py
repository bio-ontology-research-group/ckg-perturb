"""Evaluate existing frozen GEARS and scGPT predictions on Orix using the exact
CONFIRMATORY_CONTRACT.json v1.0.0 metrics (Replogle K562 & RPE1 essential, test seeds 1 & 2).

Reads (strictly read-only, never modifies):
  /mnt/data/u/hohndor/perturbseq/results/{gears,scgpt}_replogle_{k562,rpe1}_essential_seed{1,2}/

For uncovered test perturbations (scGPT only predicts genes in its vocabulary),
evaluates BOTH:
  - full_test (training-mean fallback for uncovered genes, standard Ahlmann-Eltze protocol)
  - covered_only (restricted strictly to perturbations covered by the model)
And saves per-perturbation metric vectors aligned 1-to-1 with ckg_confirmatory_<ds>_per_pert.npz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

ORIX_BASE = Path("/mnt/data/u/hohndor/ckg_perturb")
DATA_ROOT = ORIX_BASE / "data"
FROZEN_DIR = Path("/mnt/data/u/hohndor/perturbseq/results")
OUT_DIR = ORIX_BASE / "results/confirmatory"

import ckg_perturb.datasets as ds_mod
ds_mod.GEARS_DIR = DATA_ROOT / "gears_pert_data"
ds_mod.PERT_DIR = DATA_ROOT / "perturbseq"
ds_mod.NADIG_DIR = DATA_ROOT / "nadig"

from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears
from ckg_perturb.metrics import evaluate_predictions, summarize_metrics
from ckg_perturb.models import apply_self_knockdown_intervention

METRIC_KEYS = ("r_delta", "r_sys", "r_sys20", "l2", "centroid_acc", "retrieval", "top20_mse")


def eval_dataset(ds_name: str, ckg: OntologyCKG) -> Dict:
    folds = [load_replogle_gears(ds_name, s, allow_test=True) for s in (1, 2)]
    eval_genes_all: List[str] = []
    fold_ids_all: List[int] = []
    no_cpx_all: List[bool] = []
    for f_i, fl in enumerate(folds):
        tr_set = set(fl.train_genes)
        for g in fl.eval_genes:
            mates = any(len(ckg.complex_members[c] & tr_set) >= 2 for c in ckg.gene_complexes.get(g, ()))
            no_cpx_all.append(not mates)
        eval_genes_all.extend(fl.eval_genes)
        fold_ids_all.extend([f_i] * len(fl.eval_genes))

    no_cpx_arr = np.array(no_cpx_all, dtype=bool)
    npz_payload: Dict[str, np.ndarray] = {
        "genes": np.array(eval_genes_all, dtype=object),
        "fold_ids": np.array(fold_ids_all, dtype=np.int32),
        "no_cpx_mask": no_cpx_arr,
    }
    summary: Dict[str, Dict] = {}

    for model_name in ("gears", "scgpt"):
        per_m = {mk: [] for mk in METRIC_KEYS}
        per_m_do = {mk: [] for mk in METRIC_KEYS}
        cov_mask_list: List[bool] = []
        per_split = []

        for f_i, (seed, fl) in enumerate(zip((1, 2), folds)):
            mdir = FROZEN_DIR / f"{model_name}_{ds_name}_seed{seed}"
            gnames = json.loads((mdir / "gene_names.json").read_text())
            preds_raw = json.loads((mdir / "all_predictions.json").read_text())
            g2j = {str(g): j for j, g in enumerate(gnames)}
            top_readouts = [fl.readout_genes[i] for i in fl.top_idx]
            idx_in_pred = [g2j[g] for g in top_readouts]
            ctrl_top = fl.ctrl_full[fl.top_idx]
            mu_tr = fl.D_train_top.mean(axis=0)
            Y_ev = fl.D_eval_top
            assert Y_ev is not None

            pred_delta = np.broadcast_to(mu_tr[None, :], Y_ev.shape).copy()
            cov_f = np.zeros(len(fl.eval_genes), dtype=bool)
            for i, g in enumerate(fl.eval_genes):
                key = g if g in preds_raw else (f"{g}+ctrl" if f"{g}+ctrl" in preds_raw else None)
                if key is not None:
                    vec = np.asarray(preds_raw[key], dtype=np.float64)[idx_in_pred]
                    pred_delta[i] = vec - ctrl_top
                    cov_f[i] = True
            cov_mask_list.extend(cov_f.tolist())

            m = evaluate_predictions(pred_delta, Y_ev, mu_tr)
            pred_do = apply_self_knockdown_intervention(pred_delta, fl.eval_genes, top_readouts, fl.train_genes, fl.D_train_top)
            m_do = evaluate_predictions(pred_do, Y_ev, mu_tr)
            for mk in METRIC_KEYS:
                per_m[mk].append(m[mk])
                per_m_do[mk].append(m_do[mk])
            per_split.append({
                "seed": seed,
                "n_eval": len(fl.eval_genes),
                "n_covered": int(cov_f.sum()),
                "summary_all": summarize_metrics(m),
                "summary_covered": summarize_metrics(m, cov_f) if cov_f.any() else {},
            })

        cov_arr = np.array(cov_mask_list, dtype=bool)
        npz_payload[f"{model_name}__covered_mask"] = cov_arr
        for tag, bucket in ((model_name, per_m), (f"{model_name}_selfDO", per_m_do)):
            m_cat = {mk: np.concatenate(bucket[mk]) for mk in METRIC_KEYS}
            for mk, arr in m_cat.items():
                npz_payload[f"{tag}__{mk}"] = arr
            s_all = summarize_metrics(m_cat)
            s_nc = summarize_metrics(m_cat, no_cpx_arr)
            s_cov = summarize_metrics(m_cat, cov_arr) if cov_arr.any() else {}
            summary[tag] = {
                "all": s_all,
                "no_cpx": s_nc,
                "covered_only": s_cov,
                "n_covered": int(cov_arr.sum()),
                "n_obs": int(len(cov_arr)),
                "per_split": per_split,
            }
            print(
                f"  [{ds_name:24s}] {tag:14s} (cov={int(cov_arr.sum())}/{len(cov_arr)}) | "
                f"r_sys={s_all['r_sys']:.4f} r_s20={s_all['r_sys20']:.4f} r_d={s_all['r_delta']:.4f} "
                f"cent={s_all['centroid_acc']:.4f} retr={s_all['retrieval']:.4f} L2={s_all['l2']:.3f} "
                f"top20MSE={s_all['top20_mse']:.4f} | cov_only r_sys={s_cov.get('r_sys', float('nan')):.4f}",
                flush=True,
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / f"gears_scgpt_confirmatory_{ds_name}.json"
    out_npz = OUT_DIR / f"gears_scgpt_confirmatory_{ds_name}_per_pert.npz"
    out_json.write_text(json.dumps({"dataset": ds_name, "variants": summary}, indent=2))
    np.savez_compressed(out_npz, **npz_payload)
    print(f"Saved {out_json} and {out_npz}", flush=True)
    return summary


def main():
    ckg = OntologyCKG.load(
        DATA_ROOT / "go/go-plus-2025-10-10-elk.json",
        DATA_ROOT / "complexes/goa_human.gaf.gz",
        DATA_ROOT / "complexes/complexportal_9606.tsv",
        DATA_ROOT / "omnipath/omnipath_interactions.tsv",
    )
    for ds in ("replogle_k562_essential", "replogle_rpe1_essential"):
        eval_dataset(ds, ckg)


if __name__ == "__main__":
    main()
