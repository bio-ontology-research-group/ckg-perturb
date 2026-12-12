"""Diagnostic analysis of where GO-Plus OWL logical definitions vs go.obo+Complex Portal
act in the confirmatory splits (strictly read-only on saved confirmatory per-perturbation arrays).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.ontology import OntologyCKG, SHARP_BRIDGE_RELS, GENERIC_SKIP_GO
from ckg_perturb.datasets import (
    load_replogle_gears,
    load_nadig_outer_folds,
    load_replogle_gwps_outer_folds,
    load_replogle_gwps_cpx_ood_folds,
)
from ckg_perturb.metrics import paired_gene_bootstrap

PATHS = get_paths()
GAF = PATHS.gaf
CPX = PATHS.complex_portal
GO_2025 = PATHS.go_plus_2025
GO_2023 = PATHS.go_plus_2023
CONF_DIR = PATHS.results_dir / "confirmatory"


def main():
    ckg25 = OntologyCKG.load(GO_2025, GAF, CPX)
    ckg23 = OntologyCKG.load(GO_2023, GAF, CPX, gaf_date_cutoff="20231231")

    specs = [
        ("replogle_k562_essential", [load_replogle_gears("replogle_k562_essential", s, allow_test=True) for s in (1, 2)], ckg25),
        ("replogle_rpe1_essential", [load_replogle_gears("replogle_rpe1_essential", s, allow_test=True) for s in (1, 2)], ckg25),
        ("nadig_hepg2", load_nadig_outer_folds("hepg2", allow_test=True), ckg23),
        ("nadig_jurkat", load_nadig_outer_folds("jurkat", allow_test=True), ckg23),
        ("replogle_k562_gwps", load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208), ckg25),
        ("replogle_k562_gwps_cpx_ood", load_replogle_gwps_cpx_ood_folds(ckg25, strong_only=True, allow_test=True, seed=20261208), ckg25),
    ]

    report = {}
    for ds, folds, ckg in specs:
        z = np.load(CONF_DIR / f"ckg_confirmatory_{ds}_per_pert.npz", allow_pickle=True)
        genes = [str(g) for g in z["genes"].tolist()]
        no_cpx = z["no_cpx_mask"].astype(bool)
        clusters = [str(c) for c in z["component_ids"].tolist()] if (ds == "replogle_k562_gwps_cpx_ood" and "component_ids" in z.files) else genes
        rs_gp = z["ckg_pert_no_selfdo__r_sys"]
        rs_obo = z["mkl_go_obo_true_vi__r_sys"]
        rs_flat = z["flat_concat_vi__r_sys"]
        rs_ug = z["untyped_go_krr__r_sys"]
        ce_gp = z["ckg_pert_no_selfdo__centroid_acc"]
        ce_obo = z["mkl_go_obo_true_vi__centroid_acc"]

        # Identify which eval perturbations have >=1 GO-Plus sharp bridge link (not already a direct GO term of the gene)
        # that connects to a training gene's constitutive GO term!
        bridged_mask = []
        ext_mask = []
        for fl in folds:
            tr_const = set()
            for tg in fl.train_genes:
                dt = ckg.gene_go_direct.get(tg, set())
                tr_const |= dt | ckg.transitive_closure(ckg.part_of, dt, max_depth=4)
            for eg in fl.eval_genes:
                dt = ckg.gene_go_direct.get(eg, set())
                po = ckg.transitive_closure(ckg.part_of, dt, max_depth=4)
                own_const = dt | po
                near = own_const | {p for t in dt for p in ckg.isa_go.get(t, ())}
                new_targets = {
                    tgt
                    for t in near
                    for rel, tgt in ckg.goplus_bridges.get(t, ())
                    if rel in SHARP_BRIDGE_RELS and tgt not in GENERIC_SKIP_GO and tgt not in own_const
                }
                bridged_mask.append(bool(new_targets & tr_const))
                has_ext = any(
                    (not fil.startswith("GO:"))
                    for t in dt
                    for _rel, fil, _ in ckg.ldefs.get(t, ())
                )
                ext_mask.append(has_ext)

        bm = np.array(bridged_mask, dtype=bool)
        em = np.array(ext_mask, dtype=bool)
        bm_nocpx = bm & no_cpx

        # Also inspect mean learned MKL weights from ckg_confirmatory_<ds>.json
        jd = json.loads((CONF_DIR / f"ckg_confirmatory_{ds}.json").read_text())
        splits = jd["variants"]["ckg_pert"]["per_split"]
        w_keys = sorted({k for sp in splits for k in sp["w"].keys()})
        w_mean = {}
        for k in w_keys:
            w_mean[k] = round(float(np.mean([sp["w"].get(k, 0.0) / max(sum(sp["w"].values()), 1e-9) for sp in splits])), 3)

        b_all = paired_gene_bootstrap(rs_gp, rs_obo, clusters, n_boot=5000, seed=20261208)
        b_br = paired_gene_bootstrap(rs_gp[bm_nocpx], rs_obo[bm_nocpx], [c for c, m in zip(clusters, bm_nocpx) if m], n_boot=5000, seed=20261208) if bm_nocpx.sum() >= 5 else None
        b_cent = paired_gene_bootstrap(ce_gp, ce_obo, clusters, n_boot=5000, seed=20261208)

        print(
            f"[{ds:28s}] n={len(genes):4d} noCPX={no_cpx.sum():4d} bridged&noCPX={bm_nocpx.sum():4d} ext={em.sum():4d} | "
            f"d_rsys(all)={b_all['delta']:+.4f} d_rsys(br&noCPX)={(b_br['delta'] if b_br else 0):+.4f} "
            f"d_cent(all)={b_cent['delta']:+.4f} | MKL_w={w_mean}"
        )
        report[ds] = {
            "n_obs": len(genes),
            "n_no_cpx": int(no_cpx.sum()),
            "n_bridged_nocpx": int(bm_nocpx.sum()),
            "n_ext_ldef": int(em.sum()),
            "delta_rsys_all": b_all,
            "delta_rsys_bridged_nocpx": b_br,
            "delta_cent_all": b_cent,
            "mean_mkl_weights": w_mean,
        }

    outp = CONF_DIR / "goplus_diagnostic.json"
    outp.write_text(json.dumps(report, indent=2))
    print(f"Saved {outp}")


if __name__ == "__main__":
    main()
