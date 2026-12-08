"""Step 3 (research-method): Hand-inspectable Toy CKG-Pert Verification + Planted-Error Tests.

Tests on go-plus-2025-10-10-elk.json + Complex Portal + GOA:
  1. Verifies GO-Plus logical definitions, BP<->CC<->MF bridges, ChEBI fillers/participants/roles.
  2. Inspects concrete human genes across:
     - Constitutive protein complex subunits (ribosome RPL5/RPL11, proteasome PSMA1/PSMB1)
     - Ribosome assembly/export factors NOT in mature 60S complex (BOP1, LSG1, NMD3) -> verifies
       GO-Plus logical definitions bridge them directly to GO:0015934 (large ribosomal subunit)!
     - Positive vs negative regulators of TORC1 (RPTOR/MTOR vs TSC1/TSC2) -> verifies opposite
       early-response signs AND that L-leucine sensing is NOT misclassified as catabolic consumption!
     - Cross-ontology GO-Plus ChEBI definitions (purine biosynthesis GART/PFAS, TP53/MDM2)
  3. Runs 4 PLANTED-ERROR tests (every single one must be caught!):
     - Planted error 1: corrupting -1 mechanism edges into +1 breaks TORC1 polarity check.
     - Planted error 2: injecting opposing minimal (+1 and -1) paths triggers abstention.
     - Planted error 3: shuffling Complex Portal memberships collapses K562 train residual agreement.
     - Planted error 4: turning off GO-Plus bridges disconnects assembly factors from GO:0015934.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ckg_perturb.ontology import OntologyCKG
from ckg_perturb.datasets import load_replogle_gears

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GO_PLUS_ELK = ROOT / "data/go/go-plus-2025-10-10-elk.json"
GAF = ROOT / "implementation/go_perturb/data/goa_human.gaf.gz"
CPX = ROOT / "data/complexes/complexportal_9606.tsv"
OMNI = ROOT / "data/omnipath_20261027/omnipath_interactions.tsv"
OUT = Path(__file__).resolve().parent.parent / "results/toy_verify.json"


def main():
    ckg = OntologyCKG.load(GO_PLUS_ELK, GAF, CPX, OMNI)
    print("=== CKG STATS (go-plus-2025-10-10) ===")
    for k, v in ckg.stats.items():
        print(f"  {k:24s}: {v}")
    assert ckg.stats["n_isa_go"] > 50000
    assert ckg.stats["n_goplus_bridges"] > 1500
    assert ckg.stats["n_goplus_ext_ldef"] > 8000

    toy_genes = [
        "RPL5", "RPL11", "BOP1", "LSG1", "NMD3",
        "PSMA1", "PSMB1", "MTOR", "RPTOR", "TSC1", "TSC2", "GART", "PFAS", "TP53", "MDM2",
    ]
    blks = ckg.extract_typed_gene_features(toy_genes, signed=True)
    print("\n=== HAND-INSPECTABLE TOY GENES (Early-response under do(gene down)) ===")
    toy_report = {}
    for g in toy_genes:
        eff, conf = ckg.early_response_knockdown(g, max_mech_steps=1, include_goplus=True)
        pos_targets = [(k, ckg.labels.get(k, k)) for k, s in sorted(eff.items()) if s == +1]
        neg_targets = [(k, ckg.labels.get(k, k)) for k, s in sorted(eff.items()) if s == -1]
        cpxs = sorted(ckg.gene_complexes.get(g, set()))
        br_keys = sorted(k for k in blks["goplus_bridge"][g] if k.startswith("BR:GO:"))
        chebi = sorted({
            (rel, fil, ckg.labels.get(fil, fil))
            for t in ckg.gene_go_direct.get(g, set())
            for rel, fil, _ in ckg.ldefs.get(t, [])
            if fil.startswith("CHEBI:")
        })
        print(f"\n  {g}: complexes={len(cpxs)}, direct_GO={len(ckg.gene_go_direct.get(g,()))}, "
              f"ER(-1)={len(neg_targets)}, ER(+1)={len(pos_targets)}, conflicts={len(conf)}, "
              f"GP_bridges={len(br_keys)}, ChEBI_defs={len(chebi)}")
        if pos_targets:
            print(f"    sample ER(+1): {pos_targets[:3]}")
        if br_keys:
            print(f"    sample GO-Plus bridges: {[(k[3:], ckg.labels.get(k[3:], k[3:])) for k in br_keys[:3]]}")
        if chebi:
            print(f"    sample ChEBI defs: {chebi[:3]}")
        toy_report[g] = {
            "n_complexes": len(cpxs),
            "n_direct_go": len(ckg.gene_go_direct.get(g, ())),
            "n_er_down": len(neg_targets),
            "n_er_up": len(pos_targets),
            "n_abstained_conflicts": len(conf),
            "n_goplus_bridges": len(br_keys),
            "sample_er_up": pos_targets[:3],
            "sample_goplus_bridges": [(k[3:], ckg.labels.get(k[3:], k[3:])) for k in br_keys[:3]],
            "sample_chebi": chebi[:3],
        }

    # --- Check 1: Opposing regulators of TORC1 signaling (GO:0038202) ---
    torc1 = "GO:0038202"
    e_rptor, _ = ckg.early_response_knockdown("RPTOR", max_mech_steps=1, include_goplus=True)
    e_tsc2, _ = ckg.early_response_knockdown("TSC2", max_mech_steps=1, include_goplus=True)
    print(f"\n=== CHECK 1 (TORC1 {torc1} polarity + genus-aware L-leucine fix) ===")
    print(f"  do(RPTOR down) -> TORC1 sign = {e_rptor.get(torc1)}")
    print(f"  do(TSC2  down) -> TORC1 sign = {e_tsc2.get(torc1)}")
    assert e_rptor.get(torc1) == -1
    assert e_tsc2.get(torc1) == +1
    # Verify L-leucine zwitterion (CHEBI:57427) is NOT falsely predicted +1 under RPTOR knockdown!
    assert "CHEBI:57427" not in e_rptor, f"L-leucine sensing wrongly got causal polarity: {e_rptor.get('CHEBI:57427')}"
    print("  Verified: L-leucine zwitterion sensing (CHEBI:57427) is NOT misclassified as catabolic consumption under RPTOR.")

    # --- Check 2: GO-Plus BP->CC bridge links ribosome assembly/export factors to ribosomal subunits ---
    lsu = "GO:0015934"       # large ribosomal subunit
    rsub = "GO:0044391"      # ribosomal subunit
    e_bop1_gp, _ = ckg.early_response_knockdown("BOP1", max_mech_steps=1, include_goplus=True)
    e_bop1_obo, _ = ckg.early_response_knockdown("BOP1", max_mech_steps=1, include_goplus=False)
    e_nmd3_gp, _ = ckg.early_response_knockdown("NMD3", max_mech_steps=1, include_goplus=True)
    e_nmd3_obo, _ = ckg.early_response_knockdown("NMD3", max_mech_steps=1, include_goplus=False)
    e_lsg1_gp, _ = ckg.early_response_knockdown("LSG1", max_mech_steps=1, include_goplus=True)
    e_lsg1_obo, _ = ckg.early_response_knockdown("LSG1", max_mech_steps=1, include_goplus=False)
    print(f"\n=== CHECK 2 (GO-Plus BP->CC bridge: assembly/export factors -> {lsu}/{rsub}) ===")
    print(f"  BOP1 (PeBoW) | go.obo ER->LSU={e_bop1_obo.get(lsu)} | GO-Plus ER->LSU={e_bop1_gp.get(lsu)}")
    print(f"  NMD3 (0 cpx) | go.obo ER->LSU={e_nmd3_obo.get(lsu)} | GO-Plus ER->LSU={e_nmd3_gp.get(lsu)}")
    print(f"  LSG1 (0 cpx) | go.obo ER->rsub={e_lsg1_obo.get(rsub)} | GO-Plus ER->rsub={e_lsg1_gp.get(rsub)}")
    print(f"  Bridge alignment: RPL5->{lsu}:{('BR:'+lsu) in blks['goplus_bridge']['RPL5']}, "
          f"BOP1->{lsu}:{('BR:'+lsu) in blks['goplus_bridge']['BOP1']}, "
          f"NMD3->{lsu}:{('BR:'+lsu) in blks['goplus_bridge']['NMD3']}, "
          f"LSG1->{rsub}:{('BR:'+rsub) in blks['goplus_bridge']['LSG1']}, "
          f"RPL5->{rsub}:{('BR:'+rsub) in blks['goplus_bridge']['RPL5']}")
    assert e_bop1_obo.get(lsu) is None and e_bop1_gp.get(lsu) == -1
    assert e_nmd3_obo.get(lsu) is None and e_nmd3_gp.get(lsu) == -1
    assert e_lsg1_obo.get(rsub) is None and e_lsg1_gp.get(rsub) == -1
    assert all(f"BR:{lsu}" in blks["goplus_bridge"][g] for g in ("RPL5", "BOP1", "NMD3"))
    assert all(f"BR:{rsub}" in blks["goplus_bridge"][g] for g in ("RPL5", "LSG1"))

    # --- Planted Error 1: Flipping -1 edges breaks TORC1 polarity ---
    ckg_bad = OntologyCKG.load(GO_PLUS_ELK, GAF, CPX)
    for u in list(ckg_bad.mech_go_reg):
        ckg_bad.mech_go_reg[u] = {(t, +1) for t, _ in ckg_bad.mech_go_reg[u]}
    for u in list(ckg_bad.mech_goplus):
        ckg_bad.mech_goplus[u] = {(t, +1) for t, _ in ckg_bad.mech_goplus[u]}
    e_tsc2_bad, _ = ckg_bad.early_response_knockdown("TSC2", max_mech_steps=1, include_goplus=True)
    planted1_caught = (e_tsc2_bad.get(torc1) != +1)
    print(f"\n=== PLANTED-ERROR TESTS ===")
    print(f"  Planted Error 1 (corrupted signs): TSC2->TORC1 became {e_tsc2_bad.get(torc1)} -> caught={planted1_caught}")
    assert planted1_caught

    # --- Planted Error 2: Opposing minimal paths trigger abstention ---
    ckg_conf = OntologyCKG.load(GO_PLUS_ELK, GAF, CPX)
    t_seed = next(iter(ckg_conf.gene_go_direct["RPL5"]))
    fake_target = "GO:9999999"
    ckg_conf.mech_go_reg[t_seed].add((fake_target, +1))
    ckg_conf.mech_go_reg[t_seed].add((fake_target, -1))
    eff_c, conf_c = ckg_conf.early_response_knockdown("RPL5", max_mech_steps=1, include_goplus=True)
    planted2_caught = (fake_target in conf_c) and (fake_target not in eff_c)
    print(f"  Planted Error 2 (opposing minimal paths): in_conflicts={fake_target in conf_c}, omitted={fake_target not in eff_c} -> caught={planted2_caught}")
    assert planted2_caught

    # --- Planted Error 3: Complex Portal residual agreement vs shuffled on K562 TRAIN ONLY ---
    fold = load_replogle_gears("replogle_k562_essential", seed=1, allow_test=False)
    Dr = fold.D_train_full - fold.D_train_full.mean(axis=0, keepdims=True)
    Dc = Dr - Dr.mean(axis=1, keepdims=True)
    Dc /= np.maximum(np.linalg.norm(Dc, axis=1, keepdims=True), 1e-12)
    R = Dc @ Dc.T
    g2i = {g: i for i, g in enumerate(fold.train_genes)}

    def mean_cpx_agreement(cpx_map):
        vals = []
        for cid, syms in cpx_map.items():
            idx = [g2i[g] for g in syms if g in g2i]
            if 3 <= len(idx) <= 100:
                k = len(idx)
                vals.append((R[np.ix_(idx, idx)].sum() - k) / (k * (k - 1)))
        return float(np.mean(vals)), len(vals)

    true_a, n_cpx = mean_cpx_agreement(ckg.complex_members)
    rng = np.random.default_rng(20261208)
    perm_genes = rng.permutation(fold.train_genes)
    remap = dict(zip(fold.train_genes, perm_genes))
    shuf_cpx = {cid: {remap.get(g, g) for g in syms} for cid, syms in ckg.complex_members.items()}
    shuf_a, _ = mean_cpx_agreement(shuf_cpx)
    planted3_caught = (true_a > 0.20) and (shuf_a < 0.05)
    print(f"  Planted Error 3 (complex residual agreement, K562 train, n_cpx={n_cpx}): true={true_a:.4f} vs shuffled={shuf_a:.4f} -> caught={planted3_caught}")
    assert planted3_caught

    # --- Planted Error 4: Disabling GO-Plus disconnects BOP1/NMD3/LSG1 from ribosomal subunit ---
    planted4_caught = (
        (e_bop1_obo.get(lsu) is None) and (e_bop1_gp.get(lsu) == -1)
        and (e_nmd3_obo.get(lsu) is None) and (e_nmd3_gp.get(lsu) == -1)
        and (e_lsg1_obo.get(rsub) is None) and (e_lsg1_gp.get(rsub) == -1)
    )
    print(f"  Planted Error 4 (disabling GO-Plus drops BOP1/NMD3/LSG1->ribosomal subunit bridges): caught={planted4_caught}")
    assert planted4_caught

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "stats": ckg.stats,
        "toy_genes": toy_report,
        "checks": {
            "torc1_polarity": {"RPTOR": e_rptor.get(torc1), "TSC2": e_tsc2.get(torc1)},
            "l_leucine_not_misclassified": "CHEBI:57427" not in e_rptor,
            "bop1_goplus_bridge_to_lsu": {"go_obo": e_bop1_obo.get(lsu), "go_plus": e_bop1_gp.get(lsu)},
            "nmd3_goplus_bridge_to_lsu": {"go_obo": e_nmd3_obo.get(lsu), "go_plus": e_nmd3_gp.get(lsu)},
            "lsg1_goplus_bridge_to_rsub": {"go_obo": e_lsg1_obo.get(rsub), "go_plus": e_lsg1_gp.get(rsub)},
            "planted1_corrupted_signs_caught": planted1_caught,
            "planted2_conflict_abstention_caught": planted2_caught,
            "planted3_complex_agreement_true": true_a,
            "planted3_complex_agreement_shuffled": shuf_a,
            "planted3_caught": planted3_caught,
            "planted4_goplus_bridge_ablation_caught": planted4_caught,
        },
    }, indent=2))
    print(f"\nALL TOY & PLANTED-ERROR CHECKS PASSED. Saved to {OUT}")


if __name__ == "__main__":
    main()
