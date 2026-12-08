"""Programmatically verify every GO, RO, BFO, ChEBI, PR, and Complex Portal identifier
and axiom count cited in the ISMB/ECCB 2027 manuscript against the pinned ontology files.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.ontology import OntologyCKG, _short_id, _to_curie

ROOT = Path("/home/leechuck/Documents/papers/causal-knowledge-graphs")
GO_2025 = ROOT / "data/go/go-plus-2025-10-10-elk.json"
GO_2023 = ROOT / "data/go/go-plus-2023-11-15-elk.json"
GAF = ROOT / "implementation/go_perturb/data/goa_human.gaf.gz"
CPX = ROOT / "data/complexes/complexportal_9606.tsv"
OMNI = ROOT / "data/omnipath_20261027/omnipath_interactions.tsv"

TARGET_IDS = [
    "BFO:0000050", "BFO:0000051", "BFO:0000066",
    "RO:0000057", "RO:0000087",
    "RO:0002211", "RO:0002212", "RO:0002213", "RO:0002629", "RO:0002630",
    "RO:0002215", "RO:0002216",
    "RO:0002588", "RO:0002590", "RO:0002592",
    "RO:0004008", "RO:0004009",
    "GO:0015934", "GO:0044391", "GO:0042254", "GO:0042273", "GO:0000027",
    "GO:0038202", "GO:0000502", "GO:0005840", "GO:0022625",
    "CHEBI:33697", "CHEBI:37565", "CHEBI:57427",
]


def inspect_release(path: Path, gaf_cutoff: str | None = None) -> dict:
    raw = json.loads(path.read_text())
    g = raw["graphs"][0]
    labels = {}
    for n in g.get("nodes", []):
        nid = n.get("id", "")
        if nid:
            curie = _to_curie(_short_id(nid))
            if n.get("lbl"):
                labels[curie] = n["lbl"]

    ldefs = g.get("logicalDefinitionAxioms", [])
    n_go_ldefs = sum(1 for x in ldefs if _to_curie(_short_id(x.get("definedClassId", ""))).startswith("GO:"))
    rel_counts = Counter()
    bridge_rel_counts = Counter()
    ext_ns = Counter()
    for x in ldefs:
        cid = _to_curie(_short_id(x.get("definedClassId", "")))
        if not cid.startswith("GO:"):
            continue
        for r in (x.get("restrictions") or []):
            p = _to_curie(_short_id(r.get("propertyId") or ""))
            v = _to_curie(_short_id(r.get("fillerId") or ""))
            if not p or not v or v in ("Thing", "Nothing"):
                continue
            rel_counts[p] += 1
            if v.startswith("GO:"):
                bridge_rel_counts[p] += 1
            else:
                ext_ns[v.split(":")[0]] += 1

    ckg = OntologyCKG.load(path, GAF, CPX, OMNI, gaf_date_cutoff=gaf_cutoff)
    verified = {tid: labels.get(tid, None) for tid in TARGET_IDS}
    # Concrete GO-Plus bridge examples for BOP1, NMD3, LSG1
    examples = {}
    for sym in ("BOP1", "NMD3", "LSG1", "RPL5", "RPL11", "PSMA1", "MTOR", "RPTOR", "TSC2", "GART"):
        dir_t = sorted(ckg.gene_go_direct.get(sym, ()))
        brs = []
        for t in dir_t:
            for rel, tgt in sorted(ckg.goplus_bridges.get(t, ())):
                brs.append({
                    "from_go": t,
                    "from_lbl": ckg.labels.get(t, ""),
                    "rel": _to_curie(rel),
                    "rel_lbl": labels.get(_to_curie(rel), ""),
                    "to_go": tgt,
                    "to_lbl": ckg.labels.get(tgt, ""),
                })
        examples[sym] = {
            "n_complexes": len(ckg.gene_complexes.get(sym, ())),
            "n_direct_go": len(dir_t),
            "bridges": brs[:10],
        }
    return {
        "file": str(path),
        "gaf_cutoff": gaf_cutoff,
        "ckg_stats": ckg.stats,
        "n_go_ldef_axioms": n_go_ldefs,
        "top_ldef_go_bridge_rels": bridge_rel_counts.most_common(15),
        "ext_ldef_namespaces": ext_ns.most_common(10),
        "verified_ids": verified,
        "examples": examples,
    }


def main():
    out = {
        "go_plus_2025": inspect_release(GO_2025, None),
        "go_plus_2023": inspect_release(GO_2023, "20231231"),
    }
    outp = PKG_DIR / "results/verified_ontology_ids.json"
    outp.write_text(json.dumps(out, indent=2))
    print("=== VERIFIED IDENTIFIERS (go-plus-2025-10-10) ===")
    for k, v in out["go_plus_2025"]["verified_ids"].items():
        print(f"  {k:15s} -> {v}")
    print("\n=== GO-Plus 2025 vs 2023 STATS ===")
    print("  2025:", out["go_plus_2025"]["ckg_stats"], "go_ldefs=", out["go_plus_2025"]["n_go_ldef_axioms"])
    print("  2023:", out["go_plus_2023"]["ckg_stats"], "go_ldefs=", out["go_plus_2023"]["n_go_ldef_axioms"])
    print("\n=== SAMPLE RIBOSOME BRIDGES (BOP1 / NMD3 / LSG1) ===")
    for sym in ("BOP1", "NMD3", "LSG1"):
        ex = out["go_plus_2025"]["examples"][sym]
        print(f"  {sym} (cpx={ex['n_complexes']}):")
        for b in ex["bridges"][:5]:
            print(f"    {b['from_go']} ({b['from_lbl']}) --[{b['rel']} {b['rel_lbl']}]--> {b['to_go']} ({b['to_lbl']})")
    print(f"\nSaved to {outp}")


if __name__ == "__main__":
    main()
