"""Ontology-typed knowledge graph built from GO-Plus OWL logical definitions,
Complex Portal, and optional OmniPath signed protein interactions.

Separates relations into three semantic classes:
  1. Constitutive & definitional bridges:
     - Complex Portal subunits -> macromolecular complex
     - part_of (BFO_0000050), occurs_in (BFO_0000066), has_part (BFO_0000051)
     - GO-Plus EquivalentClasses BP<->CC<->MF bridges:
       results_in_assembly_of (RO_0002588), results_in_organization_of (RO_0002592),
       results_in_disassembly_of (RO_0002590), capable_of (RO_0002215),
       capable_of_part_of (RO_0002216), has_primary_input[GO] (RO_0004009),
       has_target_start_location (RO_0002338), has_target_end_location (RO_0002339),
       results_in_transport_across (RO_0002342), results_in_transport_along (RO_0002341)
     - GO-Plus cross-ontology external definitions (ChEBI, PR, CL, UBERON, SO) +
       has_participant (RO_0000057) + ChEBI has_role (RO_0000087)
  2. Taxonomic subsumptions (is_a):
     - GO-to-GO is_a hierarchy (excluding owl#Thing)
     - External ontology is_a hierarchy (ChEBI/PR/CL/UBERON)
  3. Directed regulatory mechanisms:
     - positively_regulates (RO_0002213, +1), directly_positively_regulates (RO_0002629, +1)
     - negatively_regulates (RO_0002212, -1), directly_negatively_regulates (RO_0002630, -1)
     - GO-Plus structural bridges (assembly/organization/capable_of/GO-input -> +1)
     - Genus-aware ChEBI metabolic/transport polarity in GO-Plus definitions:
       has_primary_output / has_output / imports (+1 -> -1 under knockdown)
       exports / catabolic has_primary_input (-1 -> +1 under knockdown)
     - Optional OmniPath consensus signed directed protein interactions
"""
from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

# Relation Ontology (RO) / BFO short IDs used in GO-Plus OBO Graphs JSON
REL_PART_OF = "BFO_0000050"
REL_HAS_PART = "BFO_0000051"
REL_OCCURS_IN = "BFO_0000066"
REL_HAS_PARTICIPANT = "RO_0000057"
REL_HAS_ROLE = "RO_0000087"
REL_REGULATES = "RO_0002211"
REL_NEG_REG = "RO_0002212"
REL_POS_REG = "RO_0002213"
REL_DIR_POS_REG = "RO_0002629"
REL_DIR_NEG_REG = "RO_0002630"
REL_CAPABLE_OF = "RO_0002215"
REL_CAPABLE_OF_PART_OF = "RO_0002216"
REL_HAS_INPUT = "RO_0002233"
REL_HAS_OUTPUT = "RO_0002234"
REL_TRANSPORTS = "RO_0002313"
REL_START_LOC = "RO_0002338"
REL_END_LOC = "RO_0002339"
REL_IMPORTS = "RO_0002340"
REL_TRANSPORT_ALONG = "RO_0002341"
REL_TRANSPORT_ACROSS = "RO_0002342"
REL_EXPORTS = "RO_0002345"
REL_ASSEMBLY_OF = "RO_0002588"
REL_DISASSEMBLY_OF = "RO_0002590"
REL_ORG_OF = "RO_0002592"
REL_HAS_PRIM_IN_OR_OUT = "RO_0004007"
REL_HAS_PRIM_OUT = "RO_0004008"
REL_HAS_PRIM_IN = "RO_0004009"

# Signed regulatory & metabolic mechanisms
REG_POS_RELS = {REL_POS_REG, REL_DIR_POS_REG}
REG_NEG_RELS = {REL_NEG_REG, REL_DIR_NEG_REG}
CHEM_POS_RELS = {REL_HAS_PRIM_OUT, REL_HAS_OUTPUT, REL_IMPORTS}
CHEM_NEG_RELS = {REL_EXPORTS}
CHEM_INPUT_RELS = {REL_HAS_PRIM_IN, REL_HAS_INPUT}
CATABOLIC_GENERA = {"GO:0009056", "GO:0044248", "GO:1901575", "GO:0044282", "GO:0016054"}

# GO-Plus BP<->CC<->MF logical-definition bridge relations (ABSENT from go.obo!)
GOPLUS_BRIDGE_RELS = {
    REL_ASSEMBLY_OF,
    REL_ORG_OF,
    REL_DISASSEMBLY_OF,
    REL_CAPABLE_OF,
    REL_CAPABLE_OF_PART_OF,
    REL_HAS_PRIM_IN,
    REL_START_LOC,
    REL_END_LOC,
    REL_TRANSPORT_ACROSS,
    REL_TRANSPORT_ALONG,
}
# Strong causal bridge relations whose loss under knockdown lowers functional target complex/activity
GOPLUS_CAUSAL_BRIDGE_POS = {
    REL_ASSEMBLY_OF,
    REL_ORG_OF,
    REL_DISASSEMBLY_OF,  # recycling/disassembly loss stalls pathway (measured +0.088 on K562 train)
    REL_CAPABLE_OF,
    REL_HAS_PRIM_IN,
}

# Frozen CKG-Pert v1.0 sharp GO-Plus BP<->CC<->MF bridge relations (excluding generic localization hubs)
SHARP_BRIDGE_RELS = {
    REL_ASSEMBLY_OF,
    REL_ORG_OF,
    REL_DISASSEMBLY_OF,
    REL_CAPABLE_OF,
    REL_CAPABLE_OF_PART_OF,
    REL_HAS_PRIM_IN,
}
GENERIC_SKIP_GO = {
    "GO:0005575", "GO:0008150", "GO:0003674", "GO:0110165",
    "GO:0005622", "GO:0005634", "GO:0005737", "GO:0005829",
    "GO:0005654", "GO:0016020", "GO:0005886", "GO:0005576", "GO:0005615",
}
CKG_V1_BLOCKS = [
    "complex",
    "goplus_enriched_dir",
    "part_of",
    "tax_go",
    "goplus_sharp_bridge",
    "reg1_goplus_unsigned",
    "goplus_ext",
]
OWL_RO_5BLOCKS = [
    "complex",
    "owl_go_cpx_bridged",
    "gaf_bp_up",
    "gaf_mf",
    "gaf_loc",
]
CPX_ROOT_GO = "GO:0032991"  # protein-containing complex
CPX_BRIDGE_PROPS = {
    REL_ASSEMBLY_OF,
    REL_DISASSEMBLY_OF,
    REL_ORG_OF,
    REL_HAS_PRIM_IN,
    REL_END_LOC,
    REL_PART_OF,
    REL_HAS_PART,
}
GO_OBO_V1_BLOCKS = [
    "complex",
    "direct_go",
    "part_of",
    "tax_go",
    "reg1_go_unsigned",
]


def _short_id(iri: str) -> str:
    if not iri:
        return ""
    tok = iri.rsplit("/", 1)[-1]
    if "#" in tok:
        tok = tok.rsplit("#", 1)[-1]
    return tok


def _to_curie(short: str) -> str:
    if short.startswith("GO_"):
        return "GO:" + short[3:]
    if "_" in short:
        p, r = short.split("_", 1)
        if p.isalpha() and r.isdigit():
            return f"{p}:{r}"
    return short


@dataclass
class OntologyCKG:
    """Compiled ontology-typed CKG over GO-Plus + Complex Portal + optional OmniPath."""

    labels: Dict[str, str] = field(default_factory=dict)
    # Taxonomic is_a edges separated by GO vs external ontologies (ChEBI/PR/CL/UBERON)
    isa_go: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    isa_ext: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    # Constitutive edges (go.obo-level)
    part_of: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    occurs_in: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    # Signed regulatory edges from go.obo-level (positively/negatively_regulates)
    mech_go_reg: Dict[str, Set[Tuple[str, int]]] = field(default_factory=lambda: defaultdict(set))
    # GO-Plus-ONLY signed edges (direct pos/neg reg, assembly/capability bridges, genus-aware ChEBI)
    mech_goplus: Dict[str, Set[Tuple[str, int]]] = field(default_factory=lambda: defaultdict(set))
    # GO-Plus-ONLY BP<->CC<->MF logical definition bridges: GO_term -> set of (rel_short, target_GO)
    goplus_bridges: Dict[str, Set[Tuple[str, str]]] = field(default_factory=lambda: defaultdict(set))
    # GO-Plus logical definitions: GO:id -> list of (rel_short, filler_curie, genus_curies)
    ldefs: Dict[str, List[Tuple[str, str, Tuple[str, ...]]]] = field(default_factory=lambda: defaultdict(list))
    # GO-Plus has_participant (GO -> external) and ChEBI has_role (CHEBI -> CHEBI role)
    go_participants: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    chebi_roles: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    # Gene annotations: gene_symbol -> set of direct GO:ids (and GAF 2.2 RO qualifier partitions)
    gene_go_direct: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    gene_gaf_partof: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    gene_gaf_bp: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    gene_gaf_mf: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    gene_gaf_up: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    gene_gaf_loc: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    # Complex Portal: complex_id -> set of gene_symbols, complex-level GO annotations, and inverse
    complex_members: Dict[str, Set[str]] = field(default_factory=dict)
    cpx_go_annots: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    gene_complexes: Dict[str, Set[str]] = field(default_factory=lambda: defaultdict(set))
    # Optional OmniPath signed directed interactions
    omnipath_out: Dict[str, Set[Tuple[str, int]]] = field(default_factory=lambda: defaultdict(set))
    omnipath_in: Dict[str, Set[Tuple[str, int]]] = field(default_factory=lambda: defaultdict(set))
    # Summary counts
    stats: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        go_plus_elk_json: Path,
        gaf_gz: Path,
        complex_portal_tsv: Path,
        omnipath_tsv: Optional[Path] = None,
        gaf_date_cutoff: Optional[str] = None,
        exclude_evidence: Tuple[str, ...] = ("ND",),
        include_ldefs: bool = True,
    ) -> "OntologyCKG":
        ckg = cls()
        raw = json.loads(Path(go_plus_elk_json).read_text())
        graph = raw["graphs"][0]

        for node in graph.get("nodes", []):
            nid = node.get("id", "")
            if not nid:
                continue
            curie = _to_curie(_short_id(nid))
            if node.get("lbl"):
                ckg.labels[curie] = node["lbl"]

        n_isa_go = 0
        n_isa_ext = 0
        n_part = 0
        n_occ = 0
        n_reg = 0
        n_partic = 0
        n_roles = 0

        for edge in graph.get("edges", []):
            sub = _to_curie(_short_id(edge.get("sub", "")))
            obj = _to_curie(_short_id(edge.get("obj", "")))
            pred_raw = edge.get("pred", "")
            pred = _short_id(pred_raw)
            if not sub or not obj or sub == obj or obj in ("Thing", "Nothing"):
                continue

            if pred_raw == "is_a" or pred == "subClassOf":
                if sub.startswith("GO:") and obj.startswith("GO:"):
                    ckg.isa_go[sub].add(obj)
                    n_isa_go += 1
                else:
                    ckg.isa_ext[sub].add(obj)
                    n_isa_ext += 1
            elif pred == REL_PART_OF:
                ckg.part_of[sub].add(obj)
                n_part += 1
            elif pred == REL_OCCURS_IN:
                ckg.occurs_in[sub].add(obj)
                n_occ += 1
            elif pred == REL_POS_REG:
                ckg.mech_go_reg[sub].add((obj, +1))
                n_reg += 1
            elif pred == REL_NEG_REG:
                ckg.mech_go_reg[sub].add((obj, -1))
                n_reg += 1
            elif pred == REL_DIR_POS_REG:
                ckg.mech_goplus[sub].add((obj, +1))
            elif pred == REL_DIR_NEG_REG:
                ckg.mech_goplus[sub].add((obj, -1))
            elif pred == REL_HAS_PARTICIPANT and sub.startswith("GO:") and not obj.startswith("GO:"):
                ckg.go_participants[sub].add(obj)
                n_partic += 1
            elif pred == REL_HAS_ROLE and sub.startswith("CHEBI:") and obj.startswith("CHEBI:"):
                ckg.chebi_roles[sub].add(obj)
                n_roles += 1

        n_ldef_restr = 0
        n_bridges = 0
        n_ext_ldef = 0
        for ldef in (graph.get("logicalDefinitionAxioms", []) if include_ldefs else []):
            cid = _to_curie(_short_id(ldef.get("definedClassId", "")))
            if not cid.startswith("GO:"):
                continue
            genera = tuple(_to_curie(_short_id(g)) for g in (ldef.get("genusIds") or []) if g)
            is_catabolic = any(
                g in CATABOLIC_GENERA or "catabolic" in ckg.labels.get(g, "").lower()
                for g in genera
            )
            for r in (ldef.get("restrictions") or []):
                if not r:
                    continue
                p = _short_id(r.get("propertyId") or "")
                v = _to_curie(_short_id(r.get("fillerId") or ""))
                if not p or not v or v in ("Thing", "Nothing"):
                    continue
                ckg.ldefs[cid].append((p, v, genera))
                n_ldef_restr += 1

                if v.startswith("GO:"):
                    if p == REL_PART_OF:
                        ckg.part_of[cid].add(v)
                    elif p == REL_OCCURS_IN:
                        ckg.occurs_in[cid].add(v)
                    elif p == REL_POS_REG:
                        ckg.mech_go_reg[cid].add((v, +1))
                    elif p == REL_NEG_REG:
                        ckg.mech_go_reg[cid].add((v, -1))
                    elif p == REL_DIR_POS_REG:
                        ckg.mech_goplus[cid].add((v, +1))
                    elif p == REL_DIR_NEG_REG:
                        ckg.mech_goplus[cid].add((v, -1))
                    if p in GOPLUS_BRIDGE_RELS:
                        ckg.goplus_bridges[cid].add((p, v))
                        n_bridges += 1
                    if p in GOPLUS_CAUSAL_BRIDGE_POS:
                        ckg.mech_goplus[cid].add((v, +1))
                else:
                    n_ext_ldef += 1
                    if p in CHEM_POS_RELS:
                        ckg.mech_goplus[cid].add((v, +1))
                    elif p in CHEM_NEG_RELS or (p in CHEM_INPUT_RELS and is_catabolic):
                        ckg.mech_goplus[cid].add((v, -1))

        # Load human GAF with optional temporal cutoff (YYYYMMDD)
        up2sym: Dict[str, str] = {}
        n_gaf_kept = 0
        n_gaf_date_skipped = 0
        with gzip.open(gaf_gz, "rt") as fh:
            for line in fh:
                if line.startswith("!"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 14:
                    continue
                up2sym[f[1]] = f[2]
                if "NOT" in f[3]:
                    continue
                if f[6] in exclude_evidence:
                    continue
                if gaf_date_cutoff is not None and f[13] > gaf_date_cutoff:
                    n_gaf_date_skipped += 1
                    continue
                ckg.gene_go_direct[f[2]].add(f[4])
                qual = f[3]
                if "part_of" in qual:
                    ckg.gene_gaf_partof[f[2]].add(f[4])
                elif "involved_in" in qual:
                    ckg.gene_gaf_bp[f[2]].add(f[4])
                elif "enables" in qual or "contributes_to" in qual:
                    ckg.gene_gaf_mf[f[2]].add(f[4])
                elif "acts_upstream_of" in qual:
                    ckg.gene_gaf_up[f[2]].add(f[4])
                else:
                    ckg.gene_gaf_loc[f[2]].add(f[4])
                n_gaf_kept += 1

        # Load Complex Portal
        with open(complex_portal_tsv) as fh:
            hdr = fh.readline().rstrip("\n").split("\t")
            i_exp = hdr.index("Expanded participant list")
            i_go = hdr.index("Go Annotations") if "Go Annotations" in hdr else -1
            for line in fh:
                f = line.rstrip("\n").split("\t")
                ups = [re.sub(r"[-(].*$", "", p) for p in f[i_exp].split("|") if p]
                syms = {up2sym[u] for u in ups if u in up2sym}
                if len(syms) >= 2:
                    cid = "CPX:" + f[0]
                    ckg.complex_members[cid] = syms
                    ckg.labels[cid] = f[1]
                    for s in syms:
                        ckg.gene_complexes[s].add(cid)
                    if i_go >= 0 and len(f) > i_go:
                        for m in re.finditer(r"(GO:\d{7})", f[i_go]):
                            gt = m.group(1)
                            if gt not in GENERIC_SKIP_GO and gt != CPX_ROOT_GO:
                                ckg.cpx_go_annots[cid].add(gt)

        # Optional OmniPath consensus signed directed protein interactions
        n_omni = 0
        if omnipath_tsv is not None and Path(omnipath_tsv).exists():
            with open(omnipath_tsv) as fh:
                hdr = fh.readline().rstrip("\n").split("\t")
                i_src = hdr.index("source_genesymbol")
                i_tgt = hdr.index("target_genesymbol")
                i_dir = hdr.index("consensus_direction")
                i_pos = hdr.index("consensus_stimulation")
                i_neg = hdr.index("consensus_inhibition")
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    if f[i_dir] != "True":
                        continue
                    pos = f[i_pos] == "True"
                    neg = f[i_neg] == "True"
                    if pos == neg:
                        continue
                    sgn = +1 if pos else -1
                    s, t = f[i_src], f[i_tgt]
                    if s and t and s != t:
                        ckg.omnipath_out[s].add((t, sgn))
                        ckg.omnipath_in[t].add((s, sgn))
                        n_omni += 1

        ckg.stats = {
            "n_nodes": len(ckg.labels),
            "n_isa_go": n_isa_go,
            "n_isa_ext": n_isa_ext,
            "n_part_of": n_part,
            "n_occurs_in": n_occ,
            "n_go_reg_edges": n_reg,
            "n_ldef_restrictions": n_ldef_restr,
            "n_goplus_bridges": n_bridges,
            "n_goplus_ext_ldef": n_ext_ldef,
            "n_go_participants": n_partic,
            "n_chebi_roles": n_roles,
            "n_gaf_kept": n_gaf_kept,
            "n_gaf_date_skipped": n_gaf_date_skipped,
            "n_complexes": len(ckg.complex_members),
            "n_omnipath_signed": n_omni,
        }
        return ckg

    def transitive_closure(self, rel_map: Dict[str, Set[str]], seeds: Iterable[str], max_depth: int = 10) -> Set[str]:
        seen: Set[str] = set()
        frontier = set(seeds)
        for _ in range(max_depth):
            nxt: Set[str] = set()
            for u in frontier:
                for p in rel_map.get(u, ()):
                    if p not in seen and p not in seeds:
                        nxt.add(p)
            seen |= nxt
            if not nxt:
                break
            frontier = nxt
        return seen

    def early_response_knockdown(
        self,
        gene: str,
        max_mech_steps: int = 1,
        include_goplus: bool = True,
    ) -> Tuple[Dict[str, int], Set[str]]:
        """Early-response qualitative sign propagation on the ontology graph for gene knockdown.

        Definitions (complex membership, direct functional involvement, part_of)
        cost 0 steps and carry change immediately (-1 under knockdown).
        Signed mechanisms (positively_regulates +1, negatively_regulates -1; and when
        include_goplus=True: GO-Plus direct pos/neg reg, assembly/capability bridges,
        genus-aware ChEBI output/catabolic-input) cost 1 step and multiply signs.
        Where minimal paths of both signs reach a node, the calculus ABSTAINS.
        """
        order0_entities: Set[str] = set()
        order0_entities |= self.gene_complexes.get(gene, set())
        direct_terms = self.gene_go_direct.get(gene, set())
        order0_entities |= direct_terms
        order0_entities |= self.transitive_closure(self.part_of, direct_terms, max_depth=6)

        reached: Dict[str, Tuple[int, Set[int]]] = {e: (0, {-1}) for e in order0_entities}
        frontier = {e: {-1} for e in order0_entities}
        for step in range(1, max_mech_steps + 1):
            next_signs: Dict[str, Set[int]] = defaultdict(set)
            for u, signs in frontier.items():
                edges = self.mech_go_reg.get(u, set())
                if include_goplus:
                    edges = edges | self.mech_goplus.get(u, set())
                for tgt, edge_sgn in edges:
                    for s in signs:
                        prod = s * edge_sgn
                        next_signs[tgt].add(prod)
                        for whole in self.transitive_closure(self.part_of, {tgt}, max_depth=4):
                            next_signs[whole].add(prod)
            new_frontier: Dict[str, Set[int]] = {}
            for node, signs in next_signs.items():
                if node not in reached:
                    reached[node] = (step, set(signs))
                    new_frontier[node] = set(signs)
            frontier = new_frontier
            if not frontier:
                break

        signed_effects: Dict[str, int] = {}
        conflicts: Set[str] = set()
        for node, (_cost, signs) in reached.items():
            if len(signs) == 1:
                signed_effects[node] = next(iter(signs))
            else:
                conflicts.add(node)
        return signed_effects, conflicts

    def extract_typed_gene_features(
        self,
        genes: List[str],
        signed: bool = True,
    ) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Extract cleanly separated, semantically typed feature blocks per gene.

        Blocks (ordered so go.obo vs GO-Plus logical definitions can be ablated cleanly):
          go.obo + Complex Portal blocks:
            - complex: Complex Portal constitutive subunits
            - direct_go: direct GO annotations
            - part_of: constitutive part_of + occurs_in closure
            - tax_go: GO-to-GO is_a ancestors (taxonomic subsumptions)
            - mech_go: Theorem 2 early-response signed consequences using go.obo reg edges ONLY
          GO-Plus logical-definition blocks (100% absent from go.obo!):
            - goplus_bridge: unified BP<->CC<->MF bridge target space (links e.g. ribosome assembly
              & nuclear export factors directly onto the same CC complex target node as its subunits!)
            - mech_goplus: Theorem 2 early-response signed consequences INCLUDING GO-Plus bridges,
              direct_pos/neg_reg, and genus-aware ChEBI metabolic polarity
            - goplus_ext: GO-Plus cross-ontology external fillers (ChEBI/PR/CL/UBERON/SO) +
              has_participant (RO_0000057) + ChEBI has_role (RO_0000087)
            - goplus_chebi_signed: genus-aware signed ChEBI output/import vs catabolic-input/export
          Signaling block:
            - omnipath: signed directed OmniPath 1-hop neighborhood
        """
        block_names = (
            "complex",
            "direct_go",
            "part_of",
            "tax_go",
            "mech_go",
            "goplus_bridge",
            "mech_goplus",
            "goplus_ext",
            "goplus_chebi_signed",
            "omnipath",
        )
        blocks: Dict[str, Dict[str, Dict[str, float]]] = {k: {} for k in block_names}

        # Collect the set of GO terms that serve as GO-Plus bridge targets (so we only place
        # direct/constitutive members on actual bridge target nodes, keeping goplus_bridge compact!)
        bridge_targets: Set[str] = {tgt for pairs in self.goplus_bridges.values() for _, tgt in pairs}

        for g in genes:
            dir_t = self.gene_go_direct.get(g, set())
            blocks["complex"][g] = {c: 1.0 for c in self.gene_complexes.get(g, set())}
            blocks["direct_go"][g] = {t: 1.0 for t in dir_t}

            # Constitutive part_of + occurs_in
            po = self.transitive_closure(self.part_of, dir_t, max_depth=6)
            occ = {cc for t in (dir_t | po) for cc in self.occurs_in.get(t, set())}
            blocks["part_of"][g] = {**{t: 1.0 for t in po}, **{f"OCC:{cc}": 1.0 for cc in occ}}

            # Taxonomic GO is_a
            go_anc = self.transitive_closure(self.isa_go, dir_t, max_depth=10)
            blocks["tax_go"][g] = {t: 1.0 for t in go_anc}

            # Early-response mechanisms: go.obo-only vs full GO-Plus
            eff_go, _ = self.early_response_knockdown(g, max_mech_steps=1, include_goplus=False)
            eff_gp, _ = self.early_response_knockdown(g, max_mech_steps=1, include_goplus=True)
            if signed:
                blocks["mech_go"][g] = {f"ER:{k}": float(v) for k, v in eff_go.items()}
                blocks["mech_goplus"][g] = {f"ER:{k}": float(v) for k, v in eff_gp.items()}
            else:
                blocks["mech_go"][g] = {f"ER:{k}": 1.0 for k in eff_go}
                blocks["mech_goplus"][g] = {f"ER:{k}": 1.0 for k in eff_gp}

            # GO-Plus BP<->CC<->MF bridge target alignment:
            # Put BOTH genes directly/constitutively in bridge target T AND genes acting on T via
            # GO-Plus logical definitions (results_in_assembly_of, capable_of, transport, etc.)
            # onto the SAME feature BR:<T> (plus its part_of wholes that are bridge targets)!
            br_d: Dict[str, float] = {}
            const_terms = dir_t | po
            # Exclude top-level root/generic CC/BP/MF terms from bridge nodes
            skip_roots = {"GO:0005575", "GO:0008150", "GO:0003674", "GO:0110165", "GO:0005622"}
            const_anc2 = self.transitive_closure(self.isa_go, const_terms, max_depth=2)
            for t in const_terms:
                if t in bridge_targets and t not in skip_roots:
                    br_d[f"BR:{t}"] = 1.0
            for t in const_anc2:
                if t in bridge_targets and t not in skip_roots:
                    br_d[f"BR:{t}"] = max(br_d.get(f"BR:{t}", 0.0), 0.8)
            # Also walk GO-Plus bridges from gene's direct + taxonomic GO terms (1 hop of is_a)
            # so specific assembly terms (e.g. maturation of LSU-rRNA -> ribosome assembly) also bridge
            near_terms = dir_t | po | {p for t in dir_t for p in self.isa_go.get(t, ())}
            for t in near_terms:
                for rel, tgt in self.goplus_bridges.get(t, ()):
                    br_d[f"BR:{tgt}"] = max(br_d.get(f"BR:{tgt}", 0.0), 1.0)
                    br_d[f"BR_REL:{rel}:{tgt}"] = 1.0
                    # Also connect to constitutive part_of wholes of target (e.g. ribosome)
                    for wh in self.part_of.get(tgt, ()):
                        if wh in bridge_targets:
                            br_d[f"BR:{wh}"] = max(br_d.get(f"BR:{wh}", 0.0), 0.7)
            blocks["goplus_bridge"][g] = br_d

            # GO-Plus cross-ontology external definitions (ChEBI/PR/CL/UBERON/SO + has_participant + ChEBI roles)
            gp_ext: Dict[str, float] = {}
            gp_chem: Dict[str, float] = {}
            for t in dir_t:
                for p_ent in self.go_participants.get(t, ()):
                    gp_ext[f"PARTIC:{p_ent}"] = 1.0
                    for role in self.chebi_roles.get(p_ent, ()):
                        gp_ext[f"ROLE:{role}"] = max(gp_ext.get(f"ROLE:{role}", 0.0), 0.7)
                for rel, filler, genera in self.ldefs.get(t, []):
                    if not filler.startswith("GO:"):
                        gp_ext[f"LDEF:{rel}:{filler}"] = 1.0
                        gp_ext[f"FILL:{filler}"] = 1.0
                        for role in self.chebi_roles.get(filler, ()):
                            gp_ext[f"ROLE:{role}"] = max(gp_ext.get(f"ROLE:{role}", 0.0), 0.7)
                        is_cat = any(
                            gn in CATABOLIC_GENERA or "catabolic" in self.labels.get(gn, "").lower()
                            for gn in genera
                        )
                        if rel in CHEM_POS_RELS:
                            val = -1.0 if signed else 1.0
                            gp_chem[f"CHEM:{filler}"] = gp_chem.get(f"CHEM:{filler}", 0.0) + val
                        elif rel in CHEM_NEG_RELS or (rel in CHEM_INPUT_RELS and is_cat):
                            val = +1.0 if signed else 1.0
                            gp_chem[f"CHEM:{filler}"] = gp_chem.get(f"CHEM:{filler}", 0.0) + val
            blocks["goplus_ext"][g] = gp_ext
            blocks["goplus_chebi_signed"][g] = gp_chem

            # OmniPath signed 1-hop neighborhood
            op_d: Dict[str, float] = {}
            for tgt, sgn in self.omnipath_out.get(g, set()):
                op_d[f"OP_OUT:{tgt}"] = float(-sgn if signed else 1.0)
            for src, sgn in self.omnipath_in.get(g, set()):
                op_d[f"OP_IN:{src}"] = float(-sgn if signed else 1.0)
            blocks["omnipath"][g] = op_d

        return blocks

    def extract_ckg_v1_blocks(self, genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Frozen CKG-Pert v1.0 ontology block extractor (CONFIRMATORY_CONTRACT.json v1.0.0).

        Returns the 7 frozen CKG-Pert v1.0 blocks plus ablation & flat comparators:
          - complex, direct_go, goplus_enriched_dir, part_of, tax_go
          - goplus_sharp_bridge, reg1_go_unsigned, reg1_go_signed,
            reg1_goplus_unsigned, reg1_goplus_signed, goplus_ext
          - untyped_go (direct_go + part_of + tax_go)
          - flat_all_obo, flat_all_goplus (identical materialized facts, NO block separation)
        """
        sharp_targets = {
            tgt
            for pairs in self.goplus_bridges.values()
            for rel, tgt in pairs
            if rel in SHARP_BRIDGE_RELS and tgt not in GENERIC_SKIP_GO
        }
        blks: Dict[str, Dict[str, Dict[str, float]]] = {
            k: {} for k in (
                "complex",
                "direct_go",
                "part_of",
                "tax_go",
                "reg1_go_signed",
                "reg1_go_unsigned",
                "goplus_sharp_bridge",
                "goplus_enriched_dir",
                "reg1_goplus_signed",
                "reg1_goplus_unsigned",
                "goplus_ext",
                "untyped_go",
                "flat_all_obo",
                "flat_all_goplus",
                "flat_concat_goplus",
                "flat_non_cpx_goplus",
            )
        }

        for g in genes:
            dir_t = self.gene_go_direct.get(g, set())
            po = self.transitive_closure(self.part_of, dir_t, max_depth=6)
            occ = {cc for t in (dir_t | po) for cc in self.occurs_in.get(t, set())}
            go_anc = self.transitive_closure(self.isa_go, dir_t, max_depth=10)

            cpx_d = {c: 1.0 for c in self.gene_complexes.get(g, set())}
            dir_d = {t: 1.0 for t in dir_t}
            po_d = {**{t: 1.0 for t in po}, **{f"OCC:{cc}": 1.0 for cc in occ}}
            tax_d = {t: 1.0 for t in go_anc}

            const_t = dir_t | po
            r1_go_s: Dict[str, float] = {}
            r1_go_u: Dict[str, float] = {}
            for t in const_t:
                for tgt, sgn in self.mech_go_reg.get(t, ()):
                    val = float(-sgn)
                    if tgt in r1_go_s and r1_go_s[tgt] != val:
                        r1_go_s[tgt] = 0.0
                    else:
                        r1_go_s[tgt] = val
                    r1_go_u[tgt] = 1.0

            br_d: Dict[str, float] = {}
            const_anc2 = self.transitive_closure(self.isa_go, const_t, max_depth=2)
            for t in const_t:
                if t in sharp_targets:
                    br_d[f"BR:{t}"] = 1.0
            for t in const_anc2:
                if t in sharp_targets:
                    br_d[f"BR:{t}"] = max(br_d.get(f"BR:{t}", 0.0), 0.8)
            near_t = const_t | {p for t in dir_t for p in self.isa_go.get(t, ())}
            gp_added_targets: Dict[str, float] = {}
            for t in near_t:
                for rel, tgt in self.goplus_bridges.get(t, ()):
                    if rel in SHARP_BRIDGE_RELS and tgt not in GENERIC_SKIP_GO:
                        br_d[f"BR:{tgt}"] = max(br_d.get(f"BR:{tgt}", 0.0), 1.0)
                        gp_added_targets[tgt] = max(gp_added_targets.get(tgt, 0.0), 0.85)
                        for wh in self.part_of.get(tgt, ()):
                            if wh in sharp_targets:
                                br_d[f"BR:{wh}"] = max(br_d.get(f"BR:{wh}", 0.0), 0.7)
                                gp_added_targets[wh] = max(gp_added_targets.get(wh, 0.0), 0.6)

            enr_dir = dict(dir_d)
            for tgt, wv in gp_added_targets.items():
                enr_dir[tgt] = max(enr_dir.get(tgt, 0.0), wv)

            r1_gp_s = dict(r1_go_s)
            r1_gp_u = dict(r1_go_u)
            for t in const_t:
                for tgt, sgn in self.mech_goplus.get(t, ()):
                    if tgt in GENERIC_SKIP_GO:
                        continue
                    val = float(-sgn)
                    if tgt in r1_gp_s and r1_gp_s[tgt] != val:
                        r1_gp_s[tgt] = 0.0
                    else:
                        r1_gp_s[tgt] = val
                    r1_gp_u[tgt] = 1.0

            ext_d: Dict[str, float] = {}
            for t in dir_t:
                for pe in self.go_participants.get(t, ()):
                    ext_d[f"EXT:{pe}"] = 1.0
                    for role in self.chebi_roles.get(pe, ()):
                        ext_d[f"ROLE:{role}"] = max(ext_d.get(f"ROLE:{role}", 0.0), 0.7)
                for rel, fil, _ in self.ldefs.get(t, []):
                    if not fil.startswith("GO:"):
                        ext_d[f"EXT:{fil}"] = 1.0
                        for role in self.chebi_roles.get(fil, ()):
                            ext_d[f"ROLE:{role}"] = max(ext_d.get(f"ROLE:{role}", 0.0), 0.7)

            blks["complex"][g] = cpx_d
            blks["direct_go"][g] = dir_d
            blks["part_of"][g] = po_d
            blks["tax_go"][g] = tax_d
            blks["reg1_go_signed"][g] = {k: v for k, v in r1_go_s.items() if v != 0.0}
            blks["reg1_go_unsigned"][g] = r1_go_u
            blks["goplus_sharp_bridge"][g] = br_d
            blks["goplus_enriched_dir"][g] = enr_dir
            blks["reg1_goplus_signed"][g] = {k: v for k, v in r1_gp_s.items() if v != 0.0}
            blks["reg1_goplus_unsigned"][g] = r1_gp_u
            blks["goplus_ext"][g] = ext_d
            blks["untyped_go"][g] = {**dir_d, **po_d, **tax_d}

        # Align direct/constitutive members of regulated processes into reg1 blocks
        reg_targets_go = {k for d in blks["reg1_go_unsigned"].values() for k in d}
        reg_targets_gp = {k for d in blks["reg1_goplus_unsigned"].values() for k in d}
        for g in genes:
            dir_t = self.gene_go_direct.get(g, set())
            const_t = dir_t | self.transitive_closure(self.part_of, dir_t, max_depth=4)
            for t in const_t:
                if t in reg_targets_go:
                    if t not in blks["reg1_go_signed"][g]:
                        blks["reg1_go_signed"][g][t] = -1.0
                    blks["reg1_go_unsigned"][g][t] = 1.0
                if t in reg_targets_gp:
                    if t not in blks["reg1_goplus_signed"][g]:
                        blks["reg1_goplus_signed"][g][t] = -1.0
                    blks["reg1_goplus_unsigned"][g][t] = 1.0

            # Build flat comparators AFTER alignment so they carry the EXACT same materialized facts!
            blks["flat_all_obo"][g] = {
                **blks["complex"][g],
                **blks["direct_go"][g],
                **blks["part_of"][g],
                **blks["tax_go"][g],
                **{f"R:{k}": v for k, v in blks["reg1_go_unsigned"][g].items()},
            }
            blks["flat_all_goplus"][g] = {
                **blks["complex"][g],
                **blks["goplus_enriched_dir"][g],
                **blks["part_of"][g],
                **blks["tax_go"][g],
                **blks["goplus_sharp_bridge"][g],
                **blks["goplus_ext"][g],
                **{f"R:{k}": v for k, v in blks["reg1_goplus_unsigned"][g].items()},
            }
            # Non-overwriting prefixed concatenation of the exact 7 CKG blocks (zero key collisions)
            flat_cat: Dict[str, float] = {}
            flat_non_cpx: Dict[str, float] = {}
            for bname in CKG_V1_BLOCKS:
                for fk, fv in blks[bname][g].items():
                    key = f"{bname}::{fk}"
                    flat_cat[key] = fv
                    if bname != "complex":
                        flat_non_cpx[key] = fv
            blks["flat_concat_goplus"][g] = flat_cat
            blks["flat_non_cpx_goplus"][g] = flat_non_cpx

        return blks

    def owl_protein_complex_classes(self) -> Set[str]:
        """Return all ELK-entailed subclasses and part_of components of GO:0032991 (protein-containing complex)."""
        children: Dict[str, Set[str]] = defaultdict(set)
        for sub, pars in self.isa_go.items():
            for par in pars:
                children[par].add(sub)
        cpx_cls: Set[str] = {CPX_ROOT_GO}
        q = [CPX_ROOT_GO]
        while q:
            u = q.pop()
            for ch in children.get(u, ()):
                if ch not in cpx_cls:
                    cpx_cls.add(ch)
                    q.append(ch)
        cpx_part = {s for s, ps in self.part_of.items() if ps & cpx_cls}
        return (cpx_cls | cpx_part) - {CPX_ROOT_GO}

    def extract_owl_ro_blocks(self, genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Extract OWL protein-complex hierarchy + complex-targeted GO-Plus bridges + GAF 2.2 RO-typed blocks.

        Blocks (OWL_RO_5BLOCKS):
          1. complex:            Curated Complex Portal assemblies
          2. owl_go_cpx_bridged: ELK-entailed GO:0032991 complex subtree (GAF part_of weighted 1.0,
                                 other direct GO:0032991 0.7, complex-level CPX GO terms 0.9, OWL complex
                                 ancestors 0.5) PLUS GO-Plus EquivalentClasses bridges targeting
                                 GO:0032991 subclasses (0.6) projected into the same complex feature space
          3. gaf_bp_up:          GAF involved_in (BP) + acts_upstream_of* + non-complex GO-Plus bridges
          4. gaf_mf:             GAF enables / contributes_to (MF)
          5. gaf_loc:            GAF located_in / is_active_in / colocalizes_with (spatial compartments)
        Also returns:
          - owl_go_cpx:          GO:0032991 subtree without GO-Plus assembly bridges (ablation)
          - flat_owl_ro_concat:  Strict information-matched flat union of OWL_RO_5BLOCKS (zero collisions)
        """
        go_cpx = self.owl_protein_complex_classes()
        go_cpx_anc: Dict[str, Set[str]] = {}
        for c in go_cpx:
            anc = self.transitive_closure(self.isa_go, {c}, max_depth=6) | self.transitive_closure(
                self.part_of, {c}, max_depth=4
            )
            go_cpx_anc[c] = (anc & go_cpx) - GENERIC_SKIP_GO

        term_to_cpx_targets: Dict[str, Set[str]] = defaultdict(set)
        for cid, llist in self.ldefs.items():
            for prop, fil, _genera in llist:
                if prop in CPX_BRIDGE_PROPS and fil in go_cpx:
                    term_to_cpx_targets[cid].add(fil)

        out: Dict[str, Dict[str, Dict[str, float]]] = {
            "complex": {},
            "owl_go_cpx": {},
            "owl_go_cpx_bridged": {},
            "gaf_bp_up": {},
            "gaf_mf": {},
            "gaf_loc": {},
            "flat_owl_ro_concat": {},
        }
        for g in genes:
            out["complex"][g] = {cid: 1.0 for cid in self.gene_complexes.get(g, ())}

            oc: Dict[str, float] = {}
            direct = self.gene_go_direct.get(g, set())
            partof_set = self.gene_gaf_partof.get(g, set())
            for t in direct:
                if t in go_cpx:
                    w = 1.0 if t in partof_set else 0.7
                    oc[t] = max(oc.get(t, 0.0), w)
                    for anc in go_cpx_anc.get(t, ()):
                        oc[anc] = max(oc.get(anc, 0.0), 0.5 * w)
            for cid in self.gene_complexes.get(g, ()):
                for gt in self.cpx_go_annots.get(cid, ()):
                    if gt in go_cpx:
                        oc[gt] = max(oc.get(gt, 0.0), 0.9)
                        for anc in go_cpx_anc.get(gt, ()):
                            oc[anc] = max(oc.get(anc, 0.0), 0.45)
            out["owl_go_cpx"][g] = oc

            ocb = dict(oc)
            near = direct | self.transitive_closure(self.isa_go, direct, max_depth=1)
            for t in near:
                for tgt in term_to_cpx_targets.get(t, ()):
                    ocb[tgt] = max(ocb.get(tgt, 0.0), 0.6)
                    for anc in go_cpx_anc.get(tgt, ()):
                        ocb[anc] = max(ocb.get(anc, 0.0), 0.3)
            out["owl_go_cpx_bridged"][g] = ocb

            bp_seeds = (self.gene_gaf_bp.get(g, set()) | self.gene_gaf_up.get(g, set())) - GENERIC_SKIP_GO
            bp_anc = self.transitive_closure(self.isa_go, bp_seeds, max_depth=6) | self.transitive_closure(
                self.part_of, bp_seeds, max_depth=4
            )
            bp_f = {t: 1.0 for t in bp_seeds}
            for a in (bp_anc - GENERIC_SKIP_GO):
                bp_f.setdefault(a, 0.5)
            for t in bp_seeds:
                for _rel, tgt in self.goplus_bridges.get(t, ()):
                    if tgt not in GENERIC_SKIP_GO and tgt not in go_cpx:
                        bp_f.setdefault(tgt, 0.6)
            out["gaf_bp_up"][g] = bp_f

            mf_seeds = self.gene_gaf_mf.get(g, set()) - GENERIC_SKIP_GO
            mf_anc = self.transitive_closure(self.isa_go, mf_seeds, max_depth=6)
            mf_f = {t: 1.0 for t in mf_seeds}
            for a in (mf_anc - GENERIC_SKIP_GO):
                mf_f.setdefault(a, 0.5)
            out["gaf_mf"][g] = mf_f

            loc_seeds = (self.gene_gaf_loc.get(g, set()) - go_cpx) - GENERIC_SKIP_GO
            loc_anc = self.transitive_closure(self.isa_go, loc_seeds, max_depth=4) | self.transitive_closure(
                self.part_of, loc_seeds, max_depth=4
            )
            loc_f = {t: 1.0 for t in loc_seeds}
            for a in ((loc_anc - go_cpx) - GENERIC_SKIP_GO):
                loc_f.setdefault(a, 0.5)
            out["gaf_loc"][g] = loc_f

            flat_u: Dict[str, float] = {}
            for bk in OWL_RO_5BLOCKS:
                for k, v in out[bk][g].items():
                    flat_u[f"{bk}::{k}"] = v
            out["flat_owl_ro_concat"][g] = flat_u
        return out
