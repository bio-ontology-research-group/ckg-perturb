"""Development-fold-only prototype benchmark testing two originality axes:
  Axis 1 (CKG Ontology Axiom Exploitation):
    - ELK-entailed GO:0032991 (protein-containing complex) subtree + GAF 2.2 RO qualifiers
      (separating constitutive `part_of` complexes, `involved_in` BP, `enables` MF, and
      `acts_upstream_of` causal assertions from noisy `located_in` spatial annotations).
    - Complex-targeted GO-Plus OWL EquivalentClasses bridges (RO:0002588/2590/2592/4009/2339/BFO:0000050)
      projected directly into the GO:0032991 complex feature space.
    - Complex Portal stoichiometry + sub-complex cross-references + complex-level GO annotations.
    - Two-sided typed perturbation-to-readout axiom intervention operator (co-complex,
      GO-Plus assembly->subunit, GO-Plus +/- reg, OmniPath +/- signed) and two-sided
      Kronecker spectral ontology smoothing (K_pert x K_readout).
    - Strict information-matched flat control (exact same union of features pooled flat).

  Axis 2 (Mean-Orthogonalized Direction-Magnitude Decoupled Learning, DM-OrthMKL):
    - Decomposes y_i - mu_tr = alpha_i * u_hat + y_i^perp (orthogonal to centered train mean).
    - Decouples 1D shared mean-direction amplitude alpha_i from the (G-2)-dim perturbation-specific
      program y_i^perp.
    - Fits tempered/normalized directional KRR on z_i = y_i^perp / (||y_i^perp||_2 + tau_0)^p
      selecting (p, block weights, ridge) by exact closed-form inner-CV maximizing r_sys_orth,
      paired with calibrated scalar amplitude rho_i so BOTH directional metrics (r_sys_orth,
      r_sys, retrieval) and top-20 MSE improve simultaneously.

STRICT HYGIENE: Evaluates ONLY on exploratory development folds (K562 seed 2, RPE1 seed 2,
HepG2 fold 1, Jurkat fold 1, GWPS fold 1, GWPS CPX-OOD fold 1). Never touches untouched
test folds (seed 1 / fold 0) or prospective Orion holdouts (HEK293T / HCT116).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from ckg_perturb.config import get_paths
from ckg_perturb.datasets import (
    PerturbFold,
    load_nadig_outer_folds,
    load_replogle_gears,
    load_replogle_gwps_cpx_ood_folds,
    load_replogle_gwps_outer_folds,
)
from ckg_perturb.metrics import (
    evaluate_predictions,
    mean_orth_pearson_rows,
    retrieval_score,
    top_k_de_mse,
)
from ckg_perturb.models import (
    apply_self_knockdown_intervention,
    build_feature_matrix,
    combine_inner_fold,
    combine_kernels,
    idf_cosine_kernel,
    krr_fit_predict,
    make_component_grouped_inner_splits,
    optimize_mkl_mse,
    select_single_alpha_mse,
)
from ckg_perturb.ontology import (
    GENERIC_SKIP_GO,
    OntologyCKG,
    REL_ASSEMBLY_OF,
    REL_DISASSEMBLY_OF,
    REL_END_LOC,
    REL_HAS_PART,
    REL_HAS_PRIM_IN,
    REL_ORG_OF,
    REL_PART_OF,
)
from scripts.run_fusion_controls import _load_presage_kernels
from scripts.run_presage_reweight_controls import PRESAGE_TIERS, TIER_NAMES

PATHS = get_paths()
CPX_ROOT = "GO:0032991"  # protein-containing complex
CPX_BRIDGE_PROPS = {
    REL_ASSEMBLY_OF,
    REL_DISASSEMBLY_OF,
    REL_ORG_OF,
    REL_HAS_PRIM_IN,
    REL_END_LOC,
    REL_PART_OF,
    REL_HAS_PART,
}


# ---------------------------------------------------------------------------
# Axis 1: Richer OWL-Complex + GAF 2.2 RO-Qualifier + Complex Portal Extractor
# ---------------------------------------------------------------------------
class RichOntologyExtractor:
    """Extracts strictly pre-cutoff OWL GO:0032991 complex hierarchy, GAF 2.2 RO qualifiers,
    complex-targeted GO-Plus bridges, Complex Portal stoichiometry/sub-complexes, and
    directed perturbation-to-readout axiom maps."""

    def __init__(
        self,
        ckg: OntologyCKG,
        go_plus_json: Path,
        gaf_gz: Path,
        complex_portal_tsv: Path,
        gaf_date_cutoff: Optional[str] = None,
    ) -> None:
        self.ckg = ckg
        # 1. ELK-entailed descendants of GO:0032991 (protein-containing complex)
        children: Dict[str, Set[str]] = defaultdict(set)
        for sub, pars in ckg.isa_go.items():
            for par in pars:
                children[par].add(sub)
        cpx_classes: Set[str] = {CPX_ROOT}
        q = [CPX_ROOT]
        while q:
            u = q.pop()
            for ch in children.get(u, ()):
                if ch not in cpx_classes:
                    cpx_classes.add(ch)
                    q.append(ch)
        # Also GO classes that are part_of a protein-containing complex
        cpx_part_classes = {s for s, ps in ckg.part_of.items() if ps & cpx_classes}
        self.go_cpx_classes: Set[str] = (cpx_classes | cpx_part_classes) - {CPX_ROOT}

        # Ancestors inside GO:0032991 subtree (excluding root GO:0032991)
        self.go_cpx_anc: Dict[str, Set[str]] = {}
        for c in self.go_cpx_classes:
            anc = (ckg.transitive_closure(ckg.isa_go, {c}, max_depth=6) | ckg.transitive_closure(ckg.part_of, {c}, max_depth=4))
            self.go_cpx_anc[c] = (anc & self.go_cpx_classes) - GENERIC_SKIP_GO

        # 2. Complex-targeted GO-Plus logical definitions (definedClass -> target GO:0032991 subclass)
        self.term_to_cpx_targets: Dict[str, Set[str]] = defaultdict(set)
        for cid, llist in ckg.ldefs.items():
            for prop, fil, _genera in llist:
                if prop in CPX_BRIDGE_PROPS and fil in self.go_cpx_classes:
                    self.term_to_cpx_targets[cid].add(fil)

        # 3. Parse GAF 2.2 WITH explicit Relation Ontology qualifiers (strictly <= gaf_date_cutoff)
        self.gene_gaf_partof: Dict[str, Set[str]] = defaultdict(set)
        self.gene_gaf_bp: Dict[str, Set[str]] = defaultdict(set)
        self.gene_gaf_mf: Dict[str, Set[str]] = defaultdict(set)
        self.gene_gaf_loc: Dict[str, Set[str]] = defaultdict(set)
        self.gene_gaf_up: Dict[str, Set[str]] = defaultdict(set)
        up2sym: Dict[str, str] = {}
        with gzip.open(gaf_gz, "rt") as fh:
            for line in fh:
                if line.startswith("!"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 14:
                    continue
                up2sym[f[1]] = f[2]
                qual, go_id, ev, dt = f[3], f[4], f[6], f[13]
                if "NOT" in qual or ev == "ND":
                    continue
                if gaf_date_cutoff is not None and dt > gaf_date_cutoff:
                    continue
                g = f[2]
                if "part_of" in qual:
                    self.gene_gaf_partof[g].add(go_id)
                elif "involved_in" in qual:
                    self.gene_gaf_bp[g].add(go_id)
                elif "enables" in qual or "contributes_to" in qual:
                    self.gene_gaf_mf[g].add(go_id)
                elif "acts_upstream_of" in qual:
                    self.gene_gaf_up[g].add(go_id)
                else:
                    self.gene_gaf_loc[g].add(go_id)

        # 4. Parse Complex Portal stoichiometry, sub-complex xrefs, and complex-level GO annotations
        self.cpx_stoich: Dict[str, Dict[str, float]] = defaultdict(dict)  # gene -> {CPX:id: weight}
        self.cpx_subcpx_links: Dict[str, Set[str]] = defaultdict(set)    # CPX:id -> parent/related CPX:id
        self.cpx_go_annots: Dict[str, Set[str]] = defaultdict(set)       # CPX:id -> GO terms on the complex
        with open(complex_portal_tsv, "r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            hdr = next(reader)
            i_exp = hdr.index("Expanded participant list")
            i_go = hdr.index("Go Annotations")
            i_xref = hdr.index("Cross references")
            for row in reader:
                if len(row) <= max(i_exp, i_go, i_xref):
                    continue
                cid = "CPX:" + row[0].strip()
                if cid not in ckg.complex_members:
                    continue
                # Stoichiometry: log1p(copy_number) if specified, else 1.0
                for tok in row[i_exp].split("|"):
                    m = re.match(r"^([^-(]+)(?:-\d+)?\((\d+)\)", tok.strip())
                    if m:
                        u, cnt = m.group(1), int(m.group(2))
                        if u in up2sym:
                            w = 1.0 + 0.35 * np.log1p(max(cnt, 1)) if cnt > 0 else 1.0
                            self.cpx_stoich[up2sym[u]][cid] = max(self.cpx_stoich[up2sym[u]].get(cid, 0.0), float(w))
                # Complex-level GO annotations
                for m in re.finditer(r"(GO:\d{7})", row[i_go]):
                    gt = m.group(1)
                    if gt not in GENERIC_SKIP_GO and gt != CPX_ROOT:
                        self.cpx_go_annots[cid].add(gt)
                # Sub-complex / related complex cross-references
                for m in re.finditer(r"complex portal:(CPX-\d+)", row[i_xref]):
                    other = "CPX:" + m.group(1)
                    if other != cid:
                        self.cpx_subcpx_links[cid].add(other)
                        self.cpx_subcpx_links[other].add(cid)

    def extract_blocks(self, genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
        ckg = self.ckg
        base = ckg.extract_ckg_v1_blocks(genes)
        out: Dict[str, Dict[str, Dict[str, float]]] = {
            "complex": base["complex"],
            "flat_non_cpx_goplus": base["flat_non_cpx_goplus"],
            "untyped_go": base["untyped_go"],
            "cpx_enriched": {},
            "owl_go_cpx": {},
            "owl_go_cpx_bridged": {},
            "gaf_bp_up": {},
            "gaf_mf": {},
            "gaf_loc": {},
            "flat_non_cpx_no_owlcpx": {},
            "flat_all_rich": {},
        }
        for g in genes:
            # 1. Enriched Complex Portal: stoichiometry + 1-hop sub-complex + complex-level GO:0032991 terms
            ce = dict(base["complex"][g])
            for cid, w in self.cpx_stoich.get(g, {}).items():
                ce[cid] = w
            for cid in ckg.gene_complexes.get(g, ()):
                for sc in self.cpx_subcpx_links.get(cid, ()):
                    ce[f"SUB:{sc}"] = max(ce.get(f"SUB:{sc}", 0.0), 0.5)
                for gt in self.cpx_go_annots.get(cid, ()):
                    if gt in self.go_cpx_classes:
                        ce[f"CGO:{gt}"] = max(ce.get(f"CGO:{gt}", 0.0), 0.7)
            out["cpx_enriched"][g] = ce

            # 2. OWL-entailed GO:0032991 complex subtree (constitutive GAF part_of weight 1.0,
            #    other direct GO:0032991 annotation 0.7, OWL complex ancestors 0.5)
            oc: Dict[str, float] = {}
            direct = ckg.gene_go_direct.get(g, set())
            partof_set = self.gene_gaf_partof.get(g, set())
            for t in direct:
                if t in self.go_cpx_classes:
                    w = 1.0 if t in partof_set else 0.7
                    oc[t] = max(oc.get(t, 0.0), w)
                    for anc in self.go_cpx_anc.get(t, ()):
                        oc[anc] = max(oc.get(anc, 0.0), 0.5 * w)
            # Also unify Complex Portal's own GO:0032991 annotations onto the same OWL complex classes!
            for cid in ckg.gene_complexes.get(g, ()):
                for gt in self.cpx_go_annots.get(cid, ()):
                    if gt in self.go_cpx_classes:
                        oc[gt] = max(oc.get(gt, 0.0), 0.9)
                        for anc in self.go_cpx_anc.get(gt, ()):
                            oc[anc] = max(oc.get(anc, 0.0), 0.45)
            out["owl_go_cpx"][g] = oc

            # 3. OWL GO:0032991 + Complex-Targeted GO-Plus Logical-Definition Bridges
            #    (maps non-subunit assembly/biogenesis/transport factors directly onto the SAME GO:0032991 features!)
            ocb = dict(oc)
            near = direct | ckg.transitive_closure(ckg.isa_go, direct, max_depth=1)
            for t in near:
                for tgt in self.term_to_cpx_targets.get(t, ()):
                    ocb[tgt] = max(ocb.get(tgt, 0.0), 0.6)
                    for anc in self.go_cpx_anc.get(tgt, ()):
                        ocb[anc] = max(ocb.get(anc, 0.0), 0.3)
            out["owl_go_cpx_bridged"][g] = ocb

            # 4. GAF 2.2 RO-qualifier separated blocks (excluding GO:0032991 already in owl_go_cpx)
            bp_seeds = (self.gene_gaf_bp.get(g, set()) | self.gene_gaf_up.get(g, set())) - GENERIC_SKIP_GO
            bp_anc = ckg.transitive_closure(ckg.isa_go, bp_seeds, max_depth=6) | ckg.transitive_closure(ckg.part_of, bp_seeds, max_depth=4)
            bp_f = {t: 1.0 for t in bp_seeds}
            for a in (bp_anc - GENERIC_SKIP_GO):
                bp_f.setdefault(a, 0.5)
            # Include GO-Plus non-complex bridges inside BP
            for t in bp_seeds:
                for _rel, tgt in ckg.goplus_bridges.get(t, ()):
                    if tgt not in GENERIC_SKIP_GO and tgt not in self.go_cpx_classes:
                        bp_f.setdefault(tgt, 0.6)
            out["gaf_bp_up"][g] = bp_f

            mf_seeds = self.gene_gaf_mf.get(g, set()) - GENERIC_SKIP_GO
            mf_anc = ckg.transitive_closure(ckg.isa_go, mf_seeds, max_depth=6)
            mf_f = {t: 1.0 for t in mf_seeds}
            for a in (mf_anc - GENERIC_SKIP_GO):
                mf_f.setdefault(a, 0.5)
            out["gaf_mf"][g] = mf_f

            loc_seeds = (self.gene_gaf_loc.get(g, set()) - self.go_cpx_classes) - GENERIC_SKIP_GO
            loc_anc = ckg.transitive_closure(ckg.isa_go, loc_seeds, max_depth=4) | ckg.transitive_closure(ckg.part_of, loc_seeds, max_depth=4)
            loc_f = {t: 1.0 for t in loc_seeds}
            for a in ((loc_anc - self.go_cpx_classes) - GENERIC_SKIP_GO):
                loc_f.setdefault(a, 0.5)
            out["gaf_loc"][g] = loc_f

            # Flat remaining GO excluding OWL complex terms
            out["flat_non_cpx_no_owlcpx"][g] = {
                k: v for k, v in base["flat_non_cpx_goplus"][g].items() if k not in self.go_cpx_classes
            }

            # Information-matched flat union of ALL rich features (strict AGENTS.md flat control!)
            flat_u: Dict[str, float] = {}
            for bk in ("cpx_enriched", "owl_go_cpx_bridged", "gaf_bp_up", "gaf_mf", "gaf_loc"):
                for k, v in out[bk][g].items():
                    fk = f"{bk}:{k}" if bk in ("cpx_enriched", "owl_go_cpx_bridged") else k
                    flat_u[fk] = max(flat_u.get(fk, 0.0), v)
            out["flat_all_rich"][g] = flat_u
        return out

    def build_pert_to_readout_axioms(
        self,
        pert_genes: List[str],
        readout_genes: List[str],
    ) -> Dict[str, np.ndarray]:
        """Build explicit typed perturbation-to-readout axiom adjacency matrices A^{(t)} in R^{N x M}."""
        ckg = self.ckg
        n, m = len(pert_genes), len(readout_genes)
        r_pos = {g: j for j, g in enumerate(readout_genes)}

        # Precompute readout sets
        r_cpx: Dict[str, List[int]] = defaultdict(list)
        r_go_cpx: Dict[str, List[int]] = defaultdict(list)
        r_go_all: Dict[str, List[int]] = defaultdict(list)
        for j, rg in enumerate(readout_genes):
            for c in ckg.gene_complexes.get(rg, ()):
                r_cpx[c].append(j)
            for t in ckg.gene_go_direct.get(rg, ()):
                if t not in GENERIC_SKIP_GO:
                    r_go_all[t].append(j)
                    if t in self.go_cpx_classes:
                        r_go_cpx[t].append(j)

        A_cocpx = np.zeros((n, m), dtype=np.float64)
        A_owl_cocpx = np.zeros((n, m), dtype=np.float64)
        A_asm_cpx = np.zeros((n, m), dtype=np.float64)
        A_reg_pos = np.zeros((n, m), dtype=np.float64)
        A_reg_neg = np.zeros((n, m), dtype=np.float64)
        A_omni_pos = np.zeros((n, m), dtype=np.float64)
        A_omni_neg = np.zeros((n, m), dtype=np.float64)

        for i, pg in enumerate(pert_genes):
            # 1. Co-complex subunit (Complex Portal, excluding self)
            for c in ckg.gene_complexes.get(pg, ()):
                for j in r_cpx.get(c, ()):
                    if readout_genes[j] != pg:
                        A_cocpx[i, j] = 1.0
            # 2. OWL GO:0032991 co-complex (excluding self, specific classes <= 100 readouts)
            for t in self.gene_gaf_partof.get(pg, ()):
                if t in self.go_cpx_classes and 0 < len(r_go_cpx.get(t, ())) <= 80:
                    for j in r_go_cpx[t]:
                        if readout_genes[j] != pg:
                            A_owl_cocpx[i, j] = 1.0
            # 3. GO-Plus assembly/input axiom targeting readout complex subunit
            for t in ckg.gene_go_direct.get(pg, ()):
                for tgt in self.term_to_cpx_targets.get(t, ()):
                    if 0 < len(r_go_cpx.get(tgt, ())) <= 80:
                        for j in r_go_cpx[tgt]:
                            if readout_genes[j] != pg:
                                A_asm_cpx[i, j] = 1.0
                # 4. Signed GO-Plus regulatory axiom -> readout gene in target process
                for tgt, sgn in ckg.mech_go_reg.get(t, set()) | ckg.mech_goplus.get(t, set()):
                    if tgt in r_go_all and 0 < len(r_go_all[tgt]) <= 50:
                        for j in r_go_all[tgt]:
                            if readout_genes[j] != pg:
                                if sgn > 0:
                                    A_reg_pos[i, j] = 1.0
                                else:
                                    A_reg_neg[i, j] = 1.0
            # 5. Direct OmniPath signed regulatory edge pg -> rg
            for rg, sgn in ckg.omnipath_out.get(pg, ()):
                j = r_pos.get(rg)
                if j is not None and rg != pg:
                    if sgn > 0:
                        A_omni_pos[i, j] = 1.0
                    else:
                        A_omni_neg[i, j] = 1.0

        return {
            "co_cpx": A_cocpx,
            "owl_cocpx": A_owl_cocpx,
            "asm_cpx": A_asm_cpx,
            "go_reg_pos": A_reg_pos,
            "go_reg_neg": A_reg_neg,
            "omni_pos": A_omni_pos,
            "omni_neg": A_omni_neg,
        }


# ---------------------------------------------------------------------------
# Axis 2: Mean-Orthogonalized Direction-Magnitude Decoupled Learning (DM-OrthMKL)
# ---------------------------------------------------------------------------
def project_mean_decomp(Y: np.ndarray, mu: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose Y - mu = row_mean + alpha * u_hat + Y_orth (exact orthogonal decomposition)."""
    R = Y - mu[None, :]
    r_bar = R.mean(axis=1, keepdims=True)
    Rc = R - r_bar
    mc = mu - mu.mean()
    m_norm = float(np.linalg.norm(mc))
    if m_norm > 1e-12:
        u_hat = mc / m_norm
        alpha = Rc @ u_hat  # (N,)
        Y_orth = Rc - np.outer(alpha, u_hat)
    else:
        u_hat = np.zeros_like(mu)
        alpha = np.zeros(len(Y), dtype=np.float64)
        Y_orth = Rc
    return Y_orth, alpha, r_bar[:, 0], u_hat


def temper_targets(Y_orth: np.ndarray, power: float, tau_frac: float = 0.25) -> np.ndarray:
    """Power-tempered normalization z_i = y_i^perp / (||y_i^perp||_2 + tau_0)^p."""
    if power <= 0.0:
        return Y_orth
    norms = np.linalg.norm(Y_orth, axis=1, keepdims=True)
    tau0 = float(np.median(norms)) * tau_frac + 1e-8
    return Y_orth / np.power(norms + tau0, power)


def optimize_mkl_dm_orth(
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    fold_Ks: List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    Y_train: np.ndarray,
    block_order: List[str],
    powers: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    alphas_search: Tuple[float, ...] = (0.3, 1.0, 3.0, 10.0),
    alphas_full: Tuple[float, ...] = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0),
    grid: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0),
    passes: int = 2,
    init_block: Optional[str] = None,
) -> Dict:
    """Mean-Orthogonalized Direction-Magnitude Decoupled MKL (DM-OrthMKL).

    1. Projects training responses orthogonally to each inner fold's training-mean direction u_hat.
    2. Optimizes directional block weights gamma^perp, ridge alpha^perp, and norm-tempering
       exponent p directly to maximize exact closed-form inner-CV r_sys_orth!
    3. Separately optimizes 1D shared mean-direction scalar predictor (gamma^parallel, alpha^parallel)
       and scalar orthogonal magnitude calibration rho_i via closed-form ridge so BOTH directional
       accuracy (r_sys_orth, r_sys, retrieval) and top-20 MSE improve simultaneously.
    """
    n_tr = Y_train.shape[0]
    # Precompute inner-fold training means & orthogonalized targets
    fold_data = []
    for itr, iva in inner_splits:
        mu_in = Y_train[itr].mean(axis=0)
        Y_tr_orth, a_tr, rb_tr, u_in = project_mean_decomp(Y_train[itr], mu_in)
        Y_va_orth, a_va, rb_va, _ = project_mean_decomp(Y_train[iva], mu_in)
        fold_data.append((itr, iva, mu_in, Y_tr_orth, Y_va_orth, a_tr, a_va, rb_tr, rb_va, u_in))

    def eval_dir_oof(wdict: Dict[str, float], power: float, alphas: Tuple[float, ...]) -> Tuple[float, float, np.ndarray]:
        if sum(v for v in wdict.values() if v > 0) <= 0:
            return -1e9, 1.0, np.zeros_like(Y_train)
        oof_by_a = {a: np.zeros_like(Y_train) for a in alphas}
        for (itr, iva, mu_in, Y_tr_o, _Y_va_o, _at, _av, _rbt, _rbv, _u), fk in zip(fold_data, fold_Ks):
            K_tr, K_va = combine_inner_fold(fk, wdict, cos_norm=False)
            Z_tr = temper_targets(Y_tr_o, power)
            n_i = len(itr)
            diag = np.arange(n_i)
            for a in alphas:
                Ka = K_tr.copy()
                Ka[diag, diag] += a
                c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
                oof_by_a[a][iva] = K_va @ cho_solve((c, low), Z_tr, check_finite=False)
        # Score exact inner-CV r_sys_orth (using each inner fold's own mu_in!)
        best_r, best_a, best_oof = -1e9, alphas[0], oof_by_a[alphas[0]]
        for a in alphas:
            r_all = np.zeros(n_tr, dtype=np.float64)
            for _itr, iva, mu_in, _Yto, _Yvo, _at, _av, _rbt, _rbv, _u in fold_data:
                r_all[iva] = mean_orth_pearson_rows(oof_by_a[a][iva] + mu_in[None, :], Y_train[iva], mu_in)
            sc = float(r_all.mean())
            if sc > best_r:
                best_r, best_a, best_oof = sc, float(a), oof_by_a[a]
        return best_r, best_a, best_oof

    # Initialize cleanly (same rule as optimize_mkl_mse, or explicit init_block)
    if init_block is not None and init_block in block_order:
        w_dir = {b: (1.0 if b == init_block else 0.0) for b in block_order}
    else:
        w_dir = {b: (1.0 if b in ("complex", "direct_go", "goplus_enriched_dir") else 0.0) for b in block_order}
        if sum(w_dir.values()) == 0:
            w_dir[block_order[0]] = 1.0

    # Step 1: Select initial power at initial weights, then coordinate-search block weights, then refine power + full alpha
    best_p = 0.0
    best_sc = -1e9
    for p in powers:
        sc, _, _ = eval_dir_oof(w_dir, p, alphas_search)
        if sc > best_sc + 1e-6:
            best_sc, best_p = sc, float(p)

    for _pass in range(passes):
        improved = False
        for b in block_order:
            cur = w_dir[b]
            best_v = cur
            for v in grid:
                if v == cur:
                    continue
                cand = dict(w_dir)
                cand[b] = v
                if sum(cand.values()) <= 0:
                    continue
                sc, _, _ = eval_dir_oof(cand, best_p, alphas_search)
                if sc > best_sc + 1e-6:
                    best_sc, best_v = sc, v
                    improved = True
            w_dir[b] = best_v
        # Also re-check power after weight pass
        for p in powers:
            if p == best_p:
                continue
            sc, _, _ = eval_dir_oof(w_dir, p, alphas_search)
            if sc > best_sc + 1e-6:
                best_sc, best_p = sc, float(p)
                improved = True
        if not improved:
            break

    best_r_orth, best_a_dir, oof_dir = eval_dir_oof(w_dir, best_p, alphas_full)

    # Step 2: Fit scalar amplitude calibration for orthogonal program y_i^perp ≈ c * (norm_scale) * dir_i
    # Specifically, learn linear calibration of ||y_i^perp||_2 from (||oof_dir_i||_2, 1) and project onto oof_dir_i
    # Simplest optimal MSE scale: minimize sum_i || (s0 + s1 * ||d_i||) * d_hat_i - y_i^perp ||^2,
    # equivalently fit exact optimal projection beta_i = <y_i^perp, d_hat_i> as a Ridge/linear function of ||d_i|| and 1!
    d_norms = np.linalg.norm(oof_dir, axis=1)
    y_orth_all = np.zeros_like(Y_train)
    for _itr, iva, mu_in, _Yto, Y_va_o, _at, _av, _rbt, _rbv, _u in fold_data:
        y_orth_all[iva] = Y_va_o
    d_hat = np.where(d_norms[:, None] > 1e-12, oof_dir / np.maximum(d_norms[:, None], 1e-300), 0.0)
    proj_star = (y_orth_all * d_hat).sum(axis=1)  # optimal non-negative scalar amplitude per target!
    # Also predict target amplitude directly from KRR on ||y_tr^perp||_2 using w_dir (zero leakage!)
    amp_oof = np.zeros(n_tr, dtype=np.float64)
    for (itr, iva, _mu, Y_tr_o, _Yvo, _at, _av, _rbt, _rbv, _u), fk in zip(fold_data, fold_Ks):
        K_tr, K_va = combine_inner_fold(fk, w_dir, cos_norm=False)
        y_n = np.linalg.norm(Y_tr_o, axis=1)
        amp_oof[iva] = krr_fit_predict(K_tr, K_va, y_n[:, None], max(best_a_dir, 1.0))[:, 0]
    # Fit 3-parameter non-negative linear calibration: rho_hat = c0 * d_norm + c1 * (d_norm > 0) * amp_oof
    X_cal = np.column_stack([d_norms, (d_norms > 1e-9) * amp_oof, (d_norms > 1e-9).astype(np.float64)])
    cal_w, _, _, _ = np.linalg.lstsq(X_cal, proj_star, rcond=None)

    # Step 3: Fit 1D shared mean-direction scalar predictor alpha_i and row-mean r_bar_i using MSE MKL (fast scalar solve!)
    w_par = dict(w_dir)
    best_par_mse, best_a_par = 1e18, 1.0
    for a in alphas_full:
        a_oof = np.zeros(n_tr, dtype=np.float64)
        for (itr, iva, _mu, _Yto, _Yvo, a_tr, _av, _rbt, _rbv, _u), fk in zip(fold_data, fold_Ks):
            K_tr, K_va = combine_inner_fold(fk, w_par, cos_norm=False)
            a_oof[iva] = krr_fit_predict(K_tr, K_va, a_tr[:, None], a)[:, 0]
        a_true = np.zeros(n_tr, dtype=np.float64)
        for _itr, iva, _mu, _Yto, _Yvo, _at, a_va, _rbt, _rbv, _u in fold_data:
            a_true[iva] = a_va
        mse = float(np.mean((a_oof - a_true) ** 2))
        if mse < best_par_mse:
            best_par_mse, best_a_par = mse, float(a)

    return {
        "w_dir": w_dir,
        "alpha_dir": best_a_dir,
        "power": best_p,
        "oof_r_orth": best_r_orth,
        "cal_w": cal_w.tolist(),
        "w_par": w_par,
        "alpha_par": best_a_par,
    }


def predict_dm_orth(
    K_full: Dict[str, np.ndarray],
    n_tr: int,
    Y_train: np.ndarray,
    fit: Dict,
) -> np.ndarray:
    """Predict unseen perturbations with DM-OrthMKL (orthogonal directional KRR + calibrated amplitude + 1D mean-axis)."""
    mu_tr = Y_train.mean(axis=0)
    Y_tr_orth, a_tr, rb_tr, u_hat = project_mean_decomp(Y_train, mu_tr)

    K_dir = combine_kernels(K_full, fit["w_dir"])
    K_tr = K_dir[:n_tr, :n_tr]
    K_te = K_dir[n_tr:, :n_tr]

    Z_tr = temper_targets(Y_tr_orth, fit["power"])
    # Zero-intercept KRR inside the centered orthogonal subspace!
    diag = np.arange(n_tr)
    Ka = K_tr.copy()
    Ka[diag, diag] += fit["alpha_dir"]
    c, low = cho_factor(Ka, overwrite_a=True, check_finite=False)
    D_te = K_te @ cho_solve((c, low), Z_tr, check_finite=False)
    # Re-project D_te strictly orthogonal to 1 and u_hat for exact geometric cleanliness
    D_te = D_te - D_te.mean(axis=1, keepdims=True)
    if np.linalg.norm(u_hat) > 1e-12:
        D_te = D_te - np.outer(D_te @ u_hat, u_hat)

    d_norms = np.linalg.norm(D_te, axis=1)
    d_hat = np.where(d_norms[:, None] > 1e-12, D_te / np.maximum(d_norms[:, None], 1e-300), 0.0)
    y_tr_norms = np.linalg.norm(Y_tr_orth, axis=1)
    amp_te = krr_fit_predict(K_tr, K_te, y_tr_norms[:, None], max(fit["alpha_dir"], 1.0))[:, 0]
    X_cal = np.column_stack([d_norms, (d_norms > 1e-9) * amp_te, (d_norms > 1e-9).astype(np.float64)])
    rho_te = np.maximum(0.0, X_cal @ np.asarray(fit["cal_w"], dtype=np.float64))
    Y_orth_pred = rho_te[:, None] * d_hat

    # 1D shared mean-direction + row mean
    K_par = combine_kernels(K_full, fit["w_par"])
    a_te = krr_fit_predict(K_par[:n_tr, :n_tr], K_par[n_tr:, :n_tr], a_tr[:, None], fit["alpha_par"])[:, 0]
    rb_te = krr_fit_predict(K_par[:n_tr, :n_tr], K_par[n_tr:, :n_tr], rb_tr[:, None], fit["alpha_par"])[:, 0]

    return mu_tr[None, :] + rb_te[:, None] + np.outer(a_te, u_hat) + Y_orth_pred


# ---------------------------------------------------------------------------
# Axis 1b: Two-Sided Typed Axiom Intervention & Spectral Readout Operator
# ---------------------------------------------------------------------------
def fit_apply_axiom_interventions(
    pred_oof_tr: np.ndarray,
    Y_train: np.ndarray,
    pred_te: np.ndarray,
    A_tr: Dict[str, np.ndarray],
    A_te: Dict[str, np.ndarray],
    ridge: float = 50.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Learn signed scalar beta_t for each perturbation-to-readout axiom type from training residuals."""
    res_tr = Y_train - pred_oof_tr  # (n_tr, M)
    keys = sorted(A_tr.keys())
    # Exact sufficient statistics X^T X and X^T y without materializing dense (n_tr*M, T) matrix
    T = len(keys)
    XtX = np.zeros((T, T), dtype=np.float64)
    Xty = np.zeros(T, dtype=np.float64)
    for i, ki in enumerate(keys):
        Ai = A_tr[ki]
        Xty[i] = float(np.sum(Ai * res_tr))
        for j in range(i, T):
            v = float(np.sum(Ai * A_tr[keys[j]]))
            XtX[i, j] = XtX[j, i] = v
    beta = np.linalg.solve(XtX + ridge * np.eye(T), Xty)
    adj_te = pred_te.copy()
    betas = {}
    for k, b in zip(keys, beta):
        betas[k] = float(b)
        adj_te += float(b) * A_te[k]
    return adj_te, betas


def fit_apply_kronecker_readout(
    K_p_tr: np.ndarray,
    K_p_te: np.ndarray,
    Y_train: np.ndarray,
    K_r_readout: np.ndarray,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    alpha_p: float,
) -> Tuple[np.ndarray, Dict]:
    """Two-sided ontology-coupled spectral KRR: filters readout eigenmodes aligned with readout ontology kernel K_r.

    Computes P_base = K_p_te (K_p_tr + aI)^{-1} Y_tr, then applies spectral shrinkage on residuals
    using readout kernel K_r = U_r diag(mu) U_r^T:  R_hat = R_base U_r diag((mu + tau)/(mu + tau + lam)) U_r^T
    selecting (tau, lam) strictly on inner-CV maximizing r_sys_orth (with lam=0 recovering exact 1-sided KRR!).
    """
    mu_tr = Y_train.mean(axis=0)
    eig_r, U_r = np.linalg.eigh(0.5 * (K_r_readout + K_r_readout.T))
    eig_r = np.maximum(eig_r, 0.0)
    # Normalize eigenvalues so max = 1
    if eig_r.max() > 1e-12:
        eig_r = eig_r / eig_r.max()

    # Compute OOF one-sided KRR residuals
    oof_res = np.zeros_like(Y_train)
    for itr, iva in inner_splits:
        mu_in = Y_train[itr].mean(axis=0)
        p_in = krr_fit_predict(K_p_tr[np.ix_(itr, itr)], K_p_tr[np.ix_(iva, itr)], Y_train[itr], alpha_p)
        oof_res[iva] = p_in - mu_in[None, :]
    # Project OOF into U_r basis once
    oof_spec = oof_res @ U_r

    best_sc, best_cfg = -1e9, (1.0, 0.0)
    for tau in (0.05, 0.2, 0.5, 1.0):
        for lam in (0.0, 0.05, 0.15, 0.3, 0.6, 1.2):
            filt = (eig_r + tau) / (eig_r + tau + lam)
            filt_res = (oof_spec * filt[None, :]) @ U_r.T
            r_all = np.zeros(len(Y_train), dtype=np.float64)
            for itr, iva in inner_splits:
                mu_in = Y_train[itr].mean(axis=0)
                r_all[iva] = mean_orth_pearson_rows(filt_res[iva] + mu_in[None, :], Y_train[iva], mu_in)
            sc = float(r_all.mean())
            if sc > best_sc + 1e-7:
                best_sc, best_cfg = sc, (tau, lam)

    tau, lam = best_cfg
    p_base = krr_fit_predict(K_p_tr, K_p_te, Y_train, alpha_p)
    filt = (eig_r + tau) / (eig_r + tau + lam)
    res_te = p_base - mu_tr[None, :]
    p_out = mu_tr[None, :] + ((res_te @ U_r) * filt[None, :]) @ U_r.T
    return p_out, {"tau": tau, "lam": lam, "oof_r_orth": best_sc}


# ---------------------------------------------------------------------------
# Main Development-Fold Evaluation Runner
# ---------------------------------------------------------------------------
def build_idf_family(
    all_g: List[str],
    n_tr: int,
    blks: Dict[str, Dict[str, Dict[str, float]]],
    block_names: List[str],
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]]:
    tr_idx = np.arange(n_tr)
    K_full: Dict[str, np.ndarray] = {}
    for b in block_names:
        X, _ = build_feature_matrix(all_g, blks[b], tr_idx, min_train_df=2, max_train_df=250)
        K_full[b] = idf_cosine_kernel(X, tr_idx) if X.shape[1] > 0 else np.zeros((len(all_g), len(all_g)))
    fold_Ks = []
    for itr, iva in inner_splits:
        ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
        fk = {}
        for b in block_names:
            X, _ = build_feature_matrix(all_g[:n_tr], blks[b], itr, min_train_df=2, max_train_df=250)
            Kb = idf_cosine_kernel(X, itr) if X.shape[1] > 0 else np.zeros((n_tr, n_tr))
            fk[b] = (Kb[np.ix_(itr, itr)], Kb[np.ix_(iva, itr)], ones_tr, ones_va)
        fold_Ks.append(fk)
    return K_full, fold_Ks


def run_dev_fold(name: str, fold: PerturbFold, ckg: OntologyCKG, rich: RichOntologyExtractor, is_ood: bool = False) -> Dict:
    t0 = time.time()
    tr_g = list(fold.train_genes)
    ev_g = list(fold.eval_genes)
    all_g = tr_g + ev_g
    n_tr = len(tr_g)
    Y_tr = fold.D_train_top
    Y_ev = fold.D_eval_top
    assert Y_ev is not None
    mu_tr = Y_tr.mean(axis=0)
    top_readouts = [fold.readout_genes[i] for i in fold.top_idx]

    in_cp = np.array([bool(ckg.gene_complexes.get(g)) for g in ev_g], dtype=bool)
    in_owl_cpx = np.array([bool(rich.gene_gaf_partof.get(g, set()) & rich.go_cpx_classes) for g in ev_g], dtype=bool)
    out_cp = ~in_cp
    out_cp_but_owl = out_cp & in_owl_cpx

    # Inner splits strictly inside tr_g
    if is_ood:
        inner_splits, _ = make_component_grouped_inner_splits(tr_g, ckg.gene_complexes, ckg.complex_members, n_splits=3, seed=20261209)
    else:
        rng = np.random.default_rng(20261209)
        perm = rng.permutation(n_tr)
        inner_splits = [(np.concatenate([perm[j::3] for j in range(3) if j != k]), perm[k::3]) for k in range(3)]

    blks = rich.extract_blocks(all_g)
    block_list = [
        "complex", "cpx_enriched", "owl_go_cpx", "owl_go_cpx_bridged",
        "flat_non_cpx_goplus", "flat_non_cpx_no_owlcpx",
        "gaf_bp_up", "gaf_mf", "gaf_loc", "flat_all_rich",
    ]
    K_full, fold_Ks = build_idf_family(all_g, n_tr, blks, block_list, inner_splits)

    def with_do(p: np.ndarray) -> np.ndarray:
        return apply_self_knockdown_intervention(p, ev_g, top_readouts, tr_g, Y_tr)

    results: Dict[str, Dict] = {}

    def score(label: str, pred: np.ndarray, extra: Optional[Dict] = None) -> None:
        m = evaluate_predictions(pred, Y_ev, mu_tr)
        r_orth = mean_orth_pearson_rows(pred, Y_ev, mu_tr)
        rec = {
            "all": {
                "r_orth": float(r_orth.mean()),
                "r_sys": float(m["r_sys"].mean()),
                "mse": float(m["top20_mse"].mean()),
                "retr": float(m["retrieval"].mean()),
            },
            "in_cp": {
                "r_orth": float(r_orth[in_cp].mean()) if in_cp.any() else 0.0,
                "r_sys": float(m["r_sys"][in_cp].mean()) if in_cp.any() else 0.0,
                "mse": float(m["top20_mse"][in_cp].mean()) if in_cp.any() else 0.0,
            },
            "out_cp": {
                "r_orth": float(r_orth[out_cp].mean()) if out_cp.any() else 0.0,
                "r_sys": float(m["r_sys"][out_cp].mean()) if out_cp.any() else 0.0,
                "mse": float(m["top20_mse"][out_cp].mean()) if out_cp.any() else 0.0,
            },
            "out_cp_owl": {
                "r_orth": float(r_orth[out_cp_but_owl].mean()) if out_cp_but_owl.any() else 0.0,
                "r_sys": float(m["r_sys"][out_cp_but_owl].mean()) if out_cp_but_owl.any() else 0.0,
                "n": int(out_cp_but_owl.sum()),
            },
        }
        if extra:
            rec["meta"] = extra
        results[label] = rec

    # --- B0: Current Core 2-block Complex | flat GO (IDF, MSE MKL) ---
    w0, a0 = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, ["complex", "flat_non_cpx_goplus"])
    K0 = combine_kernels(K_full, w0)
    p0_raw = krr_fit_predict(K0[:n_tr, :n_tr], K0[n_tr:, :n_tr], Y_tr, a0)
    score("B0_2blk_IDF", with_do(p0_raw), {"w": w0, "a": a0})

    # --- F_Flat: Strict information-matched flat union of all rich ontology features ---
    af = select_single_alpha_mse(inner_splits, fold_Ks, Y_tr, "flat_all_rich")
    pf_raw = krr_fit_predict(K_full["flat_all_rich"][:n_tr, :n_tr], K_full["flat_all_rich"][n_tr:, :n_tr], Y_tr, af)
    score("F_OWL_Flat_Control", with_do(pf_raw), {"a": af})

    # --- O1: 3-block [CPX, OWL GO:0032991 part_of subtree, flat non-complex GO] ---
    b_o1 = ["complex", "owl_go_cpx", "flat_non_cpx_no_owlcpx"]
    w1, a1 = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, b_o1)
    K1 = combine_kernels(K_full, w1)
    p1_raw = krr_fit_predict(K1[:n_tr, :n_tr], K1[n_tr:, :n_tr], Y_tr, a1)
    score("O1_OWL_GO32991_3blk", with_do(p1_raw), {"w": w1, "a": a1})

    # --- O2: 3-block [CPX, OWL GO:0032991 + GO-Plus Complex Bridges, flat non-complex GO] ---
    b_o2 = ["complex", "owl_go_cpx_bridged", "flat_non_cpx_no_owlcpx"]
    w2, a2 = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, b_o2)
    K2 = combine_kernels(K_full, w2)
    p2_raw = krr_fit_predict(K2[:n_tr, :n_tr], K2[n_tr:, :n_tr], Y_tr, a2)
    score("O2_OWL_CpxBridge_3blk", with_do(p2_raw), {"w": w2, "a": a2})

    # --- O3: GAF 2.2 RO-Qualifier + OWL Complex + Complex Bridges (5-block CKG v2) ---
    b_o3 = ["complex", "owl_go_cpx_bridged", "gaf_bp_up", "gaf_mf", "gaf_loc"]
    w3, a3 = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, b_o3)
    K3 = combine_kernels(K_full, w3)
    p3_raw = krr_fit_predict(K3[:n_tr, :n_tr], K3[n_tr:, :n_tr], Y_tr, a3)
    score("O3_GAF_RO_OWL_5blk", with_do(p3_raw), {"w": w3, "a": a3})

    # --- O4: O3 + Enriched Complex Portal (stoichiometry + sub-complexes + complex GO) ---
    b_o4 = ["cpx_enriched", "owl_go_cpx_bridged", "gaf_bp_up", "gaf_mf", "gaf_loc"]
    w4, a4 = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, b_o4)
    K4 = combine_kernels(K_full, w4)
    p4_raw = krr_fit_predict(K4[:n_tr, :n_tr], K4[n_tr:, :n_tr], Y_tr, a4)
    score("O4_EnrichedCPX_OWL_5blk", with_do(p4_raw), {"w": w4, "a": a4})

    # --- O5: Two-Sided Typed Perturbation-to-Readout Axiom Interventions on top of O3 ---
    A_all = rich.build_pert_to_readout_axioms(all_g, top_readouts)
    A_tr = {k: v[:n_tr] for k, v in A_all.items()}
    A_te = {k: v[n_tr:] for k, v in A_all.items()}
    oof_p3 = np.zeros_like(Y_tr)
    for itr, iva in inner_splits:
        oof_p3[iva] = krr_fit_predict(K3[np.ix_(itr, itr)], K3[np.ix_(iva, itr)], Y_tr[itr], a3)
    p5_raw, betas5 = fit_apply_axiom_interventions(oof_p3, Y_tr, p3_raw, A_tr, A_te, ridge=100.0)
    score("O5_TwoSided_AxiomInt_on_O3", with_do(p5_raw), {"betas": {k: round(v, 5) for k, v in betas5.items()}})

    # --- O6: Two-Sided Kronecker Spectral Readout Ontology Operator on top of O3 ---
    r_blks = rich.extract_blocks(top_readouts)
    r_idx = np.arange(len(top_readouts))
    X_rc, _ = build_feature_matrix(top_readouts, r_blks["owl_go_cpx_bridged"], r_idx, min_train_df=2, max_train_df=200)
    X_rg, _ = build_feature_matrix(top_readouts, r_blks["gaf_bp_up"], r_idx, min_train_df=2, max_train_df=250)
    K_rc = idf_cosine_kernel(X_rc, r_idx) if X_rc.shape[1] > 0 else np.eye(len(top_readouts))
    K_rg = idf_cosine_kernel(X_rg, r_idx) if X_rg.shape[1] > 0 else np.eye(len(top_readouts))
    K_r = 0.5 * K_rc + 0.5 * K_rg
    p6_raw, meta6 = fit_apply_kronecker_readout(K3[:n_tr, :n_tr], K3[n_tr:, :n_tr], Y_tr, K_r, inner_splits, a3)
    score("O6_Kronecker_Readout_on_O3", with_do(p6_raw), meta6)

    # --- M1: DM-OrthMKL (power=0 only, pure orthogonal decomposition) on B0 ---
    fit_m1 = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, ["complex", "flat_non_cpx_goplus"], powers=(0.0,))
    pm1 = predict_dm_orth(K_full, n_tr, Y_tr, fit_m1)
    score("M1_OrthDecomp_p0_on_2blk", with_do(pm1), fit_m1)

    # --- M2: Full DM-OrthMKL (power-tempered directional + calibrated amplitude) on B0 ---
    fit_m2 = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, ["complex", "flat_non_cpx_goplus"])
    pm2 = predict_dm_orth(K_full, n_tr, Y_tr, fit_m2)
    score("M2_DM_OrthMKL_on_2blk", with_do(pm2), fit_m2)

    # --- M3: COMBINED (O3 GAF-RO + OWL-Complex + Complex-Bridges + DM-OrthMKL!) ---
    fit_m3 = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, b_o3)
    pm3 = predict_dm_orth(K_full, n_tr, Y_tr, fit_m3)
    score("M3_DM_OrthMKL_on_OWL5blk", with_do(pm3), fit_m3)

    # --- M3_flat: DM-OrthMKL on Information-Matched Flat Control (isolating ontology structure under DM-OrthMKL!) ---
    fit_m3f = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, ["flat_all_rich"])
    pm3f = predict_dm_orth(K_full, n_tr, Y_tr, fit_m3f)
    score("M3f_DM_OrthMKL_on_FlatCtrl", with_do(pm3f), fit_m3f)

    # --- Multi-source PRESAGE Tier-MKL comparisons (skip on CPX-OOD) ---
    if not is_ood:
        Kt_full: Dict[str, np.ndarray] = {t: _load_presage_kernels(all_g, fl) for t, fl in PRESAGE_TIERS.items()}
        Kt_full["complex_idf"] = K_full["complex"]
        Kt_full["owl_cpx_br"] = K_full["owl_go_cpx_bridged"]
        t_folds = []
        for k_i, (itr, iva) in enumerate(inner_splits):
            ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
            fk = {t: (Kt_full[t][np.ix_(itr, itr)], Kt_full[t][np.ix_(iva, itr)], ones_tr, ones_va) for t in TIER_NAMES}
            fk["complex_idf"] = fold_Ks[k_i]["complex"]
            fk["owl_cpx_br"] = fold_Ks[k_i]["owl_go_cpx_bridged"]
            t_folds.append(fk)

        wt, at = optimize_mkl_mse(inner_splits, t_folds, Y_tr, TIER_NAMES)
        Kt = combine_kernels(Kt_full, wt)
        score("B1_TierMKL_MSE", with_do(krr_fit_predict(Kt[:n_tr, :n_tr], Kt[n_tr:, :n_tr], Y_tr, at)), {"w": wt, "a": at})

        wtc, atc = optimize_mkl_mse(inner_splits, t_folds, Y_tr, TIER_NAMES + ["complex_idf"])
        Ktc = combine_kernels(Kt_full, wtc)
        score("B2_TierMKL_CpxIDF_MSE", with_do(krr_fit_predict(Ktc[:n_tr, :n_tr], Ktc[n_tr:, :n_tr], Y_tr, atc)), {"w": wtc, "a": atc})

        wtco, atco = optimize_mkl_mse(inner_splits, t_folds, Y_tr, TIER_NAMES + ["complex_idf", "owl_cpx_br"])
        Ktco = combine_kernels(Kt_full, wtco)
        score("M4a_TierMKL_CpxOWL_MSE", with_do(krr_fit_predict(Ktco[:n_tr, :n_tr], Ktco[n_tr:, :n_tr], Y_tr, atco)), {"w": wtco, "a": atco})

        fit_tm_o = optimize_mkl_dm_orth(inner_splits, t_folds, Y_tr, TIER_NAMES, init_block=TIER_NAMES[0])
        score("M4b_TierMKL_DMOrth", with_do(predict_dm_orth(Kt_full, n_tr, Y_tr, fit_tm_o)), fit_tm_o)

        fit_tmc_o = optimize_mkl_dm_orth(inner_splits, t_folds, Y_tr, TIER_NAMES + ["complex_idf"], init_block=TIER_NAMES[0])
        score("M4c_TierMKL_CpxIDF_DMOrth", with_do(predict_dm_orth(Kt_full, n_tr, Y_tr, fit_tmc_o)), fit_tmc_o)

        fit_tmco_o = optimize_mkl_dm_orth(inner_splits, t_folds, Y_tr, TIER_NAMES + ["complex_idf", "owl_cpx_br"], init_block=TIER_NAMES[0])
        score("M4d_TierMKL_CpxOWL_DMOrth", with_do(predict_dm_orth(Kt_full, n_tr, Y_tr, fit_tmco_o)), fit_tmco_o)

    print(f"\n=== DEV FOLD {name} (n_ev={len(ev_g)}, inCP={in_cp.sum()}, outCP={out_cp.sum()}, outCP_OWL={out_cp_but_owl.sum()}, {time.time()-t0:.1f}s) ===", flush=True)
    for mname, rec in results.items():
        a = rec["all"]
        ic = rec["in_cp"]
        oc = rec["out_cp"]
        oco = rec["out_cp_owl"]
        print(
            f"  {mname:28s} | ALL orth={a['r_orth']:.4f} sys={a['r_sys']:.4f} mse={a['mse']:.4f} retr={a['retr']:.4f} "
            f"| inCP={ic['r_orth']:.4f} | outCP={oc['r_orth']:.4f} | outCP&OWL={oco['r_orth']:.4f}",
            flush=True,
        )
    return {"name": name, "n_ev": len(ev_g), "n_in_cp": int(in_cp.sum()), "n_out_cp_owl": int(out_cp_but_owl.sum()), "results": results}


def main() -> None:
    omni = PATHS.omnipath if PATHS.omnipath.exists() else None
    ckg25 = OntologyCKG.load(PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, omni, include_ldefs=True)
    rich25 = RichOntologyExtractor(ckg25, PATHS.go_plus_2025, PATHS.gaf, PATHS.complex_portal, gaf_date_cutoff=None)
    ckg23 = OntologyCKG.load(PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, omni, gaf_date_cutoff="20231231", include_ldefs=True)
    rich23 = RichOntologyExtractor(ckg23, PATHS.go_plus_2023, PATHS.gaf, PATHS.complex_portal, gaf_date_cutoff="20231231")

    dev_specs = [
        ("K562_seed2", load_replogle_gears("replogle_k562_essential", 2, allow_test=True), ckg25, rich25, False),
        ("RPE1_seed2", load_replogle_gears("replogle_rpe1_essential", 2, allow_test=True), ckg25, rich25, False),
        ("HepG2_fold1", load_nadig_outer_folds("hepg2", allow_test=True)[1], ckg23, rich23, False),
        ("Jurkat_fold1", load_nadig_outer_folds("jurkat", allow_test=True)[1], ckg23, rich23, False),
        ("GWPS_fold1", load_replogle_gwps_outer_folds(strong_only=True, allow_test=True, seed=20261208)[1], ckg25, rich25, False),
        ("GWPS_OOD_fold1", load_replogle_gwps_cpx_ood_folds(ckg25, strong_only=True, allow_test=True, seed=20261208)[1], ckg25, rich25, True),
    ]

    all_out = {}
    for name, fold, ckg, rich, is_ood in dev_specs:
        all_out[name] = run_dev_fold(name, fold, ckg, rich, is_ood=is_ood)

    out_p = PATHS.results_dir / "confirmatory" / "dev_prototype_originality.json"
    out_p.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
