# CKG-Pert Architecture and Mathematical Specification

This document details the ontology axiom extraction, kernel learning formulation, on-target knockdown shift, and local pseudobulk neural plug-in interfaces implemented in `ckg_perturb`.

---

## 1. Ontology-Typed Knowledge Graph

An ontology-typed causal knowledge graph is defined as a tuple $G = (O, V, R, \Pi)$, where:

- $O$ is an ELK-classified OWL description-logic ontology (`go-plus-2025-10-10` for Replogle benchmarks; pre-May-2024 `go-plus-2023-11-15` for Nadig and prospective Orion HEK293T evaluations),
- $V$ is a set of named ontology classes representing molecular assemblies, biological processes, molecular functions, cellular components, and external chemical/protein entities,
- $R$ is a set of typed relation instances over $V$, and
- $\Pi$ is a finite registry of OWL axiom patterns partitioning relation types into three semantic groups:
  1. **Constitutive composition**: macromolecular complex membership (Complex Portal), `BFO:0000050` (`part_of`), `BFO:0000066` (`occurs_in`), and sharp cross-branch GO-Plus `EquivalentClasses` bridges.
  2. **Taxonomic subsumptions**: `is_a` subclass hierarchies (set inclusion in OWL).
  3. **Directed regulatory relations**: `RO:0002211`, `RO:0002212`, `RO:0002213`, `RO:0002629`, `RO:0002630`, and metabolic/regulatory GO-Plus definitions.

CKG-Pert uses this relation partition as a structured inductive bias for supervised prediction; ontology relations do not form a quantitative structural equation model mapping knockdown to downstream RNA abundance, and CKG-Pert propagates no structural equations across transcripts.

---

## 2. Verified GO-Plus OWL Relation Registry

Every ontology identifier used by `ckg_perturb/ontology.py` is verified programmatically against the pinned GO-Plus OWL JSON releases (`scripts/verify_ontology_ids.py`, output saved in [`results/verified_ontology_ids.json`](../results/verified_ontology_ids.json)):

| Identifier | Label | Semantic Role in `CKG-Pert` |
| :--- | :--- | :--- |
| `BFO:0000050` | `part_of` | Constitutive mereological closure (depth $\le 6$) |
| `BFO:0000051` | `has_part` | Constitutive inverse mereology |
| `BFO:0000066` | `occurs_in` | Constitutive process-to-compartment localization |
| `RO:0002588` | `results in assembly of` | Sharp GO-Plus BP→CC bridge (e.g., `BOP1` → `GO:0015934`) |
| `RO:0002592` | `results in organization of` | Sharp GO-Plus BP→CC bridge |
| `RO:0002590` | `results in disassembly of` | Sharp GO-Plus BP→CC bridge |
| `RO:0002215` | `capable of` | Sharp GO-Plus CC→MF/BP bridge |
| `RO:0002216` | `capable of part of` | Sharp GO-Plus CC→BP bridge |
| `RO:0004009` | `has primary input` | Sharp GO-Plus BP→CC/ChEBI bridge (e.g., `NMD3`, `LSG1` → `GO:0015934`) |
| `RO:0004008` | `has primary output` | Cross-ontology GO-Plus metabolic definition |
| `RO:0004007` | `has primary input or output` | Cross-ontology GO-Plus metabolic definition |
| `RO:0002211` | `regulates` | 1-hop regulatory target |
| `RO:0002212` | `negatively regulates` | 1-hop negative regulatory mechanism |
| `RO:0002213` | `positively regulates` | 1-hop positive regulatory mechanism |
| `RO:0002629` | `directly positively regulates` | 1-hop direct positive regulatory mechanism |
| `RO:0002630` | `directly negatively regulates` | 1-hop direct negative regulatory mechanism |
| `RO:0000057` | `has participant` | Cross-ontology external participant filler |
| `RO:0000087` | `has role` | ChEBI chemical functional role |

Thirteen overly generic hub terms (`GO:0005575`, `GO:0008150`, `GO:0003674`, `GO:0005622`, `GO:0005623`, `GO:0005737`, `GO:0005634`, `GO:0005829`, `GO:0016020`, `GO:0005886`, `GO:0005576`, `GO:0005615`, `GO:0110165`) are excluded from sharp cross-branch bridge targets (`GENERIC_SKIP_GO`).

---

## 3. Seven Frozen CKG-Pert Feature Blocks and Surgical Controls

`OntologyCKG.extract_ckg_v1_blocks(genes)` materializes the seven frozen blocks in `CKG_V1_BLOCKS` alongside controlled-ablation blocks:

| # | Block Key | Source & Construction | Feature Key Prefix |
| :-: | :--- | :--- | :--- |
| 1 | `complex` | Curated human Complex Portal macromolecular subunits (`2,229` complexes) | `CPX:...` |
| 2 | `goplus_enriched_dir` | Direct GAF annotations (excluding `NOT` and `ND`) enriched with sharp GO-Plus cross-branch bridge targets (`w=0.85` direct, `w=0.60` `part_of` whole) | `GO:...` |
| 3 | `part_of` | Transitive `BFO:0000050` (`part_of`, depth $\le 6$) + `BFO:0000066` (`occurs_in`) closures | `GO:...`, `OCC:GO:...` |
| 4 | `tax_go` | Transitive GO `is_a` ancestors (depth $\le 10$) | `GO:...` |
| 5 | `goplus_sharp_bridge` | Dedicated aligned space mapping direct subunit members (`w=1.0`), 2-hop `is_a` ancestors (`w=0.8`), and GO-Plus sharp cross-branch bridge factors (`w=1.0`, `part_of` whole `w=0.7`) onto shared bridge target nodes | `BR:GO:...` |
| 6 | `reg1_goplus_unsigned` | 1-hop targets of `RO:0002212`/`RO:0002213` and GO-Plus regulatory/metabolic axioms, aligned with direct/constitutive members of regulated processes | `GO:...` |
| 7 | `goplus_ext` | Cross-ontology external fillers (ChEBI, PR, CL, UBERON, SO), `RO:0000057` participants, and ChEBI `RO:0000087` functional roles (`w=0.7`) | `EXT:...`, `ROLE:...` |

Surgical control blocks:
- `untyped_go`: union of `direct_go`, `part_of`, and `tax_go` without relation separation.
- `GO_OBO_V1_BLOCKS`: `["complex", "direct_go", "part_of", "tax_go", "reg1_go_unsigned"]` loaded from a separate `OntologyCKG.load(..., include_ldefs=False)` instance (edge-only GO-Plus without `logicalDefinitionAxioms`; note that `go.obo` itself retains 9,878 `intersection_of` definitions, whereas this control removes all logical definitions).
- `flat_concat_goplus`: zero-overwrite concatenation of all seven blocks using uniquely prefixed keys `f"{block}::{feature}"`, preserving every membership value verbatim.
- `flat_non_cpx_goplus`: zero-overwrite concatenation of the six non-complex blocks (`goplus_enriched_dir`, `part_of`, `tax_go`, `goplus_sharp_bridge`, `reg1_goplus_unsigned`, `goplus_ext`) used in the 2-block `Complex Portal | flat non-complex GO` ablation (`cpx_vs_rest_2block_vi`).
- `random_7group_mkl_vi` (`make_random_feature_partition`): partitions the exact `flat_concat_goplus` feature set into 7 random blocks with matched feature counts, block normalization, and 7 tunable MKL weights.

Within every training split, feature columns are filtered strictly by training document frequency: $2 \le \mathrm{df}_{\mathrm{train}} \le 250$.

---

## 4. Empirical Residual-Agreement Weighting

Let $D_{\mathrm{train}} \in \mathbb{R}^{n_{\mathrm{tr}} \times M}$ denote control-subtracted training perturbation profiles ($M$ full-transcriptome genes in the standard estimator, or strictly the $M=1{,}000$ scored target readouts in `ckg_pert_top1000` and all neural plug-ins), $\tilde{D}_{\mathrm{train}} = D_{\mathrm{train}} - \bar{d}_{\mathrm{train}}$ their perturbation-specific residuals, and $R_{\mathrm{res}} \in \mathbb{R}^{n_{\mathrm{tr}} \times n_{\mathrm{tr}}}$ the row-wise Pearson correlation matrix of $\tilde{D}_{\mathrm{train}}$. For column $s_j = X_{\mathrm{train}, :, j}$ within block $b$, empirical off-diagonal residual agreement is:

$$a_j = \frac{s_j^\top R_{\mathrm{res}} s_j - \sum_{i=1}^{n_{\mathrm{tr}}} s_{ij}^2 R_{\mathrm{res}, ii}}{\left(\sum_{i=1}^{n_{\mathrm{tr}}} |s_{ij}|\right)^2 - \sum_{i=1}^{n_{\mathrm{tr}}} s_{ij}^2}.$$

Each feature receives weight:

$$w_j = \max(0, a_j)\cdot \mathrm{idf}_j^2, \qquad \mathrm{idf}_j = \log\frac{n_{\mathrm{tr}} + 1}{\mathrm{df}_j + 1} + 1.$$

Classes with zero or negative empirical coherence ($a_j \le 0$) are pruned strictly from training data. Scaling gene rows by $\sqrt{w_j}$ and L2-normalizing yields a positive semi-definite cosine kernel $K_b$ per block (`apply_weighted_kernel`).

---

## 5. Exact Full-Output Nested Inner-CV MKL and KRR

CKG-Pert combines block kernels via scale-normalized multiple kernel learning:

$$K_{\mathrm{comb}} = \frac{\sum_{b=1}^{7} \gamma_b K_b}{\sum_{b=1}^{7} \gamma_b}.$$

Block weights $\gamma_b$ and ridge regularization $\alpha$ are selected inside each training fold via nested 3-fold cross-validation (`optimize_mkl_mse`), refitting `df` filters and residual-agreement weights independently inside every inner fold (and grouping inner folds by Complex Portal connected components on `GWPS CPX-OOD` via `make_component_grouped_inner_splits`):

1. Two passes of coordinate search over $\gamma_b \in \{0, 0.1, 0.25, 0.5, 1.0, 2.0\}$ minimize **exact full-output inner-CV MSE** across all 1,000 target readouts $Y_{\mathrm{train}}$ directly via Cholesky factorization (zero low-rank target projection), scanning $\alpha \in \{0.3, 1.0, 3.0, 10.0\}$.
2. Exact full-output inner-CV MSE selects final $\alpha \in \{0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0\}$.
3. Unseen test predictions use kernel ridge regression with a constant offset ($10^4$) approximating an unpenalized intercept:

$$\hat{Y}_{\mathrm{test}} = (K_{\mathrm{test,train}} + 10^4)(K_{\mathrm{train,train}} + 10^4 + \alpha I)^{-1} Y_{\mathrm{train}}.$$

---

## 6. On-Target Knockdown Shift

Whenever a held-out perturbation target $g$ belongs to the scored top-1,000 readout gene set ($12.9\%$–$21.9\%$ of test perturbations across the five active screens; $6.9\%$ on prospective Orion HEK293T), `apply_self_knockdown_intervention` sets only the single self-coordinate $\hat{Y}_{g,g}$ to the median observed on-target shift across training perturbations present in the readout set ($-0.785$ to $-1.039$ log1p units on active screens, $-0.171$ on Orion HEK293T, computed from training data only). No structural intervention is propagated to other genes; every baseline and neural variant is crossed factorially without and with this on-target shift.

---

## 7. Leak-Free Pseudobulk Neural Plug-in Adapters

Every `(outer fold, seed)` splits outer training data into 85% inner training (`inner_tr`) and 15% early-stopping validation (`inner_va`) **first**, fitting all CKG document-frequency filters and residual-agreement weights on `inner_tr` using only the 1,000 scored target readouts. Note that these pseudobulk implementations follow upstream architectures and loss functions on the shared pseudobulk benchmark without re-benchmarking original single-cell checkpoints:

1. **TxPert (Exphormer-MG)** (`scripts/confirmatory_txpert.py`): Exphormer-MG (`no_basal_model=True`, pseudobulk loop) receiving 6-subgraph CKG multi-graph top-20 edge lists (or 7-subgraph STRING + CKG).
2. **PRESAGE** (`scripts/confirmatory_presage.py`, `scripts/orix_presage_benchmark.py`): `PathwayMLP` (`BatchNorm1d`, `LeakyReLU`) + batched 5-head `GATConv` star pooling (`GATPool`) with mask-aware `pathway_weight_vector` skip, pure MSE loss, `inner_tr`-only SVD projection for $>256$d sources, and leak-free 3-fold inner-CV `PRESAGE_KRR`. In the 5-block PRESAGE plug-in, the five exported blocks (`complex`, `goplus_enriched_dir`, `goplus_sharp_bridge`, `part_of`, `reg1_goplus_unsigned`) are combined in `PRESAGE_KRR` using fixed weights `(1.0, 0.7, 0.35, 0.25, 0.20)` in a `0.5/0.5` kernel blend with the 40-source PRESAGE kernel.
3. **PertAdapt (`genbio-ai/GB.Cell-3M`)** (`scripts/confirmatory_pertadapt.py`): `GEARS_Model_Pert_Adapter_New_aido` (`to_out`, `bn_emb`, 1-layer `SGConv`, `BatchNorm1d` `pert_fuse`, 8-head graph-masked `PertAdapterNew`, `bn_pert_base`, `BatchNorm1d` `recovery_w`, gene-specific heads) trained with the published adaptive DE+MSE **`loss_adapt`** on `inner_tr` top-20 largest-$|y|$ readouts.
