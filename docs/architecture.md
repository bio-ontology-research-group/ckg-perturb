# CKG-Pert Architecture and Mathematical Specification

This document details the formal semantics, ontology axiom extraction, kernel learning formulation, causal intervention operator, and neural plug-in interfaces implemented in `ckg_perturb`.

---

## 1. Stratified Causal-Ontological Knowledge Graph

A causal knowledge graph is defined as a tuple $G = (O, V, R, \Pi)$, where:

- $O$ is an ELK-classified OWL description-logic ontology (`go-plus-2025-10-10` for Replogle benchmarks; pre-May-2024 `go-plus-2023-11-15` for Nadig benchmarks),
- $V$ is a set of named ontology classes representing molecular assemblies, biological processes, molecular functions, cellular components, and external chemical/protein entities,
- $R$ is a set of typed relation instances over $V$, and
- $\Pi$ is a finite registry of OWL axiom patterns mapping ontological entailments into three semantic classes:
  1. **Constitutive definitions**: macromolecular complex membership (Complex Portal), `BFO:0000050` (`part_of`), `BFO:0000066` (`occurs_in`), and sharp cross-branch GO-Plus `EquivalentClasses` bridges.
  2. **Disjunctive taxonomic subsumptions**: `is_a` subclass hierarchies.
  3. **Causal mechanisms**: directed regulatory relations (`RO:0002211`, `RO:0002212`, `RO:0002213`, `RO:0002629`, `RO:0002630`) and metabolic/regulatory GO-Plus definitions.

Under stratified causal-ontological semantics, CRISPR interference lowers the target transcript $g$ (`do(g↓)`), inducing an immediate structural deficit in every constitutive assembly containing $g$, whereas broad taxonomic superclasses group mechanistically heterogeneous genes and regulatory edges experience feedback remodeling in 7–8 day steady-state Perturb-seq screens.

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

## 3. Seven Frozen CKG-Pert Feature Blocks

`OntologyCKG.extract_ckg_v1_blocks(genes)` materializes the seven frozen blocks in `CKG_V1_BLOCKS` alongside exact controlled-ablation blocks:

| # | Block Key | Source & Construction | Feature Key Prefix |
| :-: | :--- | :--- | :--- |
| 1 | `complex` | Curated human Complex Portal macromolecular subunits (`2,229` complexes) | `CPX:...` |
| 2 | `goplus_enriched_dir` | Direct GAF annotations (excluding `NOT` and `ND`) enriched with sharp GO-Plus cross-branch bridge targets (`w=0.85` direct, `w=0.60` `part_of` whole) | `GO:...` |
| 3 | `part_of` | Transitive `BFO:0000050` (`part_of`, depth $\le 6$) + `BFO:0000066` (`occurs_in`) closures | `GO:...`, `OCC:GO:...` |
| 4 | `tax_go` | Transitive GO `is_a` ancestors (depth $\le 10$) | `GO:...` |
| 5 | `goplus_sharp_bridge` | Dedicated aligned space mapping direct subunit members (`w=1.0`), 2-hop `is_a` ancestors (`w=0.8`), and GO-Plus sharp cross-branch bridge factors (`w=1.0`, `part_of` whole `w=0.7`) onto shared bridge target nodes | `BR:GO:...` |
| 6 | `reg1_goplus_unsigned` | 1-hop targets of `RO:0002212`/`RO:0002213` and GO-Plus regulatory/metabolic axioms, aligned with direct/constitutive members of regulated processes (unsigned for 7-day steady-state Perturb-seq) | `GO:...` |
| 7 | `goplus_ext` | Cross-ontology external fillers (ChEBI, PR, CL, UBERON, SO), `RO:0000057` participants, and ChEBI `RO:0000087` functional roles (`w=0.7`) | `EXT:...`, `ROLE:...` |

Controlled-ablation blocks materialized by the same call:
- `untyped_go`: union of `direct_go`, `part_of`, and `tax_go` without relation separation.
- `GO_OBO_V1_BLOCKS`: `["complex", "direct_go", "part_of", "tax_go", "reg1_go_unsigned"]` (identical MKL/VI architecture without GO-Plus `EquivalentClasses` axioms).
- `flat_all_goplus`: exact union of all materialized facts across `CKG_V1_BLOCKS` (prefixing `reg1_goplus_unsigned` with `R:`), evaluated under identical Proposition 1 VI weighting to isolate relation separation from input information.

Within every training split, feature columns are filtered strictly by training document frequency: $2 \le \mathrm{df}_{\mathrm{train}} \le 250$.

---

## 4. Proposition 1 Version Invariance (VI) Weighting

Let $D_{\mathrm{train}} \in \mathbb{R}^{n_{\mathrm{tr}} \times M}$ denote full-transcriptome control-subtracted training perturbation profiles, $\tilde{D}_{\mathrm{train}} = D_{\mathrm{train}} - \bar{d}_{\mathrm{train}}$ their perturbation-specific residuals, and $R_{\mathrm{res}} \in \mathbb{R}^{n_{\mathrm{tr}} \times n_{\mathrm{tr}}}$ the row-wise Pearson correlation matrix of $\tilde{D}_{\mathrm{train}}$. For column $s_j = X_{\mathrm{train}, :, j}$ within block $b$, empirical off-diagonal residual agreement is:

$$a_j = \frac{s_j^\top R_{\mathrm{res}} s_j - \sum_{i=1}^{n_{\mathrm{tr}}} s_{ij}^2 R_{\mathrm{res}, ii}}{\left(\sum_{i=1}^{n_{\mathrm{tr}}} |s_{ij}|\right)^2 - \sum_{i=1}^{n_{\mathrm{tr}}} s_{ij}^2}.$$

Each feature receives weight:

$$w_j = \max(0, a_j)\cdot \mathrm{idf}_j^2, \qquad \mathrm{idf}_j = \log\frac{n_{\mathrm{tr}} + 1}{\mathrm{df}_j + 1} + 1.$$

Classes with zero or negative empirical coherence ($a_j \le 0$) are automatically pruned strictly from training data. Scaling all gene rows by $\sqrt{w_j}$ and L2-normalizing yields a positive semi-definite cosine kernel $K_b$ per block (`apply_weighted_kernel`).

---

## 5. Nested Inner-CV Scale-Normalized MKL and KRR

CKG-Pert combines block kernels via scale-normalized multiple kernel learning:

$$K_{\mathrm{comb}} = \frac{\sum_{b=1}^{7} \gamma_b K_b}{\sum_{b=1}^{7} \gamma_b}.$$

To prevent any test-split leakage, block weights $\gamma_b$ and ridge regularization $\alpha$ are selected strictly inside each training fold via nested 3-fold cross-validation (`optimize_mkl_mse`), refitting Proposition 1 VI weights independently inside every inner fold:

1. Two passes of coordinate search over $\gamma_b \in \{0, 0.1, 0.25, 0.5, 1.0, 2.0\}$ minimize exact inner-CV MSE in the top-64 orthonormal singular-value subspace of $Y_{\mathrm{train}}$ (mathematically equivalent to full-space MSE up to a constant orthogonal remainder), scanning $\alpha \in \{0.3, 1.0, 3.0, 10.0\}$.
2. Full 1,000-gene inner-CV MSE selects final $\alpha \in \{0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0\}$.
3. Unseen test predictions use kernel ridge regression with a large constant offset ($10^4$) approximating an unpenalized intercept:

$$\hat{Y}_{\mathrm{test}} = (K_{\mathrm{test,train}} + 10^4)(K_{\mathrm{train,train}} + 10^4 + \alpha I)^{-1} Y_{\mathrm{train}}.$$

---

## 6. Explicit On-Target Knockdown Intervention $\mathrm{do}(g\downarrow)$

Whenever a held-out perturbation target $g$ belongs to the scored top-1,000 readout gene set ($12.9\%$–$21.9\%$ of test perturbations across the five screens), `apply_self_knockdown_intervention` sets its predicted self-expression shift $\hat{Y}_{g,g}$ to the median observed on-target shift across training perturbations present in the readout set ($-0.785$ to $-1.039$ log1p units, computed strictly on training data).

---

## 7. Zero-Architecture-Change Neural Plug-in Adapters

Training-fitted VI-weighted CKG representations export directly into three published neural architectures without modifying any internal layers:

1. **TxPert (Exphormer-MG)** (`scripts/confirmatory_txpert.py`): Converts the training-fitted VI-weighted CKG union kernel and five individual semantic block kernels (`complex`, `goplus_enriched_dir`, `goplus_sharp_bridge`, `reg1_goplus_unsigned`, `tax_go`) into PyG top-$k$ (`k=20`) edge lists matching TxPert's `GSPGraph.process_graph(mode="top_20")` format. Evaluated both standalone (6-subgraph CKG multi-graph) and fused with STRING v11.5 (7-subgraph multi-graph).
2. **PRESAGE** (`scripts/confirmatory_presage.py`): Appends five training-fitted VI-weighted SVD/dense CKG feature blocks to each published PRESAGE Zenodo knowledge tier (`MSigDB_GO`, `Knowledge_35`, `Full_40`), evaluated under both the PRESAGE PyTorch attention-pooling network and matched `PRESAGE_KRR`.
3. **PertAdapt (`genbio-ai/GB.Cell-3M`)** (`scripts/confirmatory_pertadapt.py`): Uses frozen open HuggingFace `genbio-ai/GB.Cell-3M` (`aido_cell_3m`, 128-d per gene) basal embeddings computed via exact depth-token preprocessing and a FlashAttention-2-compatible PyTorch SDPA shim, replacing PertAdapt's untyped GO `SGConv` perturbation graph and untyped GO `PertAdapterNew` readout attention mask with our VI-weighted GO-Plus CKG graph and constitutive CKG readout mask.
