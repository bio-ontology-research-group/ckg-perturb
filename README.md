# CKG-Pert

Ontology-typed causal knowledge graphs built from **GO-Plus OWL logical definitions** and **Complex Portal** for predicting transcriptional responses to unseen genetic perturbations in Perturb-seq screens.

## Overview

Existing graph neural networks, single-cell foundation adapters, and multi-source perturbation predictors flatten Gene Ontology (GO) annotations into untyped gene-similarity graphs or unstructured feature tables. **CKG-Pert** preserves the semantic distinction between constitutive macromolecular assemblies, cross-branch OWL logical definitions, taxonomic subsumptions, and regulatory mechanisms:

1. **Seven semantically typed CKG blocks** materialized directly from ELK-classified GO-Plus OWL releases (`EquivalentClasses` cross-branch bridges, `part_of`, `occurs_in`, `is_a`, 1-hop regulatory edges, and external ChEBI/PR/CL/UBERON/SO fillers) paired with human Complex Portal subunits.
2. **Proposition 1 Version Invariance (VI)** weighting computed strictly on training perturbations from empirical perturbation-specific residual agreement, automatically pruning incoherent classes ($a_j \le 0$).
3. **Scale-normalized Multiple Kernel Learning (MKL)** optimizing block weights and ridge regularization via exact nested inner-cross-validation mean squared error without accessing held-out labels.
4. **Explicit causal self-knockdown intervention** $\mathrm{do}(g\downarrow)$ estimating the on-target transcript shift from training data whenever the perturbed gene belongs to the scored readout set.
5. **Zero-architecture-change neural plug-in export** supplying training-fitted Version-Invariant CKG multi-graphs, feature blocks, and constitutive readout masks directly into published **TxPert** (Exphormer-MG), **PRESAGE**, and **PertAdapt** (`GB.Cell-3M`) architectures.

## Installation

`ckg-perturb` uses Python $\ge 3.10$ and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/bio-ontology-research-group/ckg-perturb.git
cd ckg-perturb
uv sync
```

For GPU neural plug-in reproductions (TxPert, PRESAGE, PertAdapt), install PyTorch with CUDA support plus `torch-geometric`, `transformers`, `safetensors`, and `huggingface_hub`.

## Quick verification

Run the self-contained synthetic verification suite (including planted-error checks for feature weighting, MKL invariance, and anti-leakage guards) and verify the frozen confirmatory contract digest:

```bash
uv run python scripts/toy_verify.py
sha256sum -c CONFIRMATORY_CONTRACT.sha256
```

## Package layout

- `ckg_perturb/ontology.py`: GO-Plus OWL JSON parser, GAF loader with temporal cutoff filtering, Complex Portal loader, seven-block CKG materialization (`CKG_V1_BLOCKS`), `go.obo` ablation blocks (`GO_OBO_V1_BLOCKS`), and identical-fact flat tables.
- `ckg_perturb/models.py`: Proposition 1 Version Invariance feature weighting, nested inner-CV MKL coordinate search, exact MSE kernel ridge regression, explicit $\mathrm{do}(g\downarrow)$ intervention, and curveball degree-preserving bipartite shuffling.
- `ckg_perturb/datasets.py`: Confirmatory benchmark loaders for Replogle K562/RPE1 essential, Nadig HepG2/Jurkat (5-fold outer CV), Replogle K562 GWPS (5-fold outer CV), and zero-leakage complex-held-out `GWPS CPX-OOD` splits.
- `ckg_perturb/metrics.py`: Systema $r_{\mathrm{sys}}$, $r_{\mathrm{sys20}}$, raw delta correlation $r_\Delta$, $L_2$, centroid accuracy, TxPert retrieval, PertAdapt `top20_mse`, paired gene-cluster bootstrap CIs, and Holm-Bonferroni sign-flip permutation tests.
- `CONFIRMATORY_CONTRACT.json` / `CONFIRMATORY_CONTRACT.md` / `CONFIRMATORY_CONTRACT.sha256`: Frozen confirmatory specification committed prior to scoring any confirmatory test split.

## Reproducing confirmatory benchmarks

Full step-by-step instructions, public data URLs, temporal ontology cutoffs, and scripts for all five Perturb-seq screens, the `GWPS CPX-OOD` split, neural SOTA plug-ins, and publication tables/figures are documented in [REPRODUCE.md](REPRODUCE.md).

## License

Released under the [MIT License](LICENSE).
