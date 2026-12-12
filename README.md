# CKG-Pert

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Ontology-typed causal knowledge graphs from GO-Plus OWL logical definitions and Complex Portal for predicting transcriptional responses to unseen genetic perturbations.**

---

## Overview

Graph neural networks, single-cell foundation adapters, and multi-source perturbation predictors typically flatten Gene Ontology (GO) annotations into untyped gene-similarity graphs or unstructured bag-of-terms tables. Flattening mixes macromolecular assemblies (`part_of`, protein complex membership) with tens of thousands of broad taxonomic subsumptions (`is_a`) and regulatory assertions while omitting OWL `EquivalentClasses` logical definitions in **GO-Plus**.

**CKG-Pert** preserves ontology relation types as a structured inductive bias for supervised prediction:

```mermaid
flowchart LR
    A["GO-Plus OWL (ELK) + GAF + Complex Portal"] --> B["7 Relation-Typed CKG Blocks"]
    B --> C["Empirical Residual-Agreement VI (train-only)"]
    C --> D["Scale-Normalized MKL + KRR (exact full-output inner CV)"]
    D --> E["On-Target Knockdown Shift do(g↓)"]
    C --> F["Leak-Free Inner-Train Plug-in Export"]
    F --> G["TxPert · PRESAGE (5-head GATPool) · PertAdapt (GB.Cell-3M)"]
```

1. **Seven semantically typed CKG blocks** materialized directly from ELK-classified GO-Plus OWL releases (`EquivalentClasses` cross-branch BP–CC–MF bridges, `part_of`/`occurs_in`, `is_a`, 1-hop regulatory targets, and cross-ontology ChEBI/PR/CL/UBERON/SO fillers) paired with human **Complex Portal** subunits.
2. **Empirical residual-agreement weighting (Version Invariance, VI)** weights every ontology class strictly from training perturbations via perturbation-specific residual Pearson agreement, pruning incoherent classes ($a_j \le 0$).
3. **Scale-normalized Multiple Kernel Learning (MKL)** learns block weights and ridge regularization minimizing exact full-output 3-fold inner-CV MSE directly via Cholesky factorization (component-grouped on complex-held-out OOD).
4. **Explicit on-target knockdown correction $\mathrm{do}(g\downarrow)$** replaces only the single self-coordinate $\hat{Y}_{g,g}$ with the training-median on-target shift whenever the target belongs to the 1,000 scored readouts, crossed factorially (OFF/ON) across baselines and neural models.
5. **Leak-free neural plug-in export** fits CKG blocks strictly on each inner training split (`inner_tr`) using only the 1,000 scored target readouts, exporting into faithful implementations of **TxPert** (Exphormer-MG), **PRESAGE** (5-head `GATConv` `GATPool` + `BatchNorm1d` `PathwayMLP` and matched 3-fold CV KRR), and **PertAdapt** (`genbio-ai/GB.Cell-3M`, `PertAdapterNew`, adaptive DE+MSE `loss_adapt`).

---

## Strictly Untouched Held-Out Benchmark Highlights

Primary evaluation uses the strictly untouched held-out splits ($n = 2{,}272$ perturbations across Nadig/GWPS fold 0 and Replogle K562/RPE1 seed 1, with zero overlap against Gate-1 development training or validation folds). Each cell shows perturbation-specific residual correlation $r_{\mathrm{sys}}$ ($\uparrow$) and magnitude-ranked top-20 control-delta MSE (`top20_mse`, $\downarrow$ in parentheses). Bold marks the best value per column within single-architecture models (upper rows) and multi-source/fused models (lower rows). Nadig CKG GO features use pre-May-2024 `go-plus-2023-11-15` and GAF rows dated `<= 2023-12-31` (Complex Portal and external neural bundles use pinned snapshots without historical rollback).

| Model | K562 ess ($n=272$) | RPE1 ess ($n=384$) | HepG2 ($n=432$) | Jurkat ($n=454$) | K562 GWPS ($n=730$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Constant train mean | 0.000 (0.203) | 0.000 (0.308) | 0.000 (0.195) | 0.000 (0.162) | 0.000 (0.075) |
| Curveball-shuffled CKG | 0.042 (0.202) | 0.043 (0.309) | 0.065 (0.195) | 0.055 (0.162) | 0.029 (0.075) |
| scGPT (frozen, mean fallback) | 0.061 (0.196) | 0.062 (0.322) | -- | -- | -- |
| GEARS (frozen) | 0.303 (0.173) | 0.037 (0.235) | -- | -- | -- |
| LPM two-sided (Ahlmann-Eltze) | 0.052 (0.197) | 0.065 (0.298) | 0.118 (0.176) | 0.088 (0.150) | 0.073 (0.072) |
| Untyped GO KRR (+ do) | 0.498 (0.105) | 0.396 (0.226) | 0.346 (0.133) | 0.311 (0.110) | 0.262 (0.057) |
| Complex Portal only + VI | 0.448 (0.126) | 0.384 (0.246) | 0.337 (0.153) | 0.310 (0.124) | 0.227 (0.065) |
| Flat concat GO-Plus + VI | 0.523 (0.113) | 0.432 (0.220) | 0.364 (0.138) | 0.321 (0.117) | 0.251 (0.060) |
| Random 7-group MKL + VI | 0.511 (0.110) | 0.425 (0.225) | 0.359 (0.141) | 0.312 (0.119) | 0.248 (0.061) |
| TxPert (untyped GO + do) | 0.373 (0.151) | 0.241 (0.288) | 0.251 (0.157) | 0.190 (0.138) | 0.025 (0.077) |
| TxPert (CKG + do) | 0.420 (0.142) | 0.317 (0.271) | 0.188 (0.171) | 0.217 (0.135) | 0.073 (0.070) |
| TxPert-MG (STRING + GO + do) | 0.439 (0.145) | 0.295 (0.274) | 0.317 (0.153) | 0.242 (0.135) | 0.066 (0.070) |
| TxPert-MG (STRING + CKG + do) | 0.457 (0.138) | 0.303 (0.272) | 0.315 (0.156) | 0.233 (0.138) | 0.084 (0.070) |
| PertAdapt (GB.Cell-3M, GO + do) | 0.301 (0.115) | 0.139 (0.204) | 0.167 (0.130) | 0.161 (0.104) | -- |
| PertAdapt (GB.Cell-3M, CKG + do) | 0.334 (0.100) | 0.139 **(0.187)** | 0.169 (0.133) | 0.134 **(0.099)** | -- |
| PRESAGE GAT NN (K35 + do) | 0.455 (0.120) | 0.366 (0.236) | 0.311 (0.131) | 0.282 (0.115) | 0.174 (0.060) |
| PRESAGE GAT NN (F40 + do) | 0.497 (0.112) | 0.436 (0.216) | 0.366 **(0.123)** | 0.318 (0.107) | 0.217 (0.058) |
| CKG-Pert (standalone) | **0.555** **(0.097)** | **0.463** (0.209) | **0.396** (0.129) | **0.361** (0.102) | **0.287** **(0.055)** |
| PRESAGE GAT NN (K35 + CKG + do) | 0.488 (0.108) | 0.395 (0.229) | 0.333 (0.126) | 0.298 (0.109) | 0.187 (0.059) |
| PRESAGE GAT NN (F40 + CKG + do) | 0.513 (0.103) | 0.461 (0.212) | 0.377 (0.123) | 0.330 (0.104) | 0.209 (0.056) |
| PRESAGE KRR (F40 + CKG + do) | 0.568 (0.090) | 0.522 (0.198) | 0.431 (0.118) | 0.385 (0.095) | 0.300 (0.052) |
| STRING + CKG-Pert | 0.574 (0.091) | 0.485 (0.198) | 0.417 (0.121) | 0.381 (0.101) | 0.292 (0.054) |
| Cross-screen (Track B) + do | 0.538 (0.092) | 0.505 (0.184) | 0.516 (0.094) | 0.494 (0.076) | 0.318 (0.053) |
| Cross-screen + CKG-Pert | **0.632** **(0.072)** | **0.562** **(0.171)** | **0.534** **(0.091)** | **0.504** **(0.073)** | **0.350** **(0.048)** |

On the zero-mate complex-held-out out-of-distribution split (`GWPS CPX-OOD`, $n = 3{,}646$, 2,521 Complex Portal connected components, component-grouped inner CV), standalone **CKG-Pert** shifts kernel mass from Complex Portal (`16.5%`) onto GO-Plus direct and bridge blocks (`44.2%`), reaching full-CV $r_{\mathrm{sys}} = 0.2052$ (`0.2360` with `do`, vs `0.2097` for zero-overwrite flat concatenation and `0.1014` for Complex-only). Full untouched and full-CV paired confidence intervals, seed SDs, and Holm-Bonferroni significance tables are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md).

---

## Installation

`ckg-perturb` requires Python $\ge 3.10$ and uses [`uv`](https://docs.astral.sh/uv/) for deterministic dependency management:

```bash
git clone https://github.com/bio-ontology-research-group/ckg-perturb.git
cd ckg-perturb
uv sync
```

Optional dependency groups:

```bash
# Development & unit test suite (pytest)
uv sync --extra dev

# GPU neural plug-in baselines (PyTorch, PyG, transformers, safetensors, huggingface_hub)
uv sync --extra neural
```

Standard `pip` installation is also supported:

```bash
pip install -e .
```

---

## Quick Verification (Offline)

Verify the package invariants, synthetic GO-Plus OWL bridge extraction, `include_ldefs=False` isolation, zero-overwrite flat concatenation, membership-preserving random 7-group partition, exact full-output MKL MSE, two-sided LPM, component-grouped inner CV, command-level benchmark smoke execution, and frozen contract digest without downloading external datasets:

```bash
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
```

---

## Minimal Python API Example

```python
import numpy as np
from ckg_perturb import (
    CKG_V1_BLOCKS,
    OntologyCKG,
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_kernels,
    evaluate_predictions,
    krr_fit_predict,
    optimize_mkl_mse,
    summarize_metrics,
    version_invariant_kernel_loo,
)

# 1. Load ELK-classified GO-Plus OWL JSON, human GAF (optional temporal cutoff), and Complex Portal
ckg = OntologyCKG.load(
    go_plus_elk_json="data/go/go-plus-2025-10-10-elk.json",
    gaf_gz="data/complexes/goa_human.gaf.gz",
    complex_portal_tsv="data/complexes/complexportal_9606.tsv",
    gaf_date_cutoff=None,  # set "20231231" for pre-May-2024 Nadig temporal holdout
    include_ldefs=True,    # set False for true go.obo baseline without logicalDefinitionAxioms
)

# 2. Materialize all seven semantically typed CKG-Pert feature blocks
all_genes = train_genes + test_genes
n_tr = len(train_genes)
train_idx = np.arange(n_tr)
blocks = ckg.extract_ckg_v1_blocks(all_genes)

# 3. Build train-frequency-filtered design matrices and fit VI kernels strictly on train
X_blocks = {}
K_blocks = {}
for b in CKG_V1_BLOCKS:
    Xb, _ = build_feature_matrix(all_genes, blocks[b], train_idx, min_train_df=2, max_train_df=250)
    _, w_b = version_invariant_kernel_loo(Xb[:n_tr], D_train_full, power=1.0, with_idf=True)
    X_blocks[b] = Xb
    K_blocks[b] = apply_weighted_kernel(Xb, w_b)

# 4. Combine blocks with MKL weights (learned via exact full-output optimize_mkl_mse) & predict
K_comb = combine_kernels(K_blocks, learned_weights)
pred = krr_fit_predict(K_comb[:n_tr, :n_tr], K_comb[n_tr:, :n_tr], D_train_top, alpha=learned_alpha)

# 5. Apply explicit on-target knockdown correction do(g↓)
pred = apply_self_knockdown_intervention(pred, test_genes, readout_genes_top, train_genes, D_train_top)

# 6. Score against held-out test deltas
metrics = summarize_metrics(evaluate_predictions(pred, D_test_top, D_train_top.mean(axis=0)))
```

See [scripts/run_confirmatory_ckg.py](scripts/run_confirmatory_ckg.py) for the complete nested 3-fold inner-CV loop.

---

## Documentation

| Guide | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Formal CKG semantics, GO-Plus OWL relation registry, 7 feature blocks, empirical VI, exact full-output MKL-KRR, $\mathrm{do}(g\downarrow)$, and faithful neural plug-ins |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public data sources, `INPUT_MANIFEST.sha256`, `prepare_pseudobulk.py`, bundled split JSONs, temporal cutoffs, and step-by-step reproduction commands |
| [docs/INPUT_MANIFEST.sha256](docs/INPUT_MANIFEST.sha256) | SHA-256 digests and sizes of pinned ontology, screen, split, and external cache inputs |
| [docs/api_reference.md](docs/api_reference.md) | Complete module-by-module reference for `ckg_perturb.{config,ontology,models,datasets,metrics}` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Contract-to-analysis mapping (H1–H5, S1–S2, E1–E2), learned MKL block shares, GO-Plus bridge diagnostics, and boundary conditions |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Frozen confirmatory contract committed prior to test-split scoring (`CONFIRMATORY_CONTRACT.sha256`) |
| [REPRODUCE.md](REPRODUCE.md) | Quick command cheat-sheet for reproducing all benchmarks, tables, and figures |

---

## Repository Structure

```text
ckg-perturb/
├── ckg_perturb/                  # Core Python library
│   ├── config.py                 # Environment-driven path configuration (CKG_DATA_ROOT, etc.)
│   ├── ontology.py               # GO-Plus OWL JSON parser (include_ldefs flag), GAF filter, Complex Portal, 7 blocks
│   ├── models.py                 # Empirical VI, exact full-output MKL, KRR, two-sided LPM, do(g↓), curveball, rand-7
│   ├── datasets.py               # Anti-leakage Perturb-seq loaders (Replogle, Nadig, GWPS, CPX-OOD)
│   └── metrics.py                # r_sys, r_sys20, r_delta, L2, centroid, retrieval, top20_mse, cluster CIs, Holm
├── manifests/splits/             # Bundled split JSONs for all 6 evaluations
├── scripts/                      # Confirmatory benchmark, preprocessing, verification, and plotting scripts
│   ├── prepare_pseudobulk.py     # Public h5ad -> pseudobulk.npz + split JSON reconstruction recipe
│   ├── run_confirmatory_ckg.py   # Standalone CKG-Pert + 38 controlled/factorial variants + prediction archival
│   ├── eval_frozen_gears_scgpt.py# Frozen GEARS & scGPT evaluation on identical splits
│   ├── confirmatory_presage.py   # Faithful 5-head GATPool PRESAGE & leak-free 3-fold CV KRR + factorial CKG
│   ├── confirmatory_txpert.py    # Unmodified TxPert (Exphormer-MG) + leak-free factorial CKG multi-graph
│   ├── confirmatory_pertadapt.py # Faithful PertAdapt (GB.Cell-3M, loss_adapt) + leak-free factorial CKG
│   ├── compile_confirmatory_results.py # Strict alignment, untouched/full CIs, seed SDs, global Holm, LaTeX tables
│   ├── make_ismb_figures.py      # Vector PDF figures (Okabe-Ito colorblind-safe palette)
│   ├── diagnose_goplus_bridges.py# Learned MKL weight shares & bridged-noCPX diagnostic analysis
│   ├── toy_verify.py             # Biological sanity checks (RPL5/BOP1/NMD3/TORC1) & planted-error tests
│   └── verify_ontology_ids.py    # Programmatic verification of all cited GO/RO/BFO/ChEBI IDs & counts
├── tests/                        # Offline unit, invariant, and command-level smoke tests (pytest)
├── docs/                         # Technical, reproduction, SHA256 manifest, API, and results documentation
├── results/                      # Saved confirmatory JSON summaries, diagnostics, and verified IDs
├── CONFIRMATORY_CONTRACT.*       # Frozen pre-test specification & SHA-256 digest
├── CITATION.cff                  # Citation metadata
└── LICENSE                       # MIT License
```

---

## Citation

If you use `CKG-Pert` or its Perturb-seq benchmarks, please cite this repository (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{hoehndorf2026ckgperturb,
  author  = {Hoehndorf, Robert},
  title   = {Ontology-typed causal knowledge graphs for perturbation prediction},
  year    = {2026},
  url     = {https://github.com/bio-ontology-research-group/ckg-perturb},
  license = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
