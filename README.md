# CKG-Pert

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Ontology-typed causal knowledge graphs from GO-Plus OWL logical definitions and Complex Portal for predicting transcriptional responses to unseen genetic perturbations.**

---

## Overview

Graph neural networks, single-cell foundation adapters, and multi-source perturbation predictors typically flatten Gene Ontology (GO) annotations into untyped gene-similarity graphs or unstructured bag-of-terms tables. Flattening conflates constitutive macromolecular assemblies (`part_of`, protein complex membership) with tens of thousands of broad taxonomic subsumptions (`is_a`) and regulatory assertions while omitting OWL `EquivalentClasses` logical definitions in **GO-Plus**.

**CKG-Pert** preserves causal-ontological relation semantics end to end:

```mermaid
flowchart LR
    A["GO-Plus OWL (ELK) + GAF + Complex Portal"] --> B["7 Typed CKG Feature Blocks"]
    B --> C["Proposition 1 Version Invariance (train-only)"]
    C --> D["Scale-Normalized MKL + KRR (nested 3-fold CV)"]
    D --> E["Explicit Knockdown do(g↓)"]
    C --> F["Zero-Architecture-Change Plug-in Export"]
    F --> G["TxPert · PRESAGE · PertAdapt (GB.Cell-3M)"]
```

1. **Seven semantically typed CKG blocks** materialized directly from ELK-classified GO-Plus OWL releases (`EquivalentClasses` cross-branch BP–CC–MF bridges, `part_of`/`occurs_in`, `is_a`, 1-hop regulatory targets, and cross-ontology ChEBI/PR/CL/UBERON/SO fillers) paired with human **Complex Portal** subunits.
2. **Proposition 1 Version Invariance (VI)** weights every ontology class strictly from training perturbations via perturbation-specific residual Pearson agreement, automatically pruning incoherent classes ($a_j \le 0$).
3. **Scale-normalized Multiple Kernel Learning (MKL)** learns block weights and ridge regularization via exact nested 3-fold inner-CV mean squared error without accessing held-out labels.
4. **Explicit causal intervention $\mathrm{do}(g\downarrow)$** applies the training-estimated median on-target transcript shift whenever the perturbed target gene belongs to the scored readout gene set.
5. **Neural plug-in compatibility** exports training-fitted VI-weighted CKG multi-graphs, feature blocks, and constitutive readout masks directly into published **TxPert** (Exphormer-MG), **PRESAGE**, and **PertAdapt** (`genbio-ai/GB.Cell-3M`) architectures without altering their layers.

---

## Confirmatory Benchmark Highlights

All results follow the pre-committed [CONFIRMATORY_CONTRACT.json](CONFIRMATORY_CONTRACT.json) (frozen at commit `25e1615` before touching any confirmatory test split). Each cell shows perturbation-specific residual correlation $r_{\mathrm{sys}}$ ($\uparrow$) and top-20 DE MSE (`top20_mse`, $\downarrow$ in parentheses). Bold marks the best value per column among standalone models (upper rows) and among plug-in or fused models (lower rows). Nadig HepG2 and Jurkat enforce strict pre-May-2024 GO-Plus (`2023-11-15`) and GAF (`<= 2023-12-31`) temporal cutoffs.

| Model | K562 ess ($n=544$) | RPE1 ess ($n=768$) | HepG2 ($n=2{,}160$) | Jurkat ($n=2{,}270$) | K562 GWPS ($n=3{,}646$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Constant train mean | 0.000 (0.219) | 0.000 (0.312) | 0.000 (0.221) | 0.000 (0.173) | 0.000 (0.079) |
| Curveball-shuffled CKG | 0.058 (0.218) | 0.030 (0.313) | 0.083 (0.220) | 0.047 (0.173) | 0.026 (0.079) |
| scGPT (frozen, mean fallback) | 0.054 (0.208) | 0.060 (0.332) | -- | -- | -- |
| GEARS (frozen) | 0.281 (0.180) | 0.062 (0.245) | -- | -- | -- |
| LPM co-expression (self-trained) | 0.113 (0.208) | 0.131 (0.303) | 0.205 (0.197) | 0.154 (0.163) | 0.120 (0.075) |
| Untyped GO KRR | 0.479 (0.132) | 0.389 (0.232) | 0.328 (0.162) | 0.285 (0.138) | 0.235 (0.065) |
| Flat GO-Plus + VI (same facts) | 0.517 (0.124) | 0.418 (0.224) | 0.371 (0.157) | 0.321 (0.131) | 0.253 (0.063) |
| TxPert (untyped GO) | 0.313 (0.177) | 0.216 (0.294) | 0.211 (0.195) | 0.137 (0.164) | 0.021 (0.082) |
| TxPert + CKG + do($g\downarrow$) | 0.412 (0.153) | 0.300 (0.277) | 0.250 (0.181) | 0.221 (0.148) | 0.075 (0.074) |
| TxPert-MG (STRING + GO) | 0.410 (0.171) | 0.275 (0.283) | 0.285 (0.188) | 0.210 (0.159) | 0.014 (0.079) |
| TxPert-MG (STRING + CKG + do) | 0.438 (0.153) | 0.300 (0.273) | 0.301 (0.176) | 0.218 (0.149) | 0.071 (0.074) |
| PertAdapt (GB.Cell-3M, GO) | 0.386 (0.164) | 0.227 (0.289) | 0.261 (0.181) | 0.230 (0.152) | -- |
| PertAdapt (GB.Cell-3M, CKG + do) | 0.448 (0.138) | 0.321 (0.266) | 0.285 (0.169) | 0.270 (0.137) | -- |
| PRESAGE NN (Knowledge 35) | 0.470 (0.132) | 0.386 (0.233) | 0.360 (0.153) | 0.304 (0.131) | 0.228 (0.067) |
| PRESAGE NN (Full 40) | 0.506 (0.126) | **0.445** (0.214) | 0.395 (0.144) | 0.342 (0.126) | 0.270 (0.063) |
| CKG-Pert (standalone) | **0.542** **(0.107)** | 0.440 **(0.211)** | **0.401** **(0.140)** | **0.365** **(0.120)** | **0.300** **(0.058)** |
| PRESAGE NN (Full 40 + CKG + do) | 0.542 (0.104) | 0.466 (0.210) | 0.420 (0.130) | 0.371 (0.111) | 0.296 (0.057) |
| STRING + CKG-Pert | 0.569 (0.101) | 0.459 (0.201) | 0.419 (0.133) | 0.374 (0.113) | 0.308 (0.057) |
| Cross-screen (Track B) + CKG-Pert | **0.630** **(0.079)** | **0.555** **(0.167)** | **0.547** **(0.100)** | **0.509** **(0.084)** | **0.374** **(0.050)** |

On the zero-leakage complex-held-out out-of-distribution split (`GWPS CPX-OOD`, $n=3{,}646$, 0 shared complex mates between train and test), standalone **CKG-Pert** reaches **$r_{\mathrm{sys}} = 0.249$** vs `0.199` for identical-fact `Flat+VI`, `0.185` for untyped GO, and `0.024` for curveball-shuffled controls. Full paired confidence intervals and Holm-Bonferroni significance tables are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md).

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

Verify the package invariants, synthetic GO-Plus OWL bridge extraction, Version Invariance pruning, MKL/KRR pipeline, curveball degree preservation, and the frozen confirmatory contract digest without downloading external datasets:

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
)

# 2. Materialize all seven semantically typed CKG-Pert feature blocks
all_genes = train_genes + test_genes
n_tr = len(train_genes)
train_idx = np.arange(n_tr)
blocks = ckg.extract_ckg_v1_blocks(all_genes)

# 3. Build train-frequency-filtered design matrices and fit Proposition 1 VI kernels strictly on train
X_blocks = {}
K_blocks = {}
for b in CKG_V1_BLOCKS:
    Xb, _ = build_feature_matrix(all_genes, blocks[b], train_idx, min_train_df=2, max_train_df=250)
    _, w_b = version_invariant_kernel_loo(Xb[:n_tr], D_train_full, power=1.0, with_idf=True)
    X_blocks[b] = Xb
    K_blocks[b] = apply_weighted_kernel(Xb, w_b)

# 4. Combine blocks with MKL weights (learned via optimize_mkl_mse on 3-fold inner CV) & predict
K_comb = combine_kernels(K_blocks, learned_weights)
pred = krr_fit_predict(K_comb[:n_tr, :n_tr], K_comb[n_tr:, :n_tr], D_train_top, alpha=learned_alpha)

# 5. Apply explicit causal on-target knockdown intervention do(g↓)
pred = apply_self_knockdown_intervention(pred, test_genes, readout_genes_top, train_genes, D_train_top)

# 6. Score against held-out test deltas
metrics = summarize_metrics(evaluate_predictions(pred, D_test_top, D_train_top.mean(axis=0)))
```

See [scripts/run_confirmatory_ckg.py](scripts/run_confirmatory_ckg.py) for the complete nested 3-fold inner-CV loop.

---

## Documentation

| Guide | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Formal CKG semantics, GO-Plus OWL relation registry, 7 feature blocks, Proposition 1 VI, nested MKL-KRR, $\mathrm{do}(g\downarrow)$, and neural plug-ins |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public data sources, `CKG_DATA_ROOT` / `CKG_EXTERNAL_DIR` layout, temporal cutoffs, and step-by-step reproduction commands |
| [docs/api_reference.md](docs/api_reference.md) | Complete module-by-module reference for `ckg_perturb.{config,ontology,models,datasets,metrics}` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Pre-registered hypotheses (H1–H5), learned MKL block shares, GO-Plus bridge diagnostics, and boundary conditions |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Frozen confirmatory contract committed prior to test-split scoring (`CONFIRMATORY_CONTRACT.sha256`) |
| [REPRODUCE.md](REPRODUCE.md) | Quick command cheat-sheet for reproducing all benchmarks, tables, and figures |

---

## Repository Structure

```text
ckg-perturb/
├── ckg_perturb/                  # Core Python library
│   ├── config.py                 # Environment-driven path configuration (CKG_DATA_ROOT, etc.)
│   ├── ontology.py               # GO-Plus OWL JSON parser, GAF temporal filter, Complex Portal, 7 blocks
│   ├── models.py                 # Proposition 1 VI, scale-normalized MKL, KRR, do(g↓), curveball
│   ├── datasets.py               # Anti-leakage Perturb-seq loaders (Replogle, Nadig, GWPS, CPX-OOD)
│   └── metrics.py                # r_sys, r_sys20, r_delta, L2, centroid, retrieval, top20_mse, CIs, Holm
├── scripts/                      # Confirmatory benchmark, verification, and plotting scripts
│   ├── run_confirmatory_ckg.py   # Standalone CKG-Pert + 14 controlled ablations + STRING/Track-B fusion
│   ├── eval_frozen_gears_scgpt.py# Frozen GEARS & scGPT evaluation on identical splits
│   ├── confirmatory_presage.py   # PRESAGE (KRR & PyTorch NN) + CKG plug-in across 3 tiers
│   ├── confirmatory_txpert.py    # Unmodified TxPert (Exphormer-MG) + CKG multi-graph plug-in
│   ├── confirmatory_pertadapt.py # PertAdapt (GB.Cell-3M) + CKG perturbation/readout plug-in
│   ├── compile_confirmatory_results.py # Strict alignment checks, CIs, Holm tests, LaTeX tables
│   ├── make_ismb_figures.py      # Vector PDF figures (Okabe-Ito colorblind-safe palette)
│   ├── diagnose_goplus_bridges.py# Learned MKL weight shares & bridged-noCPX diagnostic analysis
│   ├── toy_verify.py             # Biological sanity checks (RPL5/BOP1/NMD3/TORC1) & planted-error tests
│   └── verify_ontology_ids.py    # Programmatic verification of all cited GO/RO/BFO/ChEBI IDs & counts
├── tests/                        # Offline unit & invariant tests (pytest)
├── docs/                         # Full technical, reproduction, API, and results documentation
├── results/                      # Saved confirmatory JSON summaries, diagnostics, and verified IDs
├── CONFIRMATORY_CONTRACT.*       # Frozen pre-test specification & SHA-256 digest
├── CITATION.cff                  # Citation metadata
└── LICENSE                       # MIT License
```

---

## Citation

If you use `CKG-Pert` or its confirmatory Perturb-seq benchmarks, please cite this repository (see [CITATION.cff](CITATION.cff)):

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
