# CKG-Pert

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Ontology-typed knowledge graph kernels from GO-Plus and Complex Portal for predicting transcriptional responses to unseen genetic perturbations.**

---

## Overview

Graph neural networks, single-cell foundation adapters, and multi-source perturbation predictors commonly flatten Gene Ontology (GO) annotations into untyped similarity graphs or unstructured feature tables. Flattening mixes macromolecular protein complexes with tens of thousands of broad taxonomic subsumptions (`is_a`) and regulatory assertions.

**CKG-Pert** separates curated ontology relation types before kernel ridge regression:

1. **Seven relation-typed ontology blocks** built from ELK-classified GO-Plus OWL releases (`EquivalentClasses` cross-branch bridges, `part_of`/`occurs_in`, `is_a`, 1-hop regulatory targets, and external ChEBI/PR/CL/UBERON/SO fillers) paired with human **Complex Portal** assemblies (`2,229` complexes).
2. **Empirical residual-agreement weighting** weights features inside training folds by off-diagonal perturbation-specific residual Pearson agreement, pruning incoherent classes ($a_j \le 0$).
3. **Exact full-output Multiple Kernel Learning (MKL)** selects block weights and ridge penalties via nested 3-fold inner-CV MSE across all 1,000 target readouts (component-grouped on complex-held-out OOD).
4. **Training-median on-target shift** updates the single perturbed-gene coordinate $\hat{Y}_{g,g}$ whenever the target belongs to the 1,000 scored readouts, crossed factorially across baselines and neural models.
5. **Leak-free plug-in export** supplies inner-training CKG blocks to **TxPert** (Exphormer-MG), **PRESAGE** (5-head `GATConv` pooling and 3-fold CV KRR), and **PertAdapt** (`genbio-ai/GB.Cell-3M`, adaptive DE+MSE loss).

---

## Benchmark Summary (v1.2.2)

Entries show residual correlation $r_{\mathrm{sys}}$ ($\uparrow$) and magnitude-ranked top-20 control-delta MSE ($\downarrow$, in parentheses) on exploratory non-development-overlapping splits (fold 0 of Nadig/GWPS, seed 1 of K562/RPE1; $n=2{,}272$, second scoring) and the **prospective single-shot 2025 X-Atlas/Orion HEK293T holdout** (`Orion*`, $n=4{,}297$ targets from the PIE preprocessed subset, pre-2024 GO-Plus and GAF, scored once from tag `v1.2.0-pre-orion`). All predictors below archived baselines include the matched on-target shift (`+shift`).

| Model | K562 (272) | RPE1 (384) | HepG2 (432) | Jurkat (454) | GWPS (730) | Orion* (4,297) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Constant train mean (no shift) | 0.000 (0.203) | 0.000 (0.308) | 0.000 (0.195) | 0.000 (0.162) | 0.000 (0.075) | 0.000 (0.016) |
| Curveball-shuffled CKG (no shift) | 0.042 (0.202) | 0.043 (0.309) | 0.065 (0.195) | 0.055 (0.162) | 0.029 (0.075) | -0.003 (0.016) |
| LPM two-sided (+shift) | 0.083 (0.186) | 0.070 (0.292) | 0.135 (0.166) | 0.125 (0.137) | 0.109 (0.068) | -- |
| GO-Plus SVD-128 (+shift) | 0.493 (0.112) | 0.362 (0.240) | 0.332 (0.140) | 0.289 (0.117) | 0.245 (0.061) | 0.032 (0.015) |
| GenePert (GenePT ridge, +shift) | 0.378 (0.141) | 0.308 (0.252) | 0.271 (0.150) | 0.257 (0.123) | 0.200 (0.064) | 0.022 (0.015) |
| Untyped GO KRR (+shift) | 0.498 (0.105) | 0.396 (0.226) | 0.346 (0.133) | 0.311 (0.110) | 0.262 (0.057) | 0.038 (0.015) |
| Flat concat GO-Plus (+shift) | 0.540 (0.101) | 0.438 (0.214) | 0.376 (0.127) | 0.348 (0.104) | 0.278 (0.056) | 0.022 (0.015) |
| Random 7-group MKL (+shift) | 0.527 (0.098) | 0.432 (0.218) | 0.371 (0.130) | 0.339 (0.106) | 0.275 (0.056) | 0.034 (0.015) |
| Complex \| flat GO 2-blk (+shift) | **0.556** (0.099) | 0.466 (0.211) | 0.404 (0.129) | 0.361 (0.100) | 0.286 **(0.055)** | 0.021 (0.015) |
| GO-Plus edge-only MKL (+shift) | 0.554 (0.099) | 0.460 (0.210) | 0.397 (0.130) | 0.359 (0.102) | 0.297 (0.057) | 0.022 (0.015) |
| PRESAGE KRR K35 (+shift) | 0.478 (0.110) | 0.412 (0.226) | 0.361 (0.132) | 0.320 (0.110) | 0.262 (0.059) | 0.040 (0.015) |
| PRESAGE KRR K35 + CKG (+shift) | 0.549 **(0.092)** | **0.490** (0.205) | **0.413 (0.123)** | **0.367 (0.098)** | **0.307** (0.056) | **0.050** (0.015) |
| CKG-Pert (7-block, +shift) | 0.555 (0.097) | 0.463 (0.209) | 0.396 (0.129) | 0.361 (0.102) | 0.287 **(0.055)** | 0.025 (0.015) |
| PRESAGE KRR F40 (+shift) | 0.519 (0.104) | 0.446 (0.204) | 0.395 (0.124) | 0.352 (0.104) | 0.289 (0.057) | 0.040 (0.015) |
| PRESAGE F40 Tier-MKL (+shift) | 0.550 (0.098) | 0.501 (0.191) | 0.415 (0.120) | 0.374 (0.101) | 0.297 (0.054) | 0.040 (0.015) |
| PRESAGE KRR F40 + CKG (+shift) | 0.568 (0.090) | 0.522 (0.198) | 0.431 (0.118) | 0.385 (0.095) | 0.300 (0.052) | **0.051** (0.015) |
| PRESAGE F40 Tier-MKL+Cpx (+shift) | 0.583 (0.094) | 0.528 (0.187) | 0.443 (0.116) | 0.400 (0.094) | 0.320 (0.053) | 0.045 (0.015) |
| Cross-screen + CKG-Pert (+shift) | **0.632 (0.072)** | **0.562 (0.171)** | **0.534 (0.091)** | **0.504 (0.073)** | **0.350 (0.048)** | -- |

**Key empirical takeaways:**
- **Complex separation drives the active-screen gain:** A 2-block split separating Complex Portal from flat GO matches or beats 7-block CKG-Pert across all evaluations (including the complete GWPS OOD split), outperforming unweighted 35-source PRESAGE KRR and matching unweighted 40-source PRESAGE KRR overall (`+0.045` to `+0.082` higher on disjoint genes with $\ge 2$ Complex Portal training partners; `-0.010` to `-0.034` lower on remaining genes).
- **GO-Plus logical-definition hypothesis unsupported:** Adding GO-Plus OWL logical definitions over edge-only GO-Plus changed $r_{\mathrm{sys}}$ by `-0.010` to `+0.004` (significantly lower on primary GWPS, `-0.010`, $p_{\mathrm{global}}=0.019$; null on prospective Orion HEK293T, `+0.004`, $p_{\mathrm{Holm}}=1.00$).
- **Prospective Orion HEK293T & source-weighted fusion controls:** Residual-agreement weighting pruned `57.1%` of features on PIE Orion HEK293T (vs `14.3%`–`23.1%` on active screens) and trailed IDF-only MKL (`0.022` vs `0.032`). Adding CKG features improved unweighted 40-source PRESAGE KRR on all six screens (`+0.010`, registered secondary $p_{\mathrm{Holm}}=0.004$ on Orion; `+0.012` to `+0.076` on active screens), and adding Complex Portal improved source-weighted PRESAGE F40 Tier-MKL on all six screens (`+0.024` to `+0.033` active, all $p_{\mathrm{Holm}}<0.001$; `+0.004`, $p=0.003$ on Orion).

Full component-clustered confidence intervals and reports are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md). All per-perturbation metric archives (`per_pert_metrics_v1.2.2.tar.gz`) are attached to GitHub Release `v1.2.2` for clean-clone table and figure reproduction (see [REPRODUCE.md](REPRODUCE.md)).

---

## Installation & Offline Verification

```bash
git clone https://github.com/bio-ontology-research-group/ckg-perturb.git
cd ckg-perturb
uv sync --extra dev
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
sha256sum -c PROSPECTIVE_ORION_CONTRACT.sha256
```

---

## Documentation

| Guide | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Ontology blocks, residual-agreement weighting, exact MKL-KRR, on-target shift, and neural plug-ins |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public inputs, `prepare_pseudobulk.py`, bundled splits, temporal cutoffs, and reproduction commands |
| [docs/INPUT_MANIFEST.sha256](docs/INPUT_MANIFEST.sha256) | SHA-256 digests and pinned upstream commit hashes for all benchmark inputs |
| [docs/api_reference.md](docs/api_reference.md) | Python API reference for `ckg_perturb` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Scoring history, prospective Orion holdout, stratified contrasts, and boundary conditions |
| [PROSPECTIVE_ORION_CONTRACT.md](PROSPECTIVE_ORION_CONTRACT.md) | Pre-registered prospective holdout contract tagged (`v1.2.0-pre-orion`) before downloading Orion outcomes |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Initial contract for the five established screens |
| [REPRODUCE.md](REPRODUCE.md) | Step-by-step command cheat-sheet |

## License

Source code is released under the [MIT License](LICENSE). Derived per-perturbation metric files computed from the Arc Institute PIE preprocessed X-Atlas/Orion HEK293T release (`orion_prospective_hek293t*`, `ckg_*_orion_hek293t*`) remain subject to the upstream CC BY-NC-SA 4.0 license.
