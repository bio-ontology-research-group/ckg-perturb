# CKG-Pert (`v1.3.0`)

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Separating curated protein complexes (Complex Portal) from Gene Ontology annotations in multiple-kernel predictors of genetic perturbation response — plus controlled ablations of seven-block GO-Plus typing, logical definitions, residual-agreement weighting, and official upstream PIE/PRESAGE parity validations.**

---

## Overview

Graph neural networks, foundation adapters, and multi-source perturbation predictors commonly flatten Gene Ontology (GO) annotations into untyped gene-similarity graphs or unstructured tables, mixing curated macromolecular assemblies with tens of thousands of broad taxonomic (`is_a`) and regulatory assertions.

This repository provides:

1. **Core two-block kernel (`Complex | flat GO`):** Separates EBI Complex Portal subunit memberships (`2,229` curated human complexes) from flat GO/GO-Plus annotations (`2 <= df <= 250`, IDF weighted) under exact full-output inner-CV Multiple Kernel Learning (MKL) ridge regression and a training-median on-target shift.
2. **Source-weighted multi-source integration (`PRESAGE F40 Tier-MKL + Complex Portal`):** Learns inner-CV MKL weights over PRESAGE's six disjoint source tiers (40 embeddings) and appends Complex Portal (or `Complex | flat GO`) as an additional kernel block.
3. **Tested ontology extensions (ablated honestly):** Seven-block relation-typed GO-Plus partitioning (`CKG-Pert`), GO-Plus OWL `EquivalentClasses` logical definitions, and training-fold empirical residual-agreement feature weighting (Eq. 1).
4. **Official upstream baseline validations:** Retrained official `ArcInstitute/PIE` (79.1M parameters, single-screen splits, zero cross-cell-line/Orion leakage), unmodified upstream `Genentech/PRESAGE` (`train_presage.py`, 3 seeds on K562 & RPE1), archived `GEARS 0.1.2` mean-shift bias diagnosis, and local pseudobulk plug-in sensitivity tests (TxPert, PRESAGE GATPool, PertAdapt).

---

## Benchmark Summary (`v1.3.0`)

Entries show perturbation-specific residual correlation $r_{\mathrm{sys}}$ ($\uparrow$) and magnitude-ranked top-20 control-delta MSE ($\downarrow$, parentheses) on exploratory non-development-overlapping splits (fold 0 Nadig/GWPS, seed 1 K562/RPE1; $n=2{,}272$, second scoring) and **two pre-registered single-shot prospective X-Atlas/Orion holdouts** (`HEK*` $n=4{,}297$, tag `v1.2.0-pre-orion`; `HCT*` $n=8{,}987$, 609 complex-partnered targets across 94 clusters, tag `v1.3.0-pre-hct116`; both using pre-2024 GO-Plus and GAF). All predictors below archived baselines include the matched on-target shift (`+shift`).

| Model | K562 (272) | RPE1 (384) | HepG2 (432) | Jurkat (454) | GWPS (730) | HEK* (4,297) | HCT* (8,987) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Constant train mean | 0.000 (0.203) | 0.000 (0.308) | 0.000 (0.195) | 0.000 (0.162) | 0.000 (0.075) | 0.000 (0.016) | 0.000 (0.027) |
| Shuffled CKG (no shift) | 0.042 (0.202) | 0.043 (0.309) | 0.065 (0.195) | 0.055 (0.162) | 0.029 (0.075) | -0.003 (0.016) | 0.009 (0.027) |
| LPM two-sided (+shift) | 0.083 (0.186) | 0.070 (0.292) | 0.135 (0.166) | 0.125 (0.137) | 0.109 (0.068) | -- | -- |
| GO-Plus SVD-128 (+shift) | 0.493 (0.112) | 0.362 (0.240) | 0.332 (0.140) | 0.289 (0.117) | 0.245 (0.061) | 0.032 (0.015) | 0.060 (0.024) |
| GenePert ridge (+shift) | 0.378 (0.141) | 0.308 (0.252) | 0.271 (0.150) | 0.257 (0.123) | 0.200 (0.064) | 0.022 (0.015) | 0.047 (0.024) |
| Untyped GO KRR (+shift) | 0.498 (0.105) | 0.396 (0.226) | 0.346 (0.133) | 0.311 (0.110) | 0.262 (0.057) | 0.038 (0.015) | 0.062 (0.023) |
| Flat concat GO-Plus (+shift) | 0.540 (0.101) | 0.438 (0.214) | 0.376 (0.127) | 0.348 (0.104) | 0.278 (0.056) | 0.022 (0.015) | 0.062 (0.023) |
| Random 7-group MKL (+shift) | 0.527 (0.098) | 0.432 (0.218) | 0.371 (0.130) | 0.339 (0.106) | 0.275 (0.056) | 0.034 (0.015) | 0.063 (0.023) |
| **Complex \| flat GO 2-blk (+shift)** | **0.556** (0.099) | 0.466 (0.211) | 0.404 (0.129) | 0.361 (0.100) | 0.286 **(0.055)** | 0.021 (0.015) | 0.067 (0.023)* |
| CKG-Pert 7-block (+shift) | 0.555 (0.097) | 0.463 (0.209) | 0.396 (0.129) | 0.361 (0.102) | 0.287 **(0.055)** | 0.025 (0.015) | 0.069 (0.023) |
| PRESAGE KRR K35 (+shift) | 0.478 (0.110) | 0.412 (0.226) | 0.361 (0.132) | 0.320 (0.110) | 0.262 (0.059) | 0.040 (0.015) | **0.075** (0.024) |
| PRESAGE KRR F40 (+shift) | 0.519 (0.104) | 0.446 (0.204) | 0.395 (0.124) | 0.352 (0.104) | 0.289 (0.057) | 0.040 (0.015) | 0.073 (0.023) |
| PRESAGE F40 Tier-MKL (+shift) | 0.550 (0.098) | 0.501 (0.191) | 0.415 (0.120) | 0.374 (0.101) | 0.297 (0.054) | 0.040 (0.015) | 0.071 (0.023) |
| PRESAGE KRR F40+CKG (+shift) | 0.568 **(0.090)** | 0.522 (0.198) | 0.431 (0.118) | 0.385 (0.095) | 0.300 **(0.052)** | **0.051** (0.015) | **0.081** (0.023) |
| **F40 Tier-MKL+Cpx (+shift)** | **0.583** (0.094) | **0.528 (0.187)** | **0.443 (0.116)** | **0.400 (0.094)** | **0.320** (0.053) | 0.045 (0.015) | 0.076 (0.023) |
| Cross-screen / +CKG (+shift) | 0.538 / 0.632 | 0.505 / 0.562 | 0.516 / 0.534 | 0.494 / 0.504 | 0.318 / 0.350 | -- | -- |

*On HCT116, registered IDF-only 2-block `Complex | flat GO` reached `0.068 (0.023)` (`H1` vs Untyped GO `+0.005`, `p_Holm=0.0008`; `H2` vs Flat IDF `+0.004`, `p_Holm=0.0008`).

**Key empirical takeaways:**
- **Two-block complex separation drives the ontology gain:** Separating Complex Portal from flat GO drives virtually the entire standalone gain across five active screens (`+0.024` to `+0.070` over untyped GO; `+0.047` to `+0.083` over unweighted 40-source PRESAGE KRR on targets with `>=2` complex partners, trailing by `0.009`–`0.033` on remaining targets).
- **Prospective single-shot HCT116 (`n=8,987`, 609 complex targets across 94 clusters):** **7 of 8** pre-registered primary contrasts passed Holm correction (`H1` IDF 2-block vs untyped GO `+0.005`, `p_Holm=0.0008`; `H2` vs flat IDF `+0.004`, `p_Holm=0.0008`; `H4` source-weighted `Tier-MKL + Complex Portal` vs `Tier-MKL` `+0.005`, `p_Holm=0.0008`; `H5` `+0.005`; `H6` `+0.006`; tiny `+0.002` `H7`/`H8`), while the 94-cluster complex subgroup `H3` remained nonsignificant (`+0.027 [-0.008, +0.051]`, `p_Holm=0.26`). On the smaller HEK293T holdout (`n=4,297`, 62 complex targets), 0/8 primary contrasts passed and unshrunk residual weighting pruned `57.1%` of features (`43.6%` on HCT116, `S1 = -0.001` NS).
- **Official upstream neural validations:** On matched single-screen splits of `PIE_replogle_nadig_essential`, two-block `Complex | flat GO` beat official retrained `ArcInstitute/PIE` (+shift) by `+0.155` to `+0.179` and `Tier-MKL + Complex Portal` beat PIE by `+0.200` to `+0.240` (all 4 `p_Holm=0.0004`). On Replogle K562 and RPE1 seed 1, unmodified upstream `Genentech/PRESAGE` (3-seed mean) outperformed our local MSE GATPool adaptation in `r_sys` (`0.512`/`0.538` K562, `0.415`/`0.461` RPE1) at higher top-20 MSE, improved when appending our training-only Complex Portal prior (`0.542` K562, `0.472` RPE1), and still trailed `Tier-MKL + Complex Portal` (`0.583` K562, `0.528` RPE1) in both `r_sys` and top-20 MSE. Archived GEARS `0.1.2` RPE1 `r_sys=0.037` was traced to systematic mean-shift bias (`bias/signal=1.49`, prediction-centered `r_sys=0.179`).

Full component-clustered confidence intervals and reports are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md). All per-perturbation metric archives (`per_pert_metrics_v1.3.0.tar.gz`) are attached to GitHub Release `v1.3.0` for clean-clone table and figure reproduction (see [REPRODUCE.md](REPRODUCE.md)).

---

## Installation & Offline Verification

```bash
git clone https://github.com/bio-ontology-research-group/ckg-perturb.git
cd ckg-perturb
uv sync --extra dev
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
sha256sum -c PROSPECTIVE_ORION_CONTRACT.sha256
sha256sum -c PROSPECTIVE_HCT116_CONTRACT.sha256
```

---

## Documentation

| Guide | Contents |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | Ontology blocks, residual-agreement weighting, exact MKL-KRR, on-target shift, and neural plug-ins |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public inputs, upstream PIE knockdown filter, `prepare_pseudobulk.py`, bundled splits, and reproduction |
| [docs/INPUT_MANIFEST.sha256](docs/INPUT_MANIFEST.sha256) | SHA-256 digests and pinned upstream commit hashes for all benchmark inputs |
| [docs/api_reference.md](docs/api_reference.md) | Python API reference for `ckg_perturb` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Scoring history, HEK293T & HCT116 prospective holdouts, PIE/PRESAGE validations, and boundary conditions |
| [PROSPECTIVE_HCT116_CONTRACT.md](PROSPECTIVE_HCT116_CONTRACT.md) | Pre-registered HCT116 prospective holdout contract tagged (`v1.3.0-pre-hct116`) before scoring outcomes |
| [PROSPECTIVE_ORION_CONTRACT.md](PROSPECTIVE_ORION_CONTRACT.md) | Pre-registered HEK293T prospective holdout contract tagged (`v1.2.0-pre-orion`) before downloading Orion |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Initial contract for the five established screens |
| [REPRODUCE.md](REPRODUCE.md) | Step-by-step command cheat-sheet |

## License

Source code is released under the [MIT License](LICENSE). Derived per-perturbation metric files computed from the Arc Institute PIE preprocessed X-Atlas/Orion releases (`orion_prospective_*`, `ckg_*_orion_*`) and `PIE_replogle_nadig_essential` (`pie_matched_comparison*`) remain subject to the upstream CC BY-NC-SA 4.0 license.
