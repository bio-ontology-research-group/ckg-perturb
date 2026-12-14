# CKG-Pert (`v1.5.0`)

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Ontology-axiom kernels (`OWL-RO`) and parallel-locked direction-magnitude orthogonalized multiple kernel learning (`DM-OrthMKL`) for genetic perturbation prediction, audited with partial residual correlation ($r_{\mathrm{sys}}^{\perp}$), surgical isolation controls, and exact 85% train-only upstream parity.**

---

## Overview

Graph neural networks, foundation adapters, and multi-source perturbation predictors typically flatten Gene Ontology (GO) annotations into untyped graphs or unstructured tables, discarding OWL complex axioms and Relation Ontology (RO) qualifiers, while standard residual correlation ($r_{\mathrm{sys}}$) assigns `0.024`--`0.177` to a target-independent no-change prediction ($p=0$) and naive tie-inclusive retrieval awards `1.000` to zero-variance outputs.

This repository provides:

1. **Mean-orthogonalized residual correlation ($r_{\mathrm{sys}}^{\perp}$), parallel-axis diagnostics & tie-corrected retrieval (`ckg_perturb/metrics.py`):** Projects out the unit centered training-mean axis $\hat{u}$ (partial Pearson correlation controlling for $\mu_{\mathrm{tr}}$) so every vector in $\mathrm{span}\{\mathbf{1}, \mu_{\mathrm{tr}}\}$ scores exact `0.000`, reported alongside $r_{\mathrm{sys}}$, top-20 MSE, parallel-axis diagnostics ($\mathrm{mean}(\hat{a}_i)$ and $\mathrm{corr}(\hat{a}_i, a_i)$), constant off-axis controls, and exact mid-rank fractional retrieval (chance score `0.500` for zero-variance predictions).
2. **`OWL-RO` five-block IDF ontology kernel & surgical controls (`ckg_perturb/ontology.py`, `ckg_perturb/models.py`):** Separates ELK-entailed `GO:0032991` class hierarchies, curated Complex Portal (`2,229` human complexes) and GAF 2.2 RO qualifiers (`part_of`, `involved_in`/`acts_upstream_of*`, `enables`/`contributes_to`, `located_in`), and explicit pre-IDF heuristic GO-Plus `EquivalentClasses` complex projections into five disjoint IDF cosine blocks, isolated against collision-free `Flat OWL-RO concat`, fixed equal-weight `OWL-RO Eq-norm`, and exact feature-, block-size-, normalization-, and tuning-matched `Rand 5-blk OWL-RO`.
3. **Parallel-locked `DM-OrthMKL` (`ckg_perturb/models.py`):** Locks its parallel-plus-constant component identically (`<1e-12` pre-shift) to an independently fitted MSE-MKL baseline even when directional and MSE block weights differ, while selecting a power-tempered ($p \in \{0, 0.25, 0.5, 0.75, 1\}$) orthogonal directional kernel via nested 3-fold inner-CV $r_{\mathrm{sys}}^{\perp}$, isolated against untempered ($p=0$) directional MKL.
4. **Closed-form Zo-1 single-screen arm, exact 85% train-only upstream parity & clean-clone audits:** Implements Equations (7)-(9) of Brilli & Georgila (arXiv:2612.04139v2) on public STRING v12 `experimental`+`database` channels ($\ge 0.7$, top $m=32$; `zolabs/zo1` is `gated: auto`), exact 85% `train-only` parity for both `ArcInstitute/PIE` and `Genentech/PRESAGE`, archived `GEARS 0.1.2` mean-shift diagnosis, standalone `--hct116-only` prediction audit, and full 8-screen float16 `OWL-RO`/`DM-OrthMKL` prediction archives with target and readout gene IDs.

---

## Exploratory Benchmark Summary (`v1.5.0`)

Entries show mean-orthogonalized $r_{\mathrm{sys}}^{\perp}$ ($\uparrow$) and standard $r_{\mathrm{sys}}$ (parentheses) on exploratory non-dev splits (fold 0 Nadig/GWPS, seed 1 K562/RPE1; $n=2{,}272$) and two X-Atlas/Orion holdouts (`HEK*` $n=4{,}297$, pre-registered on $r_{\mathrm{sys}}$ at `v1.2.0-pre-orion`; `HCT*` $n=8{,}987$, pre-registered on $r_{\mathrm{sys}}$ at `v1.3.0-pre-hct116`; pre-2024 GO-Plus/GAF). All $r_{\mathrm{sys}}^{\perp}$, `OWL-RO`, `DM-OrthMKL`, and Zo-1 analyses are exploratory. Models below Shuffled use `+shift` and IDF weighting.

| Model | K562 (272) | RPE1 (384) | HepG2 (432) | Jurkat (454) | GWPS (730) | HEK* (4,297) | HCT* (8,987) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Train mean | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) |
| No-change ($p=0$) | 0.000 (0.125) | 0.000 (0.092) | 0.000 (0.153) | 0.000 (0.092) | 0.000 (0.102) | 0.000 (0.035) | 0.000 (0.024) |
| Shuffled ontology | -- (0.042) | -- (0.043) | -- (0.065) | -- (0.055) | -- (0.029) | 0.001 (-0.003) | 0.002 (0.009) |
| GO-Plus SVD-128 | 0.486 (0.493) | 0.292 (0.362) | 0.243 (0.332) | 0.276 (0.289) | 0.204 (0.245) | 0.007 (0.032) | 0.045 (0.060) |
| Untyped GO KRR | 0.490 (0.498) | 0.326 (0.396) | 0.260 (0.346) | 0.292 (0.311) | 0.221 (0.262) | 0.009 (0.038) | 0.048 (0.062) |
| Cpx \| GO 2-blk | 0.519 (0.536) | 0.353 **(0.459)** | 0.286 (0.403) | 0.322 (0.353) | 0.233 (0.293) | 0.009 (0.040) | 0.053 (0.068) |
| Zo-1 arm (STRv12) | 0.512 (0.529) | 0.326 (0.417) | **0.292** (0.403) | 0.325 (0.360) | 0.225 (0.283) | 0.008 (0.031) | **0.060** (0.073) |
| Rand 5-blk (MSE) | 0.509 (0.519) | 0.345 (0.432) | 0.276 (0.369) | 0.312 (0.334) | 0.228 (0.271) | 0.009 (0.036) | 0.050 (0.064) |
| **OWL-RO (MSE)** | 0.533 (0.552) | **0.356** (0.451) | 0.290 (0.403) | 0.330 (0.364) | 0.235 (0.298) | 0.009 (0.035) | 0.057 (0.072) |
| **OWL-Orth** | **0.539 (0.561)** | **0.356** (0.457) | 0.290 **(0.416)** | **0.332 (0.372)** | **0.238 (0.302)** | 0.006 **(0.046)** | 0.050 (0.072) |
| PRESAGE K35 | 0.468 (0.478) | 0.308 (0.412) | 0.260 (0.361) | 0.296 (0.320) | 0.209 (0.262) | 0.008 (0.040) | 0.053 **(0.075)** |
| PRESAGE F40 | 0.502 (0.519) | 0.328 (0.446) | 0.288 (0.395) | 0.317 (0.352) | 0.230 (0.289) | 0.008 (0.040) | 0.055 (0.073) |
| F40 Tier-MKL | 0.528 (0.550) | 0.367 (0.501) | 0.306 (0.415) | 0.331 (0.374) | 0.244 (0.297) | 0.008 (0.040) | 0.055 (0.071) |
| Tier+CpxIDF | 0.547 (0.575) | 0.386 (0.527) | 0.322 (0.438) | 0.352 (0.399) | 0.255 (0.309) | 0.009 (0.043) | 0.057 (0.073) |
| Tier+OWL-RO | 0.557 (0.586) | 0.386 (0.529) | 0.323 (0.440) | 0.352 (0.399) | 0.259 (0.312) | 0.009 (0.045) | 0.058 (0.075) |
| **Tier+OWL-Orth** | **0.569 (0.593)** | **0.391 (0.530)** | **0.326 (0.442)** | **0.357 (0.404)** | **0.264 (0.318)** | 0.007 (0.049) | **0.061** (0.078) |
| F40 + 7-blk | 0.546 (0.568) | 0.388 (0.522) | 0.315 (0.431) | 0.349 (0.385) | 0.249 (0.300) | **0.010 (0.051)** | 0.060 **(0.081)** |
| Cross-scr / +7-blk ($r_{\mathrm{sys}}$) | 0.538 / 0.632 | 0.505 / 0.562 | 0.516 / 0.534 | 0.494 / 0.504 | 0.318 / 0.350 | -- | -- |

**Key empirical findings:**
- **Surgical semantic & tempering isolation:** Under MSE, `OWL-RO` beats exact feature-, block-size-, normalization-, and tuning-matched `Rand 5-blk` by `+0.008` to `+0.024` across all five active screens (4/5 Holm-sig) and `+0.007` ($p<0.0001$) on HCT116, while block-weight tuning adds `+0.010` to `+0.011` over `Eq-norm` (5/5 Holm-sig). Untempered correlation-selected `DM-Orth (p=0)` provides most of the multi-source directional gain over MSE (`+0.002` to `+0.004`, 5/5 Holm-sig full CV; `+0.003` HCT116), while power tempering adds a K562-specific boost (`+0.007` standalone and multi-source) and stays near zero elsewhere.
- **Exact 85% train-only upstream parity & Zo-1 comparison:** Multi-source `Tier+OWL-Orth` significantly beats unmodified `ArcInstitute/PIE` across all 4 cell lines (`+0.142` to `+0.182`, all $p_{\mathrm{Holm}}=0.0004$), unmodified `Genentech/PRESAGE F40` on identical 85% train-only rows of K562 (`+0.055 [+0.034, +0.069]`, $p=0.0001$; MSE `-0.026`) and RPE1 (`+0.043 [+0.026, +0.057]`, $p=0.0002$; MSE `-0.040`), and the STRING v12 Zo-1 single-screen arm across all 5 active screens (`+0.032` to `+0.066`, all $p_{\mathrm{Holm}} \le 0.0014$).
- **HCT116 parallel-axis diagnostic & complex recovery:** Unweighted `PRESAGE K35`'s standard $r_{\mathrm{sys}}$ reflected target-dependent agreement along $\hat{u}$ (`corr = +0.277`, `mean_a = -0.000`, MSE `0.0236`), while `Tier+OWL-RO` (MSE `0.0224`) and parallel-locked `Tier+OWL-Orth` (`r_sys_orth = 0.061`, `corr_a = +0.316`, tie-corrected retrieval `0.560` vs `0.500` chance) lead HCT116 on both axes. Matched-initialization `S5` concentrated its point-estimate gain on Complex Portal members (`+0.015`, improving `77/104` complexes, median `+0.043`; INO80 `+0.265`, retrieval `0.415 -> 0.860`, top-20 DE sign `57% -> 83%`), while the non-member interval included zero (`+0.000 [-0.001, +0.001]`, $p=0.88$). Standalone `DM-OrthMKL` dropped below `OWL-RO` (MSE) on both Orion holdouts.

Full component-clustered confidence intervals and reports are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md). Release `v1.5.0` attaches `per_pert_metrics_v1.5.0.tar.gz`, `orion_prospective_hct116_predictions.npz` (`515 MB`, runnable via `--hct116-only`), and `owl_dmorth_predictions_v1.5.0.tar` (`729 MB`, all 8 screens with target and readout gene IDs); see [REPRODUCE.md](REPRODUCE.md).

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
| [docs/architecture.md](docs/architecture.md) | Partial correlation $r_{\mathrm{sys}}^{\perp}$, tie-corrected retrieval, `OWL-RO` pre-IDF weights & controls, parallel-locked `DM-OrthMKL`, Zo-1 arm |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public inputs, STRING v12 / Zo-1 notes, clean-clone `--hct116-only` audit, and exact train-only upstream scripts |
| [docs/INPUT_MANIFEST.sha256](docs/INPUT_MANIFEST.sha256) | SHA-256 digests and pinned upstream commit hashes for all benchmark inputs |
| [docs/api_reference.md](docs/api_reference.md) | Python API reference for `ckg_perturb` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Scoring history, parallel-axis audit, surgical controls, Orion holdouts, Zo-1 arm, and train-only PIE/PRESAGE parity |
| [docs/hct116_run_logs/](docs/hct116_run_logs/) | All 28 Orix Slurm logs documenting the two post-tag execution fixes and single clean HCT116 run |
| [docs/pie_run_configs/](docs/pie_run_configs/) | Exact Hydra configs and split manifests for single-screen official `ArcInstitute/PIE` retraining |
| [PROSPECTIVE_HCT116_CONTRACT.md](PROSPECTIVE_HCT116_CONTRACT.md) | Pre-registered HCT116 holdout contract tagged (`v1.3.0-pre-hct116`) before scoring outcomes |
| [PROSPECTIVE_ORION_CONTRACT.md](PROSPECTIVE_ORION_CONTRACT.md) | Pre-registered HEK293T holdout contract tagged (`v1.2.0-pre-orion`) before downloading Orion |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Initial contract for the five established screens |
| [REPRODUCE.md](REPRODUCE.md) | Step-by-step reproduction cheat-sheet |

## License

Source code is released under the [MIT License](LICENSE). Derived per-perturbation metric and prediction files computed from the Arc Institute PIE preprocessed X-Atlas/Orion releases (`orion_prospective_*`, `ckg_*_orion_*`, `zo1_single_screen_orion_*`, `endpoint_audit_orion_*`) and `PIE_replogle_nadig_essential` (`pie_matched_comparison*`) remain subject to the upstream CC BY-NC-SA 4.0 license.
