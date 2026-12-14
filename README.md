# CKG-Pert (`v1.6.0`)

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Ontology-partitioned kernels (`OWL-RO`) and parallel-locked direction-magnitude orthogonalized multiple kernel learning (`DM-OrthMKL`) for genetic perturbation prediction, audited with partial residual correlation ($r_{\mathrm{sys}}^{\perp}$), on-target shift floors, date-restricted GO-Plus/GAF snapshots, 20-seed randomized partition controls, and 85% train-only upstream parity.**

---

## Overview

Graph neural networks, foundation adapters, and multi-source perturbation predictors typically pool protein-complex, biological-process, molecular-function, and cellular-location annotations into untyped graphs, while standard residual correlation ($r_{\mathrm{sys}}$) assigns `0.024`--`0.177` to a target-independent no-change prediction ($p=0$), tie-inclusive retrieval awards `1.000` to zero-variance outputs, and a constant on-target knockdown shift creates a non-zero $r_{\mathrm{sys}}^{\perp}$ floor (`0.032`--`0.074` active, `0.005` HEK293T, `0.022` HCT116) for readout targets.

This repository provides:

1. **Mean-orthogonalized residual correlation ($r_{\mathrm{sys}}^{\perp}$), on-target/off-target audits & tie-corrected retrieval (`ckg_perturb/metrics.py`, `scripts/run_r7_audits.py`):** Projects out the unit centered training-mean axis $\hat{u}$ (partial Pearson correlation controlling for $\mu_{\mathrm{tr}}$) so every unshifted vector in $\mathrm{span}\{\mathbf{1}, \mu_{\mathrm{tr}}\}$ scores `0.000`, reported alongside `Train mean + shift`, off-target-masked $r_{\mathrm{sys}}^{\perp}$ (excluding each target's own readout coordinate), $r_{\mathrm{sys}}$, top-20 MSE, parallel-axis diagnostics ($\mathrm{mean}(\hat{a}_i)$ and $\mathrm{corr}(\hat{a}_i, a_i)$), constant off-axis controls, and mid-rank fractional retrieval (chance score `0.500` for zero-variance predictions).
2. **`OWL-RO` five-block IDF ontology kernel & isolation controls (`ckg_perturb/ontology.py`, `ckg_perturb/models.py`, `scripts/run_rand5_distribution.py`):** Separates ELK-classified `GO:0032991` hierarchies, curated Complex Portal (`2,229` human complexes) and GAF 2.2 RO qualifiers (`part_of`, `involved_in`/`acts_upstream_of*`, `enables`/`contributes_to`, `located_in`), and pre-IDF heuristic GO-Plus `EquivalentClasses` complex projections into five disjoint IDF cosine blocks under date-restricted ontology snapshots (pre-June-2022 `go-plus-2022-05-16.json` + GAF $\le$ `20220531` on Replogle; pre-2024 `go-plus-2023-11-15.json` + GAF $\le$ `20231231` on Nadig/Orion), isolated against `Flat OWL-RO concat`, fixed equal-weight `Eq-norm`, a 20-seed block-size-matched `Rand 5-blk` distribution, and asserted-only `go-basic` without ELK cross-ontology logical definitions.
3. **Parallel-locked `DM-OrthMKL` (`ckg_perturb/models.py`):** Locks its parallel-plus-constant component (`<1e-12` pre-shift) to an independently fitted MSE-MKL baseline even when directional and MSE block weights differ, while selecting a power-tempered ($p \in \{0, 0.25, 0.5, 0.75, 1\}$) orthogonal directional kernel via nested 3-fold inner-CV $r_{\mathrm{sys}}^{\perp}$, isolated against untempered ($p=0$) directional MKL.
4. **Plain STRING v12 KRR, reimplemented Zo-1 arm, 85% train-only upstream parity & clean-clone audits:** Evaluates plain `STRING v12 KRR` (`experimental`+`database` $\ge 0.7$, top $m=32$, 2023 release) alongside our reimplementation of Zo-1's single-screen closed-form arm (Equations 7--9 of Brilli & Georgila, arXiv:2612.04139v2; `zolabs/zo1` is `gated: auto`), 85% `train-only` parity for single-screen retrained `ArcInstitute/PIE` (1 seed, 2,000 steps, no cross-context pretraining) and unmodified `Genentech/PRESAGE` (3-seed mean), archived `GEARS 0.1.2` mean-shift diagnosis, standalone `--hct116-only` prediction audit (~4 min with only `orion_prospective_hct116_predictions.npz`), and 8-screen float16 `OWL-RO`/`DM-OrthMKL` prediction archives.

---

## Exploratory Benchmark Summary (`v1.6.0`)

Entries show mean-orthogonalized $r_{\mathrm{sys}}^{\perp}$ ($\uparrow$) on exploratory non-dev splits (fold 0 Nadig/GWPS, seed 1 K562/RPE1; $n=2{,}272$; pre-June-2022 GO-Plus/GAF on Replogle, pre-2024 on Nadig) and two X-Atlas/Orion holdouts (`HEK*` $n=4{,}297$, pre-registered on $r_{\mathrm{sys}}$ at `v1.2.0-pre-orion`; `HCT*` $n=8{,}987$, pre-registered on $r_{\mathrm{sys}}$ at `v1.3.0-pre-hct116`; pre-2024 GO-Plus/GAF). All $r_{\mathrm{sys}}^{\perp}$, `OWL-RO`, `DM-OrthMKL`, STRING v12 KRR, and Zo-1 analyses are exploratory. Rows below No-change use `+shift` and IDF weighting; bold marks column best per tier.

| Model | K562 (272) | RPE1 (384) | HepG2 (432) | Jurkat (454) | GWPS (730) | HEK* (4,297) | HCT* (8,987) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Train mean | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| No-change ($p=0$) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Train mean + shift | 0.052 | 0.032 | 0.045 | 0.074 | 0.057 | 0.005 | 0.022 |
| Untyped GO KRR | 0.457 | 0.302 | 0.260 | 0.292 | 0.203 | 0.009 | 0.048 |
| Cpx \| GO 2-blk | 0.505 | 0.342 | 0.286 | 0.322 | 0.227 | 0.009 | 0.053 |
| STRING v12 KRR | **0.532** | **0.354** | **0.307** | **0.333** | **0.237** | 0.006 | 0.058 |
| Reimpl. Zo-1 arm | 0.512 | 0.326 | 0.292 | 0.325 | 0.225 | 0.008 | **0.060** |
| Rand 5-blk (MSE) | 0.492 | 0.327 | 0.276 | 0.312 | 0.217 | 0.009 | 0.050 |
| OWL-RO (MSE) | 0.521 | 0.340 | 0.290 | 0.330 | 0.220 | 0.009 | 0.057 |
| OWL-Orth | 0.526 | 0.335 | 0.290 | 0.332 | 0.225 | 0.006 | 0.050 |
| PRESAGE K35 | 0.468 | 0.308 | 0.260 | 0.296 | 0.209 | 0.008 | 0.053 |
| PRESAGE F40 | 0.502 | 0.328 | 0.288 | 0.317 | 0.230 | 0.008 | 0.055 |
| F40 Tier-MKL | 0.528 | 0.367 | 0.306 | 0.331 | 0.244 | 0.008 | 0.055 |
| Tier+CpxIDF | 0.547 | 0.386 | 0.322 | 0.352 | 0.255 | **0.009** | 0.057 |
| Tier+OWL-RO | 0.556 | 0.383 | 0.323 | 0.352 | 0.257 | **0.009** | 0.058 |
| **Tier+OWL-Orth** | **0.569** | **0.392** | **0.326** | **0.357** | **0.262** | 0.007 | **0.061** |

**Key empirical findings:**
- **Date-restricted GO rollback & asserted hierarchy ablation:** Rolling Replogle GO-Plus/GAF back from 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF to May 2022 (`go-plus-2022-05-16.json`, GAF $\le$ `20220531`) lowered standalone ontology scores by `0.012`--`0.028` (demonstrating post-2022 curation leakage), whereas multi-source `Tier+OWL-Orth` changed by at most `0.002`. Asserted-only `go-basic` without ELK logical definitions accounted for virtually all standalone five-block accuracy (ELK incremental margin `-0.001` to `+0.005` active, `+0.004` GWPS OOD, `+0.001` HCT116).
- **20-seed partition controls & STRING v12 parity:** On $r_{\mathrm{sys}}^{\perp}$, `OWL-RO` (MSE) beat `20/20` block-size-matched randomized five-block partitions across all five active screens and HCT116 (`19/20` on full-CV GWPS OOD), and `20/20` on top-20 MSE on six of seven screens (`13/20` HepG2 non-dev), while tie-corrected retrieval trailed random partitions on K562 non-dev (`0/20`) and HCT116 (`2/20`). Standalone `OWL-RO` and `OWL-Orth` sat at parity with or below undated 2023 `STRING v12 KRR` across active screens and trailed it on full-CV RPE1, GWPS OOD, and HCT116.
- **Standalone vs multi-source `DM-OrthMKL`:** Standalone `DM-OrthMKL` (`OWL-Orth` vs `OWL-RO` MSE) was nonsignificant on active $r_{\mathrm{sys}}^{\perp}$ (`-0.005` to `+0.006`), lowered tie-corrected retrieval (`4/5` full CV Holm-sig), raised top-20 MSE (`3/5` full CV), and degraded both Orion holdouts (`-0.003` HEK293T, `-0.007` HCT116). Multi-source `Tier+OWL-Orth` consistently beat MSE-selected `Tier+OWL-RO` (`+0.003` to `+0.013` active, `5/5` full CV Holm-sig; `+0.003` HCT116), `Tier-MKL` (`5/5` $p_{\mathrm{Holm}}<0.001$), plain `STRING v12 KRR` (`+0.019` to `+0.037` active, `5/5` Holm-sig; `+0.004`, $p=0.080$ HCT116), 85% train-only single-screen retrained `ArcInstitute/PIE` (`+0.142` to `+0.183`, `4/4` $p_{\mathrm{Holm}}=0.0004$), and unmodified `Genentech/PRESAGE F40` (`+0.054`, $p=0.0001$ K562; `+0.043`, $p=0.0002$ RPE1; MSE `-0.026`/`-0.040`).
- **On-target shift floor & HCT116 complex recovery:** `Train mean + shift` scored `0.032`--`0.074` active, `0.005` HEK293T, and `0.022` HCT116, dropping to `0.000` when masking each target's own readout coordinate, whereas `Tier+OWL-Orth` retained `0.238`--`0.557` active and `0.045` HCT116 off-target. On HCT116, `Tier+CpxIDF` improved `77/104` (`74.0%`) complexes with $\ge 5$ tested subunits (median `+0.043`; INO80 `+0.265`, retrieval `0.415 -> 0.860`, top-20 DE sign `57% -> 83%`), while the non-member interval included zero (`+0.000 [-0.001, +0.001]`, $p=0.88$).

Full component-clustered confidence intervals and reports are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md). Release `v1.6.0` attaches `per_pert_metrics_v1.6.0.tar.gz`, `orion_prospective_hct116_predictions.npz` (`515 MB`, runnable standalone via `--hct116-only` in ~4 min), and `owl_dmorth_predictions_v1.6.0.tar` (`766 MB`, all 8 screens with target and readout gene IDs); see [REPRODUCE.md](REPRODUCE.md).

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
| [docs/architecture.md](docs/architecture.md) | Partial correlation $r_{\mathrm{sys}}^{\perp}$, tie-corrected retrieval, `OWL-RO` pre-IDF weights & controls, parallel-locked `DM-OrthMKL`, STRING v12 / Zo-1 arm |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public inputs, date-restricted GO snapshots, clean-clone `--hct116-only` audit (~4 min), and 85% train-only upstream scripts |
| [docs/INPUT_MANIFEST.sha256](docs/INPUT_MANIFEST.sha256) | SHA-256 digests and pinned upstream commit hashes for all benchmark inputs (including May 2022 and Nov 2023 GO snapshots) |
| [docs/api_reference.md](docs/api_reference.md) | Python API reference for `ckg_perturb` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Scoring history, on-target/off-target audits, 20-seed `Rand 5-blk`, asserted `go-basic`, GWPS OOD overlap, Orion holdouts, and train-only PIE/PRESAGE parity |
| [docs/hct116_run_logs/](docs/hct116_run_logs/) | All 28 Orix Slurm logs documenting the two post-tag execution fixes and single clean HCT116 run |
| [docs/pie_run_configs/](docs/pie_run_configs/) | Hydra configs and split manifests for single-screen `ArcInstitute/PIE` retraining |
| [PROSPECTIVE_HCT116_CONTRACT.md](PROSPECTIVE_HCT116_CONTRACT.md) | Pre-registered HCT116 holdout contract tagged (`v1.3.0-pre-hct116`) before scoring outcomes |
| [PROSPECTIVE_ORION_CONTRACT.md](PROSPECTIVE_ORION_CONTRACT.md) | Pre-registered HEK293T holdout contract tagged (`v1.2.0-pre-orion`) before downloading Orion |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Initial contract for the five established screens |
| [REPRODUCE.md](REPRODUCE.md) | Step-by-step reproduction cheat-sheet |

## License

Source code is released under the [MIT License](LICENSE). Derived per-perturbation metric and prediction files computed from the Arc Institute PIE preprocessed X-Atlas/Orion releases (`orion_prospective_*`, `ckg_*_orion_*`, `zo1_single_screen_orion_*`, `endpoint_audit_orion_*`, `r7_*_orion_*`) and `PIE_replogle_nadig_essential` (`pie_matched_comparison*`) remain subject to the upstream CC BY-NC-SA 4.0 license.
