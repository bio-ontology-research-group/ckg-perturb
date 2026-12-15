# CKG-Pert (`v1.8.0`)

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Complex-aware multi-source kernels (`Tier+CpxIDF`, `Tier+Cpx2-Orth`), five-block ontology controls (`OWL-RO`), and mean-orthogonalized evaluation ($r_{\mathrm{sys}}^{\perp}$) for genetic perturbation prediction, audited with on-target shift floors, date-restricted GO-Plus/GAF snapshots for ontology blocks, 20-seed randomized partition controls, a frozen KOLF2.1J strong-perturbation hiPSC holdout (`v1.7.0-pre-kolf`, `1,642` of `11,739` atlas genes), and 3-seed / 4,000-step plus official released `ArcInstitute/PIE` (including zero-target-line cross-screen kernel comparators) and `Genentech/PRESAGE` validations.**

---

## Overview

Graph neural networks, foundation adapters, and multi-source perturbation predictors typically pool protein-complex, biological-process, molecular-function, and cellular-location annotations into untyped graphs, while standard residual correlation ($r_{\mathrm{sys}}$) assigns `0.024`--`0.177` to a target-independent no-change prediction ($p=0$), tie-inclusive retrieval awards `1.000` to zero-variance outputs, and a constant on-target knockdown shift creates a non-zero $r_{\mathrm{sys}}^{\perp}$ floor (`0.032`--`0.074` active, `0.005` HEK293T, `0.022` HCT116) for readout targets.

This repository provides:

1. **Mean-orthogonalized residual correlation ($r_{\mathrm{sys}}^{\perp}$), on-target/off-target audits & tie-corrected retrieval (`ckg_perturb/metrics.py`, `scripts/run_r7_audits.py`):** Projects out the unit centered training-mean axis $\hat{u}$ (partial Pearson correlation controlling for $\mu_{\mathrm{tr}}$) so every unshifted vector in $\mathrm{span}\{\mathbf{1}, \mu_{\mathrm{tr}}\}$ scores `0.000`, reported alongside `Train mean + shift`, off-target-masked $r_{\mathrm{sys}}^{\perp}$ (excluding each target's own readout coordinate), $r_{\mathrm{sys}}$, top-20 MSE, parallel-axis diagnostics ($\mathrm{mean}(\hat{a}_i)$ and $\mathrm{corr}(\hat{a}_i, a_i)$), constant off-axis controls, and mid-rank fractional retrieval (chance score `0.500` for zero-variance predictions).
2. **`OWL-RO` five-block IDF ontology kernel & isolation controls (`ckg_perturb/ontology.py`, `ckg_perturb/models.py`, `scripts/run_rand5_distribution.py`):** Separates ELK-classified `GO:0032991` hierarchies, curated Complex Portal (`2,229` human complexes) and GAF 2.2 RO qualifiers (`part_of`, `involved_in`/`acts_upstream_of*`, `enables`/`contributes_to`, `located_in`), and pre-IDF heuristic GO-Plus `EquivalentClasses` complex projections into five disjoint IDF cosine blocks under date-restricted ontology snapshots (pre-June-2022 `go-plus-2022-05-16.json` + GAF $\le$ `20220531` on Replogle; pre-2024 `go-plus-2023-11-15.json` + GAF $\le$ `20231231` on Nadig/Orion), isolated against `Flat OWL-RO concat`, fixed equal-weight `Eq-norm`, a 20-seed block-size-matched `Rand 5-blk` distribution, and asserted-only `go-basic` without ELK cross-ontology logical definitions.
3. **Parallel-locked `DM-OrthMKL` (`ckg_perturb/models.py`):** Locks its parallel-plus-constant component (`<1e-12` pre-shift) to an independently fitted MSE-MKL baseline even when directional and MSE block weights differ, while selecting a power-tempered ($p \in \{0, 0.25, 0.5, 0.75, 1\}$) orthogonal directional kernel via nested 3-fold inner-CV $r_{\mathrm{sys}}^{\perp}$, isolated against untempered ($p=0$) directional MKL.
4. **Plain STRING v12 KRR, reimplemented Zo-1 arm, comprehensive upstream parity & pre-registered KOLF2.1J holdout:** Evaluates plain `STRING v12 KRR` (`experimental`+`database` $\ge 0.7$, top $m=32$, 2023 release) alongside our reimplementation of Zo-1's single-screen closed-form arm (Equations 7--9 of Brilli & Georgila, arXiv:2612.04139v2; `zolabs/zo1` is `gated: auto`), 3-seed (`42–44`, 2,000 steps) and 4,000-step single-screen retrained `ArcInstitute/PIE` plus native `pie eval` runs of official released `PIE_replogle_wdataset` (multi-context) and `PIE_replogle_xdataset` (cross-dataset) checkpoints, unmodified 3-seed `Genentech/PRESAGE`, archived `GEARS 0.1.2` mean-shift diagnosis, and a pre-registered single-shot confirmatory evaluation on the KOLF2.1J hiPSC Perturb-seq atlas (`v1.7.0-pre-kolf`, $n=1{,}642$, `5/5` primary contrasts passed at $p_{\mathrm{Holm}}=0.0005$).

---

## Benchmark Summary (`v1.8.0`)

Entries show mean-orthogonalized $r_{\mathrm{sys}}^{\perp}$ ($\uparrow$) on exploratory non-dev splits (fold 0 Nadig/GWPS, seed 1 K562/RPE1; $n=2{,}272$), two X-Atlas/Orion holdouts (`HEK*` $n=4{,}297$, frozen on $r_{\mathrm{sys}}$ at `v1.2.0-pre-orion`; `HCT*` $n=8{,}987$, frozen on $r_{\mathrm{sys}}$ at `v1.3.0-pre-hct116`; exploratory on $r_{\mathrm{sys}}^{\perp}$), and the frozen KOLF2.1J strong-perturbation hiPSC subset (`KOLF^R` $n=1{,}642$ of `11,739` atlas genes, tagged `v1.7.0-pre-kolf` prior to download on the day of the run). Pre-June-2022 (Replogle) and pre-2024 (Nadig/Orion/KOLF) GO-Plus/GAF apply to `OWL-RO` and Complex/GO blocks; PRESAGE tiers use pinned 2023--2025 releases including MSigDB GO v2023.2. `Tier+Cpx2` adds blocks 1--2 (Complex Portal and GO complex) to `F40 Tier-MKL`. Rows below No-change use `+shift` and IDF weighting; bold marks column best per tier (ties bolded).

| Model | K562 (272) | RPE1 (384) | HepG2 (432) | Jurkat (454) | GWPS (730) | HEK* (4,297) | HCT* (8,987) | KOLF$^R$ (1,642) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Train mean | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| No-change ($p=0$) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Train mean + shift | 0.052 | 0.032 | 0.045 | 0.074 | 0.057 | 0.005 | 0.022 | 0.040 |
| Untyped GO KRR | 0.457 | 0.302 | 0.260 | 0.292 | 0.203 | **0.009** | 0.048 | 0.136 |
| Cpx \| GO 2-blk | 0.505 | 0.342 | 0.286 | 0.322 | 0.227 | **0.009** | 0.053 | 0.153 |
| STRING v12 KRR | **0.532** | **0.354** | **0.307** | **0.333** | **0.237** | 0.006 | 0.058 | 0.148 |
| Reimpl. Zo-1 arm | 0.512 | 0.326 | 0.292 | 0.325 | 0.225 | 0.008 | **0.060** | 0.146 |
| Rand 5-blk (MSE) | 0.492 | 0.327 | 0.276 | 0.312 | 0.217 | **0.009** | 0.050 | 0.143 |
| OWL-RO (MSE) | 0.521 | 0.340 | 0.290 | 0.330 | 0.220 | **0.009** | 0.057 | **0.154** |
| OWL-Orth | 0.526 | 0.335 | 0.290 | 0.332 | 0.225 | 0.006 | 0.050 | 0.143 |
| PRESAGE K35 | 0.468 | 0.308 | 0.260 | 0.296 | 0.209 | 0.008 | 0.053 | 0.144 |
| PRESAGE F40 | 0.502 | 0.328 | 0.288 | 0.317 | 0.230 | 0.008 | 0.055 | 0.151 |
| F40 Tier-MKL | 0.528 | 0.367 | 0.306 | 0.331 | 0.244 | 0.008 | 0.055 | 0.153 |
| Tier+CpxIDF | 0.547 | 0.386 | 0.322 | 0.352 | 0.255 | **0.009** | 0.057 | 0.159 |
| Tier+Cpx2 | 0.556 | 0.383 | 0.323 | 0.352 | 0.257 | **0.009** | 0.058 | 0.159 |
| **Tier+Cpx2-Orth** | **0.569** | **0.392** | **0.326** | **0.357** | **0.262** | 0.007 | **0.061** | **0.165** |

**Key empirical findings:**
- **Frozen KOLF2.1J strong-perturbation holdout (`v1.7.0-pre-kolf`, $n=1{,}642$ of `11,739` atlas genes, `1,303` clusters):** All **5/5** frozen primary contrasts on $r_{\mathrm{sys}}^{\perp}$ passed at $p_{\mathrm{Holm}} = 0.0005$ and held under off-target masking (`K1`–`K5`; $r_{\mathrm{sys}}$ and $r_{\mathrm{sys}}^{\perp}$ agreed within `0.002` across all models). Direct comparisons showed `OWL-RO` matched two-block `Complex | flat GO` (`+0.0009`, $p=0.47$), asserted `go-basic` (`KS2` `+0.001`), and `STRING v12 KRR` (`KS4` `+0.006`), `Tier+Cpx2` matched `Tier+CpxIDF` (`+0.0002`, $p=0.42$), and standalone `DM-OrthMKL` degraded `OWL-RO` (`KS3` `-0.011`). Multi-metric auditing showed null top-20 MSE gains on `K1`–`K5` ($p_{\mathrm{Holm}} \ge 0.49$), equal weights beating `OWL-RO` on retrieval (`K2` `-0.006`, $p=0.014$), and `K4` (`+0.005` on $r_{\mathrm{sys}}^{\perp}$) yielding zero gain on MSE (`+0.0002`), retrieval (`-0.001`), or Complex Portal members (`-0.003` inside vs `+0.009` outside). Complex recovery belonged to the Complex Portal block (`Tier+CpxIDF` improved `48/60` complexes, median `+0.032`, vs `Tier+Cpx2-Orth` `48/60`, median `+0.012`).
- **Date-restricted GO rollback & asserted hierarchy ablation:** Rolling our Replogle ontology blocks back from 2025-10-10 GO-Plus / unfiltered 2026-03-04 GAF to May 2022 lowered standalone ontology scores by `0.012`--`0.028` (PRESAGE tiers use pinned 2023--2025 releases including MSigDB GO v2023.2, so date-clean multi-source evidence rests on post-2023 Nadig, HCT116, and KOLF2.1J). Asserted-only `go-basic` retained virtually all standalone five-block accuracy across active screens, HCT116, and KOLF2.1J.
- **Comprehensive `ArcInstitute/PIE` & `Genentech/PRESAGE` validations:** Across 3 seeds (`42–44`, 2,000 steps, +shift), single-screen retrained PIE had low variance (`SD <= 0.020`); at 4,000 steps, validation AUPRC peaked by step 2,000 while `last` test $r_{\mathrm{sys}}^{\perp}$ rose to `0.271–0.429` without plateauing. `Tier+Cpx2-Orth` beat the 3-seed PIE ensemble (`+0.114` to `+0.157`), 4k `last` (`+0.112` to `+0.126`, all $p<10^{-4}$), and unmodified 3-seed `Genentech/PRESAGE F40` (`+0.054` K562, `+0.043` RPE1). On official `PIE_replogle_wdataset` `unseen_ctx_pert` splits (zero target-line labels), raw zero-target-line cross-screen `Tier+Cpx2-Orth` (`0.166–0.202`) exceeded official PIE (`0.104–0.176`) on K562 (`+0.025`, $p=0.016$), RPE1 (`+0.062`, $p=0.0001$), and HepG2 (`+0.057`, $p=0.0001$) and matched on Jurkat (`+0.013`, $p=0.32$).
- **On-target shift floor & complex recovery:** `Train mean + shift` scored `0.032`--`0.074` active, `0.005` HEK293T, `0.022` HCT116, and `0.040` KOLF2.1J, dropping to `0.000` off-target masked, whereas `Tier+Cpx2-Orth` retained `0.238`--`0.557` active, `0.045` HCT116, and `0.135` KOLF2.1J off-target.

Full component-clustered confidence intervals and reports are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md). Release `v1.8.0` attaches `per_pert_metrics_v1.8.0.tar.gz`, `kolf_prospective_hipsc_predictions.npz` (`50 MB`), `orion_prospective_hct116_predictions.npz` (`515 MB`, runnable standalone via `--hct116-only` in ~4 min), and `owl_dmorth_predictions_v1.8.0.tar` (`766 MB`, all 8 exploratory screens); see [REPRODUCE.md](REPRODUCE.md).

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
sha256sum -c PROSPECTIVE_KOLF_CONTRACT.sha256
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
| [docs/kolf_run_logs/](docs/kolf_run_logs/) | All 16 Orix Slurm logs documenting the CSC layout fix (`3f60f6a`) and single clean KOLF2.1J confirmatory run |
| [docs/pie_run_configs/](docs/pie_run_configs/) | Hydra configs and split manifests for single-screen `ArcInstitute/PIE` retraining |
| [PROSPECTIVE_KOLF_CONTRACT.md](PROSPECTIVE_KOLF_CONTRACT.md) | Pre-registered KOLF2.1J hiPSC holdout contract tagged (`v1.7.0-pre-kolf`) before data download |
| [PROSPECTIVE_HCT116_CONTRACT.md](PROSPECTIVE_HCT116_CONTRACT.md) | Pre-registered HCT116 holdout contract tagged (`v1.3.0-pre-hct116`) before scoring outcomes |
| [PROSPECTIVE_ORION_CONTRACT.md](PROSPECTIVE_ORION_CONTRACT.md) | Pre-registered HEK293T holdout contract tagged (`v1.2.0-pre-orion`) before downloading Orion |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Initial contract for the five established screens |
| [REPRODUCE.md](REPRODUCE.md) | Step-by-step reproduction cheat-sheet |

## License

Source code is released under the [MIT License](LICENSE). Derived per-perturbation metric and prediction files computed from the Arc Institute PIE preprocessed X-Atlas/Orion releases (`orion_prospective_*`, `ckg_*_orion_*`, `zo1_single_screen_orion_*`, `endpoint_audit_orion_*`, `r7_*_orion_*`) and `PIE_replogle_nadig_essential` (`pie_matched_comparison*`) remain subject to the upstream CC BY-NC-SA 4.0 license.
