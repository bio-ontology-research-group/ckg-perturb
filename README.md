# CKG-Pert (`v1.4.0`)

[![CI](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml/badge.svg)](https://github.com/bio-ontology-research-group/ckg-perturb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Ontology-axiom kernels (`OWL-RO`) and zero-shrinkage-inflation mean-orthogonalized multiple kernel learning (`DM-OrthMKL`) for genetic perturbation prediction, audited under mean-orthogonalized residual correlation ($r_{\mathrm{sys}}^{\perp}$).**

---

## Overview

Graph neural networks, foundation adapters, and multi-source perturbation predictors typically flatten Gene Ontology (GO) annotations into untyped graphs or unstructured tables, discarding OWL complex axioms and Relation Ontology (RO) qualifiers, while standard residual correlation ($r_{\mathrm{sys}}$) assigns `0.024`--`0.177` to a target-independent no-change prediction ($p=0$).

This repository provides:

1. **Mean-orthogonalized perturbation evaluation ($r_{\mathrm{sys}}^{\perp}$):** Projects out the unit training-mean axis $\hat{u}$ from both predicted and observed residuals so both the constant training mean and no-change ($\hat{y}_i = 0$) score exact `0.000` on every perturbation and screen (`ckg_perturb/metrics.py`).
2. **`OWL-RO` five-block IDF ontology kernel:** Separates (1) EBI Complex Portal stoichiometric subunits (`2,229` human complexes), (2) ELK-entailed `GO:0032991` (*protein-containing complex*) classes unified with Complex Portal complex-level `GO:0032991` annotations and complex-targeted GO-Plus `EquivalentClasses` bridges, (3) GAF 2.2 `involved_in` and `acts_upstream_of*` biological processes, (4) `enables`/`contributes_to` molecular functions, and (5) `located_in`/`is_active_in`/`colocalizes_with` spatial annotations (`ckg_perturb/ontology.py`), benchmarked against a collision-free information-matched `Flat OWL-RO concat` control.
3. **Zero-shrinkage-inflation `DM-OrthMKL`:** Locks its parallel mean-axis component identically to MSE kernel ridge regression while selecting a power-tempered ($p \in \{0, 0.25, 0.5, 0.75, 1\}$) orthogonal directional kernel via closed-form nested 3-fold inner-CV $r_{\mathrm{sys}}^{\perp}$ and a zero-intercept L2-optimal amplitude scalar (`ckg_perturb/mkl.py`), powering standalone `OWL-Orth` and multi-source `Tier-MKL + OWL-Orth`.
4. **Unified IDF baselines, controlled ablations, and unmodified upstream validations:** Unified IDF core models across all 8 screens (plus earlier seven-block, GO-Plus, and residual-weighting ablations), strict 85% train-only single-screen official `ArcInstitute/PIE` parity (scripts, splits, and Hydra configs archived), unmodified `Genentech/PRESAGE` parity (3 seeds on K562 & RPE1), archived `GEARS 0.1.2` mean-shift bias diagnosis, full HCT116 endpoint/membership/per-complex biological recovery audit, and all 28 HCT116 Orix Slurm logs.

---

## Benchmark Summary (`v1.4.0`)

Entries show mean-orthogonalized residual correlation $r_{\mathrm{sys}}^{\perp}$ ($\uparrow$, exact `0.000` null for training mean and no-change) and standard $r_{\mathrm{sys}}$ (parentheses) on exploratory non-development-overlapping splits (fold 0 Nadig/GWPS, seed 1 K562/RPE1; $n=2{,}272$) and **two X-Atlas/Orion holdouts** (`HEK*` $n=4{,}297$, pre-registered tag `v1.2.0-pre-orion`; `HCT*` $n=8{,}987$, pre-registered tag `v1.3.0-pre-hct116`; pre-2024 GO-Plus/GAF; `OWL-RO` and `DM-OrthMKL` Orion rows are second-generation out-of-sample evaluations frozen on active dev folds). Models below LPM use the matched on-target shift (`+shift`) and IDF weighting.

| Model | K562 (272) | RPE1 (384) | HepG2 (432) | Jurkat (454) | GWPS (730) | HEK* (4,297) | HCT* (8,987) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Constant train mean | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) |
| No-change ($p = 0$) | 0.000 (0.125) | 0.000 (0.092) | 0.000 (0.153) | 0.000 (0.092) | 0.000 (0.102) | 0.000 (0.035) | 0.000 (0.024) |
| Shuffled ontology (no shift) | -- (0.042) | -- (0.043) | -- (0.065) | -- (0.055) | -- (0.029) | 0.001 (-0.003) | 0.002 (0.009) |
| LPM two-sided (no shift) | 0.055 (0.052) | 0.065 (0.065) | 0.086 (0.118) | 0.078 (0.088) | 0.051 (0.073) | -- | -- |
| GO-Plus SVD-128 (+shift) | 0.486 (0.493) | 0.292 (0.362) | 0.243 (0.332) | 0.276 (0.289) | 0.204 (0.245) | 0.007 (0.032) | 0.045 (0.060) |
| GenePert ridge (+shift) | 0.374 (0.378) | 0.227 (0.308) | 0.205 (0.271) | 0.239 (0.257) | 0.165 (0.200) | 0.006 (0.022) | 0.037 (0.047) |
| Untyped GO KRR (+shift) | 0.490 (0.498) | 0.326 (0.396) | 0.260 (0.346) | 0.292 (0.311) | 0.221 (0.262) | 0.009 (0.038) | 0.048 (0.062) |
| Flat concat IDF (+shift) | 0.500 (0.504) | 0.333 (0.419) | 0.272 (0.361) | 0.307 (0.327) | 0.225 (0.268) | 0.009 (0.039) | 0.049 (0.064) |
| Complex Portal IDF (+shift) | 0.393 (0.459) | 0.274 (0.392) | 0.242 (0.351) | 0.278 (0.339) | 0.179 (0.264) | 0.009 (0.018) | -- |
| Complex \| GO 2-blk IDF | 0.519 (0.536) | 0.353 (0.459) | 0.286 (0.403) | 0.322 (0.353) | 0.233 (0.293) | 0.009 (0.040) | 0.053 (0.068) |
| 7-block ontology IDF | 0.524 (0.539) | 0.352 (0.458) | 0.284 (0.395) | 0.327 (0.359) | 0.234 (0.297) | 0.008 (0.035) | 0.054 (0.068) |
| Flat OWL-RO concat (DM) | 0.523 (0.528) | 0.344 (0.429) | 0.282 (0.380) | 0.318 (0.345) | 0.231 (0.281) | 0.008 (0.043) | 0.048 (0.065) |
| **OWL-RO 5-block (MSE)** | 0.533 (0.552) | **0.356** (0.451) | **0.290** (0.403) | 0.330 (0.364) | 0.235 (0.298) | 0.009 (0.035) | **0.057** (0.072) |
| **OWL-Orth (OWL-RO + DM)** | **0.539 (0.562)** | **0.356 (0.461)** | **0.290 (0.418)** | **0.332 (0.375)** | **0.238 (0.304)** | 0.006 **(0.048)** | 0.050 (0.072) |
| PRESAGE KRR K35 (+shift) | 0.468 (0.478) | 0.308 (0.412) | 0.260 (0.361) | 0.296 (0.320) | 0.209 (0.262) | 0.008 (0.040) | 0.053 **(0.075)** |
| PRESAGE KRR F40 (+shift) | 0.502 (0.519) | 0.328 (0.446) | 0.288 (0.395) | 0.317 (0.352) | 0.230 (0.289) | 0.008 (0.040) | 0.055 (0.073) |
| PRESAGE F40 Tier-MKL | 0.528 (0.550) | 0.367 (0.501) | 0.306 (0.415) | 0.331 (0.374) | 0.244 (0.297) | 0.008 (0.040) | 0.055 (0.071) |
| Tier-MKL + CpxIDF (MSE) | 0.547 (0.575) | 0.386 (0.527) | 0.322 (0.438) | 0.352 (0.399) | 0.255 (0.309) | 0.009 (0.043) | 0.057 (0.073) |
| Tier-MKL + OWL-RO (MSE) | 0.557 (0.586) | 0.386 **(0.529)** | 0.323 (0.440) | 0.352 (0.399) | 0.259 (0.312) | 0.009 (0.045) | 0.058 (0.075) |
| Tier-MKL + DM-Orth (no Cpx) | 0.545 (0.564) | 0.368 (0.497) | 0.306 (0.415) | 0.335 (0.375) | 0.248 (0.298) | 0.007 (0.044) | 0.058 (0.076) |
| **Tier-MKL + OWL-Orth** | **0.569 (0.592)** | **0.391** (0.526) | **0.326 (0.442)** | **0.357 (0.403)** | **0.264 (0.317)** | 0.007 (0.049) | **0.061** (0.080) |
| PRESAGE KRR F40 + 7-blk | 0.546 (0.568) | 0.388 (0.522) | 0.315 (0.431) | 0.349 (0.385) | 0.249 (0.300) | **0.010 (0.051)** | 0.060 **(0.081)** |
| Cross-screen / +7-blk ($r_{\mathrm{sys}}$) | 0.538 / 0.632 | 0.505 / 0.562 | 0.516 / 0.534 | 0.494 / 0.504 | 0.318 / 0.350 | -- | -- |

**Key empirical takeaways:**
- **Zero-null endpoint audit:** `No-change (p=0)` scores $r_{\mathrm{sys}} = 0.024$--$0.153$ on the seven main benchmarks (`0.107`--`0.177` on PIE splits) and exact `0.000` under $r_{\mathrm{sys}}^{\perp}$. On HCT116, $r_{\mathrm{sys}}^{\perp}$ eliminates the apparent MSigDB-GO reweight gain (`S2`: `+0.0007`, $p_{\mathrm{Holm}}=0.52$), renders seven-block `H7` nonsignificant (`+0.0011`, $p_{\mathrm{Holm}}=0.089$), strips unweighted `PRESAGE K35` of its shrinkage-driven lead (`0.075 -> 0.053`), and verifies zero non-member leak in matched-initialization `S5` (`+0.0152` on the `1,409` Complex Portal members vs `+0.0001` on `7,578` non-members, `2%` share), improving `77/104` (`74.0%`) complexes with $\ge 5$ tested subunits (median `+0.043`; INO80 `+0.265`, retrieval `0.415 -> 0.860`, top-20 DE sign `57% -> 83%`).
- **`OWL-RO` ontology structure beats information-matched flat concatenation & rescues OOD:** Separating ELK-entailed `GO:0032991` classes, complex-targeted GO-Plus bridges, and GAF 2.2 RO qualifiers beats collision-free `Flat OWL-RO concat` across active screens (`+0.006` to `+0.021` MSE; `+0.007` to `+0.016` DM-Orth, 5/5 Holm-sig full CV), complex-held-out `GWPS CPX-OOD` (`0.188` MSE, `0.193` `OWL-Orth` vs `0.182` collapsed two-block IDF), and HCT116 (`0.057`, beating Untyped GO, Flat OWL-RO, two-block IDF, PRESAGE K35, F40, and Tier-MKL).
- **`DM-OrthMKL` achieves #1 single-screen $r_{\mathrm{sys}}^{\perp}$ on 6/7 screens with an explicit low-SNR boundary:** Standalone `OWL-Orth` sweeps 5/5 active screens and beats unmodified `Genentech/PRESAGE F40` on both K562 (`+0.037`) and RPE1 (`+0.022`) at lower MSE; `Tier-MKL + OWL-Orth` wins 6/7 main screens (all five active screens plus HCT116 `0.061`) and 4/4 strict 85% `train-only` `ArcInstitute/PIE` splits (`+0.142` to `+0.182` over PIE; `+0.007` to `+0.016` over `Tier-MKL + CpxIDF`, 3/4 Holm-sig). When inner-CV base SNR is very low (HEK293T overall and HCT116 standalone ontology), lower-variance MSE selection (`OWL-RO` MSE on HCT116 `0.057`, `Tier-MKL + OWL-RO` MSE on HEK293T `0.0094`) is safer.

Full component-clustered confidence intervals and reports are in [docs/confirmatory_results.md](docs/confirmatory_results.md) and [results/confirmatory/MASTER_CONFIRMATORY_REPORT.md](results/confirmatory/MASTER_CONFIRMATORY_REPORT.md). All per-perturbation metric archives (`per_pert_metrics_v1.4.0.tar.gz`) and full HCT116 predictions (`orion_prospective_hct116_predictions.npz`, 515 MB) are attached to GitHub Release `v1.4.0` (see [REPRODUCE.md](REPRODUCE.md)).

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
| [docs/architecture.md](docs/architecture.md) | Mean-orthogonalized $r_{\mathrm{sys}}^{\perp}$, `OWL-RO` five-block ontology kernel, `DM-OrthMKL`, Tier-MKL, and tested extensions |
| [docs/data_and_reproduction.md](docs/data_and_reproduction.md) | Public inputs, upstream PIE knockdown filter, `prepare_pseudobulk.py`, bundled splits, and reproduction |
| [docs/INPUT_MANIFEST.sha256](docs/INPUT_MANIFEST.sha256) | SHA-256 digests and pinned upstream commit hashes for all benchmark inputs |
| [docs/api_reference.md](docs/api_reference.md) | Python API reference for `ckg_perturb` |
| [docs/confirmatory_results.md](docs/confirmatory_results.md) | Scoring history, endpoint audit, `OWL-RO`/`DM-OrthMKL` ablations, Orion holdouts, and PIE/PRESAGE validations |
| [docs/hct116_run_logs/](docs/hct116_run_logs/) | All 28 Orix Slurm logs documenting the two post-tag execution fixes and single clean HCT116 run |
| [docs/pie_run_configs/](docs/pie_run_configs/) | Exact Hydra configs and split manifests for single-screen official `ArcInstitute/PIE` retraining |
| [PROSPECTIVE_HCT116_CONTRACT.md](PROSPECTIVE_HCT116_CONTRACT.md) | Pre-registered HCT116 prospective holdout contract tagged (`v1.3.0-pre-hct116`) before scoring outcomes |
| [PROSPECTIVE_ORION_CONTRACT.md](PROSPECTIVE_ORION_CONTRACT.md) | Pre-registered HEK293T prospective holdout contract tagged (`v1.2.0-pre-orion`) before downloading Orion |
| [CONFIRMATORY_CONTRACT.md](CONFIRMATORY_CONTRACT.md) | Initial contract for the five established screens |
| [REPRODUCE.md](REPRODUCE.md) | Step-by-step command cheat-sheet |

## License

Source code is released under the [MIT License](LICENSE). Derived per-perturbation metric and prediction files computed from the Arc Institute PIE preprocessed X-Atlas/Orion releases (`orion_prospective_*`, `ckg_*_orion_*`, `endpoint_audit_orion_*`) and `PIE_replogle_nadig_essential` (`pie_matched_comparison*`) remain subject to the upstream CC BY-NC-SA 4.0 license.
