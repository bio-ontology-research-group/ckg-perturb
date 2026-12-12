# Prospective Single-Shot Holdout Contract: PIE X-Atlas/Orion HCT116

This contract was committed and tagged (`v1.3.0-pre-hct116`) **before** inspecting or scoring any HCT116 expression or perturbation outcome row in `delta_p.npy` from **X-Atlas/Orion** (Huang et al., 2025; preprocessed by Arc Institute PIE, Verma et al., 2026, HuggingFace `arcinstitute/PIE_x_atlas_orion`).

## Provenance and Upstream Selection Disclosure

1. **Archive Provenance:** HCT116 rows reside in the previously downloaded `arcinstitute/PIE_x_atlas_orion/preprocessed/delta_p.npy` archive alongside HEK293T. Only target-gene metadata (`meta.json`, `ctx_ids.npy`, `pert_ids.npy`) was read before committing this contract to verify complex-stratum sample size and cluster count; no HCT116 outcome array (`delta_p.npy`, `ctrl_means.npy`, `lfc_true.npy`, `fold_changes.npy`) was inspected or evaluated prior to tag `v1.3.0-pre-hct116`.
2. **Upstream PIE Selection Rule:** As implemented in `ArcInstitute/pie` (`src/pie/configs/process.yaml`, `configs/process/dataset/orion.yaml`, `src/pie/process/knockdown.py`, ported from `cell-load 0.10.4`), `pie process` retains perturbations achieving mean target residual expression `< 0.30` of non-targeting controls, retains cells with target residual expression `< 0.50`, drops perturbations with `< 30` surviving cells, and keeps genes at `>= 5.0` CPM. We apply no further outcome filter, scoring all **8,987** HCT116 targets.
3. **Pre-Specified Subgroup Power:** Under deterministic 5-fold CV (`seed = 20261212`), **609** HCT116 test targets (`6.8%`) share `>= 2` Complex Portal training partners spanning **94** independent full-graph Complex Portal connected components (compared with 62 targets across 20 clusters in HEK293T), with **7,980** total full-graph clusters overall.

## Design Rules

1. **Readouts & Split:** Top 1,000 most highly expressed control genes ranked strictly by `ctrl_means[hct116]`, evaluated once under deterministic 5-fold CV (`seed = 20261212`) with nested 3-fold inner CV (`seed = 20261212 + fold`).
2. **Temporal Cutoff:** Pre-2024 `go-plus-2023-11-15-elk.json` and human GAF rows dated `<= 2023-12-31`; Complex Portal and PRESAGE Zenodo embeddings use pinned snapshots without historical rollback.
3. **Registered Families:** Paired differences use 5,000 full-graph Complex Portal connected-component cluster bootstrap draws and 10,000 two-sided component-cluster sign-flip permutations on `r_sys`, with Holm--Bonferroni correction across the **8 registered primary contrasts (`H1`--`H8`)** and separately across the **5 registered secondary contrasts (`S1`--`S5`)**.
4. **Disjoint Stratification:** All models and key contrasts are reported overall and on exact disjoint complements (`has_cpx = ~no_cpx`: `609` vs `8,378` targets).
