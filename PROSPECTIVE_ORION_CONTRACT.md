# Prospective Single-Shot Holdout Contract: X-Atlas/Orion HEK293T

This specification was committed and tagged (`v1.2.0-pre-orion`) **before** downloading or reading any perturbation outcome array (`delta_p.npy`) from **X-Atlas/Orion** (Huang et al., 2025, bioRxiv `10.1101/2025.06.11.659105`, HuggingFace `arcinstitute/PIE_x_atlas_orion`).

## Design Rules

1. **Dataset & Zero Outcome Filtering:** All 4,297 single-gene CRISPRi perturbations in human **HEK293T** (`CVCL_0063`, `ctx_id = 1`) are evaluated without any FDR or effect-size filtering, scored on the top 1,000 most highly expressed control genes ranked strictly by `ctrl_means[hek293t]`.
2. **Temporal Ontology Cutoff:** CKG ontology features use pre-2024 `go-plus-2023-11-15-elk.json` and human GAF rows dated `<= 2023-12-31`, predating the 2025 Orion screen. Complex Portal and PRESAGE Zenodo embeddings use pinned snapshots without historical rollback.
3. **Deterministic Split:** 5-fold cross-validation (`seed = 20261212`) over all 4,297 HEK293T perturbations, scored **once** with fixed hyperparameters and inner 3-fold CV.
4. **Statistical Inference:** All paired contrasts use Complex Portal connected-component cluster bootstrap (5,000 draws) and two-sided component-cluster sign-flip permutation p-values (10,000 permutations), with Holm-Bonferroni correction across the 8 pre-declared primary contrasts (`P1`–`P8`) on `r_sys`.
5. **Stratification:** Every model and primary contrast is reported overall and stratified into perturbations with $\ge 2$ Complex Portal training partners (`has_cpx`) versus perturbations lacking two Complex Portal training partners in any complex (`no_cpx`).
