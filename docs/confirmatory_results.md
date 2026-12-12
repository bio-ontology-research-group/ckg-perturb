# Benchmark Results, Scoring History, and Boundary Conditions (v1.2.0)

All paired confidence intervals and two-sided sign-flip permutation $p$-values use **Complex Portal connected-component cluster resampling** across every screen. Full machine-readable outputs are saved in [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json), [`results/confirmatory/orion_prospective_hek293t.json`](../results/confirmatory/orion_prospective_hek293t.json), and [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md).

---

## 1. Evaluation History and Prospective Holdout

1. **Five established screens (Replogle K562/RPE1 essential, Nadig HepG2/Jurkat, Replogle K562 GWPS, plus GWPS CPX-OOD):**
   - Earlier development inspected Nadig/GWPS fold 1 and Replogle seed 1 training.
   - **Pass 1 (8 December 2026):** Scored all splits under low-rank SVD-64 MKL on `CONFIRMATORY_CONTRACT.json`.
   - **Pass 2 (12 December 2026):** Replaced low-rank MKL with exact full-output inner-CV MSE, introduced component-grouped inner CV on GWPS OOD, added surgical controls (`flat_concat_vi`, `random_7group_mkl_vi`, `cpx_vs_rest_2block_vi`, `go_lsa_svd_krr`, `genepert_ridge`, `ckg_pert_widegrid`, `KRR_PRESAGE_Knowledge_35_selfDO`, `ckg_pert_pre2022_gaf`), and rescored all splits.
   - Primary reporting on these five screens uses the $n = 2{,}272$ non-development-overlapping perturbations (fold 0 of Nadig/GWPS, seed 1 of K562/RPE1), with full CV treated as exploratory.
2. **Prospective single-shot holdout (2025 X-Atlas/Orion HEK293T, Huang et al., 2025):**
   - Software and [`PROSPECTIVE_ORION_CONTRACT.json`](../PROSPECTIVE_ORION_CONTRACT.json) were committed and tagged (`v1.2.0-pre-orion`) **before** downloading `delta_p.npy`.
   - All $n = 4{,}297$ HEK293T perturbations were scored **once** under 5-fold CV (`seed = 20261212`, zero outcome filtering, pre-2024 `go-plus-2023-11-15` and GAF `<= 2023-12-31`, 4,086 Complex Portal connected components).

---

## 2. Summary of Key Contrasts (Component-Clustered Primary Slice + Orion*)

| Contrast | Active Screens (Fold 0 / Seed 1) | Prospective Orion HEK293T* ($n=4{,}297$) |
| :--- | :--- | :--- |
| `CKG-Pert` vs `Untyped GO (+shift)` | `+0.025` to `+0.066` (all $p_{\mathrm{Holm}}=0.0006$) | `-0.013` ($p_{\mathrm{Holm}}=0.16$ across P1–P8; low-SNR pruning) |
| `CKG-Pert (no shift)` vs `Flat concat` | `+0.008` to `+0.024` (4/5 $p_{\mathrm{Holm}}\le 0.024$; K562 `+0.017`, $p=0.068$) | `+0.003` ($p_{\mathrm{Holm}}=1.00$) |
| `CKG-Pert (no shift)` vs `Random 7-grp` | `+0.011` to `+0.031` (all $p_{\mathrm{Holm}}\le 0.005$) | `-0.010` ($p_{\mathrm{Holm}}=0.23$ in P1–P8) |
| `CKG-Pert (no shift)` vs `Complex \| flat GO 2-blk` | `-0.008` (HepG2, $p_{\mathrm{Holm}}=0.0007$) to `+0.001` (matches/trails 2-block; `+0.008`, $p_{\mathrm{Holm}}=0.050$ on GWPS OOD) | `+0.005` ($p_{\mathrm{Holm}}=1.00$) |
| `GO-Plus` vs `Edge-only GO-Plus (no ldefs)` | `-0.010` (GWPS, $p_{\mathrm{Holm}}=0.001$, $p_{\mathrm{global}}=0.019$) to `+0.003` (**unsupported**) | `+0.004` ($p_{\mathrm{Holm}}=1.00$, **unsupported**) |
| `CKG-Pert` vs `GenePert (+shift)` | `+0.087` to `+0.177` (all $p_{\mathrm{Holm}}=0.0006$) | `+0.003` overall; `+0.059` on $\ge 2$ complex mates |
| `CKG-Pert` vs `GO-Plus SVD-128 (+shift)` | `+0.042` to `+0.100` (all $p_{\mathrm{Holm}}=0.0006$) | `-0.007` overall; `+0.035` on $\ge 2$ complex mates |
| `CKG-Pert` vs `PRESAGE KRR K35 (+shift)` | `+0.025` to `+0.077` (4/5 $p_{\mathrm{Holm}}\le 0.047$; HepG2 $p=0.053$) | `-0.015` overall; `+0.046` on $\ge 2$ complex mates |
| `CKG-Pert` vs `PRESAGE KRR F40 (+shift)` (all) | `-0.001` to `+0.036` (all NS under component clustering) | `-0.015` ($p_{\mathrm{Holm}}=0.16$) |
| `CKG-Pert` vs `PRESAGE KRR F40` ($\ge 2$ complex mates) | `+0.035` to `+0.079` (4/5 $p_{\mathrm{Holm}}\le 0.031$) | `+0.055` (`0.112` vs `0.057`, $n=62$) |
| `CKG-Pert` vs `PRESAGE KRR F40` ($< 2$ complex mates) | `-0.010` to `-0.034` (GWPS $p_{\mathrm{Holm}}=0.022$) | `-0.016` (`0.024` vs `0.040`, $n=4{,}235$) |
| `PRESAGE KRR F40 + CKG` vs `F40 (+shift)` | `+0.012` to `+0.076` (4/5 $p_{\mathrm{Holm}}=0.0006$; GWPS `+0.012`) | **`+0.010`** `[+0.004,+0.016]` ($p_{\mathrm{Holm}}=0.0014$) |
| `Pre-June-2022 GAF` vs `2025 GAF` (Replogle) | K562 `-0.014` ($p=0.20$), RPE1 `-0.008` ($p=0.41$) | N/A (already uses pre-2024 GO-Plus and GAF) |
