# Benchmark Results, Scoring History, and Boundary Conditions (v1.2.2)

All paired confidence intervals and two-sided sign-flip permutation $p$-values use **full-graph Complex Portal connected-component cluster resampling** (built over all retained Complex Portal memberships, including paths through unmeasured genes) across every screen, with disjoint exhaustive complex-partner strata (`>=2` vs `<2` Complex Portal training partners). Full machine-readable outputs are saved in [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json), [`results/confirmatory/orion_prospective_hek293t.json`](../results/confirmatory/orion_prospective_hek293t.json), [`results/confirmatory/ckg_fusion_controls_*.json`](../results/confirmatory/), [`results/confirmatory/ckg_presage_reweight_*.json`](../results/confirmatory/), and [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md).

---

## 1. Evaluation History and Prospective Holdout

1. **Five established screens (Replogle K562/RPE1 essential, Nadig HepG2/Jurkat, Replogle K562 GWPS, plus GWPS CPX-OOD):**
   - Earlier development inspected Nadig/GWPS fold 1 and Replogle seed 1 training.
   - **First scoring (8 December 2026):** Scored all splits under low-rank SVD-64 MKL on `CONFIRMATORY_CONTRACT.json`.
   - **Second scoring (12 December 2026):** Replaced low-rank MKL with exact full-output inner-CV MSE, introduced component-grouped inner CV on GWPS OOD, added controlled baselines (`flat_concat_vi`, `random_7group_mkl_vi`, `cpx_vs_rest_2block_vi`, `go_lsa_svd_krr`, `genepert_ridge`, `ckg_pert_widegrid`, `KRR_PRESAGE_Knowledge_35_selfDO`, `ckg_pert_pre2022_gaf`), and rescored all splits.
   - Because all five screens were rescored, both the $n = 2{,}272$ non-development-overlapping splits (fold 0 of Nadig/GWPS, seed 1 of K562/RPE1, featured in main tables) and full CV are exploratory.
2. **Prospective single-shot holdout (PIE preprocessed 2025 X-Atlas/Orion HEK293T, Huang et al., 2025; Verma et al., 2026):**
   - Software and [`PROSPECTIVE_ORION_CONTRACT.json`](../PROSPECTIVE_ORION_CONTRACT.json) were committed and tagged (`v1.2.0-pre-orion`) **before** downloading `delta_p.npy`.
   - All $n = 4{,}297$ targets from the PIE HEK293T subset were scored **once** under 5-fold CV (`seed = 20261212`, no additional outcome filtering, pre-2024 `go-plus-2023-11-15` and GAF `<= 2023-12-31`). Cluster inference uses the registered 4,075 full-graph Complex Portal connected components, and Holm families read `PROSPECTIVE_ORION_CONTRACT.json` directly (8 registered primary tests P1--P8; 3 registered secondary tests P8b, P9, P10).

---

## 2. Summary of Key Contrasts (Full-Graph Component-Clustered Exploratory Slice + Orion*)

| Contrast | Active Screens (Fold 0 / Seed 1) | Prospective Orion HEK293T* ($n=4{,}297$) |
| :--- | :--- | :--- |
| `CKG-Pert` vs `Untyped GO (+shift)` | `+0.025` to `+0.066` (all $p_{\mathrm{Holm}}<0.001$) | `-0.013` (P1, $p_{\mathrm{Holm}}=0.16$) |
| `CKG-Pert (no shift)` vs `Flat concat` | `+0.008` to `+0.024` (full CV $+0.010$ to $+0.020$, $p_{\mathrm{Holm}}\le 0.009$) | `+0.003` (P2, $p_{\mathrm{Holm}}=1.00$) |
| `CKG-Pert (no shift)` vs `Random 7-grp` | `+0.011` to `+0.031` (all $p_{\mathrm{Holm}}\le 0.005$) | `-0.010` (P3, raw $p=0.040$, $p_{\mathrm{Holm}}=0.20$) |
| `CKG-Pert (no shift)` vs `Complex \| flat GO 2-blk` | `-0.008` (HepG2, $p_{\mathrm{Holm}}=0.004$) to `+0.001`; complete GWPS OOD `+0.001` ($p=0.47$; vs flat concat `-0.005`, $p_{\mathrm{Holm}}=0.016$) | `+0.005` (P4, $p_{\mathrm{Holm}}=1.00$) |
| `GO-Plus` vs `Edge-only GO-Plus (no ldefs)` | `-0.010` (GWPS, $p_{\mathrm{Holm}}<0.001$, $p_{\mathrm{global}}=0.019$) to `+0.003` (**unsupported**) | `+0.004` (P5, $p_{\mathrm{Holm}}=1.00$, **unsupported**) |
| `CKG-Pert` vs `GenePert (+shift)` | `+0.087` to `+0.177` (all $p_{\mathrm{Holm}}<0.001$) | `+0.003` (P6, $p_{\mathrm{Holm}}=1.00$) |
| `CKG-Pert` vs `PRESAGE KRR K35 (+shift)` | `+0.025` to `+0.077` (3/5 $p_{\mathrm{Holm}}\le 0.029$; HepG2/GWPS $p_{\mathrm{Holm}}=0.053$) | `-0.015` (P7, $p_{\mathrm{Holm}}=0.16$) |
| `CKG-Pert` vs `PRESAGE KRR F40 (+shift)` (all) | `-0.001` to `+0.036` (all NS under component clustering) | `-0.015` (P8, $p_{\mathrm{Holm}}=0.16$) |
| `CKG-Pert` vs `PRESAGE KRR F40` ($\ge 2$ complex mates, disjoint) | `+0.045` to `+0.082` (4/5 $p_{\mathrm{Holm}}\le 0.002$; HepG2 $p_{\mathrm{Holm}}=0.11$) | `+0.055` `[-0.046,+0.162]` ($p=0.31$, $n=62$) |
| `CKG-Pert` vs `PRESAGE KRR F40` ($< 2$ complex mates, disjoint) | `-0.010` to `-0.034` (GWPS $p_{\mathrm{Holm}}=0.023$) | `-0.016` (`0.024` vs `0.040`, $n=4{,}235$) |
| `PRESAGE KRR F40 + CKG` vs `F40 (+shift)` | `+0.012` to `+0.076` (4/5 $p_{\mathrm{Holm}}<0.001$; GWPS $p_{\mathrm{Holm}}=0.060$) | **`+0.010`** `[+0.004,+0.016]` (P8b, raw $p=0.001$, secondary $p_{\mathrm{Holm}}=0.004$) |
| `F40 + MSigDB GO (0.5/0.5)` vs `F40` (zero new sources) | `-0.012` to `+0.011` (trails `F40 + CKG` by `0.023`--`0.065`, $p_{\mathrm{Holm}}<0.001$) | `-0.005` (`0.035` vs `0.040`; trails `F40 + CKG` by `0.015`, $p_{\mathrm{Holm}}<0.001$) |
| `F40 Tier-MKL` vs unweighted `F40` (zero new sources) | `+0.008` to `+0.055` (`0.550, 0.501, 0.415, 0.374, 0.297`) | `+0.000` (`0.040` vs `0.040`) |
| `F40 Tier-MKL + Complex Portal` vs `F40 Tier-MKL` | **`+0.024` to `+0.033`** (all 5 $p_{\mathrm{Holm}}<0.001$; `0.583, 0.528, 0.443, 0.400, 0.320`) | **`+0.004`** `[+0.002,+0.007]` ($p=0.003$; `0.045`; `has_cpx` `0.095` vs `0.047`) |
| `F40 Tier-MKL + Complex \| flat GO` vs `F40 Tier-MKL` | **`+0.021` to `+0.041`** (all 5 $p_{\mathrm{Holm}}<0.001$) | **`+0.005`** `[+0.002,+0.008]` ($p<0.001$; `0.046`) |
| `F40 + 5-blk CKG` vs `F40 + Untyped GO` (0.5/0.5) | `+0.017` to `+0.037` on 4 screens; `-0.000` ($p=0.95$) on GWPS | `+0.003` ($p=0.28$, exploratory post-hoc) |
| `scGPT` covered-only subset (Replogle archived) | K562 `0.155` (`107/272`, CKG `0.516`), RPE1 `0.139` (`171/384`, CKG `0.440`) | N/A |
| Residual-agreement feature pruning fraction ($a_j \le 0$) | `14.3%`--`23.1%` across active screens | `57.1%` on PIE Orion HEK293T |
| `Pre-June-2022 GAF` vs `2025 GAF` (Replogle, 2023 GO-Plus) | Seed 1: K562 `-0.014` ($p_{\mathrm{Holm}}=0.19$), RPE1 `-0.008` ($p_{\mathrm{Holm}}=0.41$); Full CV: K562 `-0.012`, RPE1 `-0.017` (raw $p=0.031$) | N/A (already uses pre-2024 GO-Plus and GAF) |
