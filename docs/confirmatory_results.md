# Benchmark Results, Scoring History, Prospective Holdouts, and Upstream Validations (`v1.3.0`)

All paired confidence intervals and two-sided sign-flip permutation $p$-values use **full-graph Complex Portal connected-component cluster resampling** across every screen, with disjoint exhaustive complex-partner strata (`>=2` vs `<2` Complex Portal training partners). Full machine-readable outputs are saved in:
- [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json)
- [`results/confirmatory/orion_prospective_hek293t.json`](../results/confirmatory/orion_prospective_hek293t.json)
- [`results/confirmatory/orion_prospective_hct116.json`](../results/confirmatory/orion_prospective_hct116.json)
- [`results/confirmatory/pie_matched_comparison.json`](../results/confirmatory/pie_matched_comparison.json)
- [`results/confirmatory/presage_official_parity.json`](../results/confirmatory/presage_official_parity.json)
- [`results/confirmatory/gears_rpe1_diagnosis.json`](../results/confirmatory/gears_rpe1_diagnosis.json)
- [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md)

---

## 1. Evaluation History and Two Prospective Single-Shot Holdouts

1. **Five established screens (Replogle K562/RPE1 essential, Nadig HepG2/Jurkat, Replogle K562 GWPS, plus GWPS CPX-OOD):**
   - Earlier development inspected Nadig/GWPS fold 1 and Replogle seed 1 training; first scoring (8 Dec 2026) used low-rank SVD-64 MKL; second scoring (12 Dec 2026) replaced it with exact full-output inner-CV MSE and added controlled baselines. Both the $n=2{,}272$ non-development-overlapping splits and full CV are exploratory.
2. **Prospective holdout 1 — PIE X-Atlas/Orion HEK293T (`v1.2.0-pre-orion`):**
   - $n=4{,}297$ targets (`62` complex-partnered across `20` clusters; `4,075` total clusters; pre-2024 GO-Plus/GAF; upstream PIE knockdown filter `<0.30` mean residual, `<0.50` per-cell, `>=30` cells, `>=5.0` CPM).
   - `0/8` registered primary contrasts `P1`--`P8` passed ($p_{\mathrm{Holm}} \ge 0.16$); unshrunk residual weighting pruned `57.1%` of features and trailed IDF-only (`0.022` vs `0.032`). Registered secondary fusion (`F40+CKG` vs `F40`) passed (`+0.010 [+0.004, +0.016]`, secondary $p_{\mathrm{Holm}}=0.004$).
3. **Prospective holdout 2 — PIE X-Atlas/Orion HCT116 (`v1.3.0-pre-hct116`):**
   - $n=8{,}987$ targets (`609` complex-partnered across `94` clusters; `7,980` total clusters; pre-2024 GO-Plus/GAF; contract & runner tagged before inspecting/scoring any HCT116 outcome row).
   - **7 of 8** registered primary contrasts passed 8-test Holm (`H1` IDF 2-block vs Untyped GO `+0.005 [+0.003, +0.008]`, $p_{\mathrm{Holm}}=0.0008$; `H2` IDF 2-block vs Flat IDF `+0.004 [+0.003, +0.006]`, $p_{\mathrm{Holm}}=0.0008$; `H4` `Tier-MKL+Cpx` vs `Tier-MKL` `+0.005 [+0.003, +0.008]`, $p_{\mathrm{Holm}}=0.0008$; `H5` `Tier-MKL+Cpx|GO` `+0.005 [+0.003, +0.009]`, $p_{\mathrm{Holm}}=0.0008$; `H6` `F40+2-blk` `+0.006 [+0.003, +0.009]`, $p_{\mathrm{Holm}}=0.0008$; tiny `H7` 7-blk vs 2-blk VI `+0.002`, $p_{\mathrm{Holm}}=0.019$; tiny `H8` GO-Plus vs edge-only `+0.002`, $p_{\mathrm{Holm}}=0.0008$).
   - **1 primary contrast nonsignificant (`H3`):** IDF 2-block vs F40 on the 609-gene / 94-cluster complex stratum had a positive point estimate `+0.027 [-0.008, +0.051]` ($p_{\mathrm{Holm}}=0.26$) with wide cluster variance.
   - **Registered secondary contrasts (`S1`--`S5`):** `S1` VI vs IDF on 2-block `-0.001` NS (`43.6%` pruned); `S2` MSigDB GO `+0.003` ($p_{\mathrm{Holm}}=0.0005$); `S3` `F40+CKG` `+0.008` ($p_{\mathrm{Holm}}=0.0005$); `S4` VI 2-block `has_cpx` `+0.028` NS; `S5` `Tier-MKL + IDF Complex Portal` `+0.003 [+0.001, +0.005]` ($p_{\mathrm{Holm}}=0.041$).

---

## 2. Official Upstream Baseline Validations (`v1.3.0`)

1. **Matched Single-Screen Official `ArcInstitute/PIE` (`pie_matched_comparison.json`):**
   - Official 79.1M-param `arc-pie` retrained from scratch on single-screen splits of `PIE_replogle_nadig_essential@d4b7b6bb` (`PIE_sources@fb624a51`, zero cross-cell-line or Orion exposure): PIE (+shift) scored `0.381` (K562), `0.273` (RPE1), `0.301` (HepG2), `0.255` (Jurkat).
   - 2-block `Complex | flat GO` (+shift) scored `0.536`, `0.447`, `0.480`, `0.416` (`+0.155` to `+0.179` over PIE, all $p_{\mathrm{Holm}}=0.0004$).
   - `PRESAGE F40 Tier-MKL + Complex Portal` (+shift) scored `0.581`, `0.513`, `0.530`, `0.457` (`+0.200` to `+0.240` over PIE, all $p_{\mathrm{Holm}}=0.0004$; `+0.017` to `+0.029` over `Tier-MKL`, all $p_{\mathrm{Holm}} \le 0.006$).
2. **Official Unmodified `Genentech/PRESAGE` Parity (`presage_official_parity.json`):**
   - Executed unmodified `Genentech/PRESAGE@2c7b231c` (`train_presage.py`, `singles_config.json`, 3 training seeds) on our seed-1 splits:
     - **K562 (3-seed mean, +shift):** `Official K35` `0.512` (MSE `0.119`), `Official F40` `0.538` (MSE `0.120`), `Official F40+Cpx` `0.542` (MSE `0.113`) — higher `r_sys` but higher MSE than our local MSE GATPool (`0.455`/`0.497`, MSE `0.120`/`0.112`), yet trailing both 2-block `Complex | flat GO` (`0.556`, MSE `0.099`) and `Tier-MKL + Complex Portal` (`0.583`, MSE `0.094`).
     - **RPE1 (3-seed mean, +shift):** `Official K35` `0.415` (MSE `0.235`), `Official F40` `0.461` (MSE `0.233`), `Official F40+Cpx` `0.472` (MSE `0.234`) — higher `r_sys` than local MSE GATPool (`0.366`/`0.436`), improved by `+0.011` when adding Complex Portal, yet trailing `Tier-MKL + Complex Portal` (`0.528`, MSE `0.187`).
3. **Archived `GEARS 0.1.2` RPE1 Diagnosis (`gears_rpe1_diagnosis.json`):**
   - Traced to Ahlmann-Eltze et al. `run_gears.py` (`gears==0.1.2`, 20 epochs, autofocus loss). On RPE1 seed 1, GEARS had `r_raw=0.590` and prediction-centered `r_sys=0.179` (`0.172` seed 2), but mean-shift bias $\|\bar{P} - \mu_{\mathrm{tr}}\|_2 = 2.45$ (`42.7%` of $\|\mu_{\mathrm{tr}}\|_2 = 5.74$, `bias/signal=1.49` vs `0.46` on K562) attenuated standard `r_sys` to `0.037`. Even after prediction-centering, 2-block `Complex | flat GO` led by `+0.273` (K562) and `+0.287` (RPE1).
