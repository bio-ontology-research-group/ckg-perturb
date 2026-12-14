# Benchmark Results, Endpoint Audit, Surgical Controls, Zo-1 Arm, and Train-Only Parity (`v1.5.0`)

All paired confidence intervals and two-sided sign-flip permutation $p$-values use **full-graph Complex Portal connected-component cluster resampling** across every screen, with disjoint exhaustive complex-partner strata (`>=2` vs `<2` Complex Portal training partners) and exact Complex Portal membership splits (`in_cp` vs `out_cp`). All $r_{\mathrm{sys}}^{\perp}$, `OWL-RO`, `DM-OrthMKL`, and Zo-1 analyses across all eight screens are **exploratory** (both Orion holdouts were pre-registered strictly on standard $r_{\mathrm{sys}}$). Full machine-readable outputs are saved in:
- [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json)
- [`results/confirmatory/endpoint_audit_summary.json`](../results/confirmatory/endpoint_audit_summary.json)
- [`results/confirmatory/ckg_owl_dmorth_*.json`](../results/confirmatory/) (all 8 screens, parallel-locked with all surgical controls)
- [`results/confirmatory/zo1_single_screen_*.json`](../results/confirmatory/) (all 8 screens, STRING v12 `experimental`+`database` $\ge 0.7$, Eqs. 7-9)
- [`results/confirmatory/ckg_idf_core_*.json`](../results/confirmatory/) (unified IDF core across all 7 non-HCT116 screens)
- [`results/confirmatory/orion_prospective_hek293t.json`](../results/confirmatory/orion_prospective_hek293t.json)
- [`results/confirmatory/orion_prospective_hct116.json`](../results/confirmatory/orion_prospective_hct116.json)
- [`results/confirmatory/pie_matched_comparison_trainonly.json`](../results/confirmatory/pie_matched_comparison_trainonly.json) (exact 85% train-only parity) and [`pie_matched_comparison.json`](../results/confirmatory/pie_matched_comparison.json)
- [`results/confirmatory/presage_official_parity_trainonly.json`](../results/confirmatory/presage_official_parity_trainonly.json) (exact 85% train-only parity) and [`presage_official_parity.json`](../results/confirmatory/presage_official_parity.json)
- [`results/confirmatory/gears_rpe1_diagnosis.json`](../results/confirmatory/gears_rpe1_diagnosis.json)
- [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md)

---

## 1. Mean-Axis Audit ($r_{\mathrm{sys}}^{\perp}$), Tie-Corrected Retrieval & HCT116 Diagnostics

1. **Non-zero null in standard $r_{\mathrm{sys}}$ and retrieval tie fix:** Predicting no change ($\hat{y}_i = 0$) scores $r_{\mathrm{sys}} = 0.024$--$0.153$ across the seven main screens and `0.107`--`0.177` on PIE single-screen splits. Partial correlation $r_{\mathrm{sys}}^{\perp}$ removes $\mathrm{span}\{\mathbf{1}, \mu_{\mathrm{tr}}\}$ so both training mean and no-change score exact `0.000`. Fractional mid-rank tie credit assigns exact chance retrieval `0.500` to both no-change and constant off-axis predictions (replacing naive tie-inclusive retrieval that awarded `1.000` to zero-variance predictions).
2. **HCT116 parallel-axis & membership audit (`1,409` Complex Portal members vs `7,578` non-members):**
   - `S2` (MSigDB-GO reweight) drops to `+0.0007` ($p_{\mathrm{Holm}}=0.52$; `-0.0037` on Complex Portal members) and `H7` (seven-block vs two-block) drops to `+0.0011` ($p_{\mathrm{Holm}}=0.089$).
   - Unweighted `PRESAGE K35` (`r_sys = 0.075`, `r_sys_orth = 0.053`, MSE `0.0236`) had `mean(a_hat) = -0.000` (vs `-0.133` for no-change) and `corr(a_hat, a_obs) = +0.277` (vs `+0.242` for two-block IDF), showing its standard $r_{\mathrm{sys}}$ lead came from target-dependent agreement along $\hat{u}$ alongside higher MSE.
   - Multi-source `Tier+OWL-RO` (`mse = 0.0224`) and parallel-locked `Tier+OWL-Orth` (`r_sys_orth = 0.061`, `corr_a = +0.316`, tie-corrected retrieval `0.560` vs `0.500` chance) lead HCT116 on both parallel and orthogonal axes, and empirically verify exact parallel-axis parity (`OWL-RO`/`OWL-Orth` both `mean_a = -0.002`, `corr_a = +0.246`; `Tier+OWL-RO`/`Tier+OWL-Orth` both `mean_a = -0.002`, `corr_a = +0.316`).
   - Matched-initialization `S5` (`Tier+CpxIDF` vs `Tier-MKL`) concentrated its point-estimate gain on Complex Portal members (`+0.0152`, $p=0.0049$), whereas the non-member interval included zero (`+0.0001 [-0.0008, +0.0009]`, $p=0.88$, `2%` share).
3. **HCT116 per-complex biological recovery (`104` complexes with $\ge 5$ tested subunits):** Adding IDF Complex Portal to `Tier-MKL` yields exploratory $r_{\mathrm{sys}}^{\perp}$ gains on **`77/104` (`74.0%`)** assemblies (median `+0.043`), led by INO80 (`+0.265`, tie-corrected retrieval `0.415 -> 0.860` vs `0.500` chance, top-20 DE sign `57% -> 83%`), SRCAP (`+0.211`), TFIID (`+0.203`), SAGA-KAT2A (`+0.158`, sign `77% -> 89%`), Integrator (`+0.151`), NuA4 (`+0.138`), 39S mitoribosome ($n=38$, `+0.122`), Spliceosomal B-act-II (`+0.100`, sign `88% -> 96%`), and 28S mitoribosome ($n=21$, `+0.095`). Lowest deltas occur on Respiratory Complex IV (`-0.046`) and TIM23 (`-0.042`).

---

## 2. Exploratory Surgical Isolation Controls (`OWL-RO`, `DM-OrthMKL`, and Zo-1 Arm)

1. **Ontology semantics vs normalization & tuning (`OWL-RO` vs `Rand 5-blk`, `Eq-norm`, `Flat`):**
   - Under MSE, `OWL-RO` beats exact feature-, block-size-, normalization-, and tuning-matched `Rand 5-blk` by `+0.008` to `+0.024` across all 5 active non-dev splits (4/5 Holm-sig; `+0.010` to `+0.020` full CV, 4/5 Holm-sig), `+0.005` on GWPS OOD, and `+0.007` ($p<0.0001$) on HCT116. Under `DM-OrthMKL`, `OWL-Orth` beats `Rand 5-blk (DM)` by `+0.009` to `+0.020` (4/5 non-dev, 5/5 full CV Holm-sig), `+0.006` ($p_{\mathrm{Holm}}=0.0006$) on GWPS OOD, and `+0.002` ($p=0.0006$) on HCT116.
   - MKL weight tuning (`OWL-RO` vs fixed `Eq-norm`) adds `+0.010` to `+0.011` across all 5 active screens (5/5 Holm-sig), `+0.005` ($p_{\mathrm{Holm}}=0.0006$) on full-CV GWPS OOD, and `+0.005` ($p<0.0001$) on HCT116.
2. **Power tempering vs untempered correlation MKL (`p=0`):**
   - Untempered `DM-Orth (p=0)` provides most of the multi-source directional gain over MSE across active screens (`+0.003` to `+0.006` non-dev; `+0.002` to `+0.004`, 5/5 Holm-sig full CV) and HCT116 (`+0.003`, raw $p=0.0019$).
   - Power tempering (`p in [0,1]` vs `p=0`) yields a K562-specific boost (`+0.007`, $p_{\mathrm{Holm}}=0.023$ standalone; `+0.007`, $p_{\mathrm{Holm}}=0.0005$ multi-source) while staying near zero (`-0.000` to `+0.002`) on RPE1, HepG2, Jurkat, GWPS, GWPS OOD, and HCT116.
   - On both Orion holdouts, standalone `DM-OrthMKL` dropped below `OWL-RO` (MSE) (HEK293T `0.006` vs `0.009`, HCT116 `0.050` vs `0.057`), and multi-source `DM-OrthMKL` dropped on HEK293T (`0.007` vs `0.009`).
3. **Closed-form Zo-1 single-screen arm (STRING v12 `experimental`+`database` $\ge 0.7$, top $m=32$):**
   - Scores `0.225`--`0.512` across active screens (`0.186` GWPS OOD, `0.008` HEK293T, `0.060` HCT116). Standalone `OWL-Orth` leads Zo-1 on 4/5 active non-dev splits (RPE1 `+0.031`, $p_{\mathrm{Holm}}=0.028$) and 5/5 full-CV screens (`+0.005` to `+0.033`) plus GWPS OOD (`+0.007`), while Zo-1 edges `OWL-Orth` on HepG2 fold 0 (`0.292` vs `0.290`) and HCT116 (`0.060` vs `0.057` `OWL-RO`). Multi-source `Tier+OWL-Orth` beats Zo-1 across all 5 active screens by `+0.032` to `+0.066` (all $p_{\mathrm{Holm}} \le 0.0014$) and edges Zo-1 on HCT116 (`0.061` vs `0.060`).

---

## 3. Pre-Registered Single-Shot Holdout History & Execution Provenance

1. **HEK293T (`v1.2.0-pre-orion`, $n=4{,}297$, 62 complex-partnered targets / 20 clusters):** `0/8` registered primary contrasts `P1`--`P8` passed on $r_{\mathrm{sys}}$ ($p_{\mathrm{Holm}} \ge 0.16$); residual weighting pruned `57.1%` of features and trailed PRESAGE F40 (`-0.020`; IDF two-block matched K35/F40 at `0.040`). Registered secondary `F40+7-blk` passed (`+0.010`, secondary $p_{\mathrm{Holm}}=0.004$).
2. **HCT116 (`v1.3.0-pre-hct116`, $n=8{,}987$, `1,409` Complex Portal members, `609` complex-partnered / 94 clusters):** The tagged runner stopped before producing output due to one out-of-memory error and three call-signature errors; two documented commits (`3363822`, `b2731d6`) fixed execution only without modifying the contract, models, or tests, and the corrected runner ran once (`docs/hct116_run_logs/` archives all 28 Slurm logs; `orion_prospective_hct116.json` records provenance). On registered $r_{\mathrm{sys}}$, five Complex Portal contrasts (`H1`, `H2`, `H4`--`H6`; `+0.004` to `+0.006`) and two rejected-extension tests (`H7`, `H8`; `+0.002` each) passed, while `H3` failed (`+0.027 [-0.008, +0.052]`, $p_{\mathrm{Holm}}=0.25$).

---

## 4. Exact 85% Train-Only Official Upstream Parity (`v1.5.0`)

1. **Official `ArcInstitute/PIE` (`pie_matched_comparison_trainonly.json`):** Retrained 79.1M-param `arc-pie` on single-screen splits (`472/196` K562, `639/301` RPE1, `853/250` HepG2, `973/294` Jurkat train-only/test), with kernels fitted strictly on identical 85% `train-only` rows. Under $r_{\mathrm{sys}}^{\perp}$: PIE (+shift) scored `0.400`, `0.203`, `0.249`, `0.268`; standalone `OWL-Orth` beat PIE by `+0.099` to `+0.146` (all $p_{\mathrm{Holm}}=0.0004$); `Tier+OWL-Orth` reached `0.557`, `0.385`, `0.392`, `0.413` (`+0.142` to `+0.182` over PIE, all $p_{\mathrm{Holm}}=0.0004$; `+0.007` to `+0.016` over `Tier+CpxIDF`, 3/4 Holm-sig).
2. **Official `Genentech/PRESAGE` (`presage_official_parity_trainonly.json`):** Unmodified `train_presage.py` (3-seed mean, seed 1) compared against kernels fitted on the identical 85% `train-only` rows (`623/272` K562, `880/384` RPE1). Under $r_{\mathrm{sys}}^{\perp}$ ($r_{\mathrm{sys}}$), MSE: K562 `Official K35/F40/F40+Cpx` = `0.486 (0.510)` MSE `0.119` / `0.501 (0.536)` MSE `0.120` / `0.505 (0.540)` MSE `0.113`; RPE1 = `0.309 (0.410)` MSE `0.236` / `0.337 (0.458)` MSE `0.233` / `0.333 (0.469)` MSE `0.234`. Standalone `OWL-Orth` beat Official K35 (`+0.040` $p=0.0185$ K562; `+0.034` $p=0.0041$ RPE1) and lowered MSE vs Official F40 (`-0.018` $p=0.0037$ K562; `-0.018` $p=0.0146$ RPE1), with nonsignificant positive $r_{\mathrm{sys}}^{\perp}$ point estimates over F40 (`+0.025 [-0.009, +0.047]` $p=0.20$ K562; `+0.007 [-0.015, +0.024]` $p=0.50$ RPE1). Multi-source `Tier+OWL-Orth` significantly beat Official F40 across $r_{\mathrm{sys}}^{\perp}$ (`+0.055 [+0.034, +0.069]` $p=0.0001$ K562; `+0.043 [+0.026, +0.057]` $p=0.0002$ RPE1), $r_{\mathrm{sys}}$ (`+0.041`, `+0.053`), and MSE (`-0.026`, `-0.040`, both $p=0.0001$).
3. **Archived `GEARS 0.1.2` RPE1 Diagnosis (`gears_rpe1_diagnosis.json`):** Mean-shift bias $\|\bar{P} - \mu_{\mathrm{tr}}\|_2 = 2.45$ (`bias/signal=1.49` vs `0.46` K562) attenuated standard $r_{\mathrm{sys}}$ from `0.179` (prediction-centered) to `0.037`.
