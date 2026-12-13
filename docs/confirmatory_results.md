# Benchmark Results, Endpoint Audit, `OWL-RO` / `DM-OrthMKL`, and Upstream Validations (`v1.4.0`)

All paired confidence intervals and two-sided sign-flip permutation $p$-values use **full-graph Complex Portal connected-component cluster resampling** across every screen, with disjoint exhaustive complex-partner strata (`>=2` vs `<2` Complex Portal training partners) and exact Complex Portal membership splits (`in_cp` vs `out_cp`). Full machine-readable outputs are saved in:
- [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json)
- [`results/confirmatory/endpoint_audit_summary.json`](../results/confirmatory/endpoint_audit_summary.json)
- [`results/confirmatory/ckg_owl_dmorth_*.json`](../results/confirmatory/) (all 8 screens)
- [`results/confirmatory/ckg_idf_core_*.json`](../results/confirmatory/) (unified IDF core across all 7 non-HCT116 screens)
- [`results/confirmatory/orion_prospective_hek293t.json`](../results/confirmatory/orion_prospective_hek293t.json)
- [`results/confirmatory/orion_prospective_hct116.json`](../results/confirmatory/orion_prospective_hct116.json)
- [`results/confirmatory/pie_matched_comparison_trainonly.json`](../results/confirmatory/pie_matched_comparison_trainonly.json) (strict 85% train-only parity) and [`pie_matched_comparison.json`](../results/confirmatory/pie_matched_comparison.json)
- [`results/confirmatory/presage_official_parity.json`](../results/confirmatory/presage_official_parity.json)
- [`results/confirmatory/gears_rpe1_diagnosis.json`](../results/confirmatory/gears_rpe1_diagnosis.json)
- [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md)

---

## 1. Zero-Null Endpoint Audit ($r_{\mathrm{sys}}^{\perp}$) & Per-Complex HCT116 Biology

1. **Non-zero null in standard $r_{\mathrm{sys}}$:** Predicting no change ($\hat{y}_i = 0$) scores `0.125` (K562), `0.092` (RPE1), `0.153` (HepG2), `0.092` (Jurkat), `0.102` (GWPS), `0.035` (HEK293T), `0.024` (HCT116), and `0.107`--`0.177` on PIE single-screen splits. Projecting out the unit centered training-mean vector $\hat{u}$ yields $r_{\mathrm{sys}}^{\perp}$, which scores exact `0.000` for both the constant training mean and no-change on every perturbation and screen.
2. **HCT116 membership audit (`1,409` Complex Portal members vs `7,578` non-members):**
   - `S2` (MSigDB-GO reweight, zero new sources) collapses from `+0.003` on $r_{\mathrm{sys}}$ to `+0.0007` ($p_{\mathrm{Holm}}=0.52$; negative `-0.0037` on Complex Portal members).
   - `H7` (seven-block vs two-block) collapses to nonsignificant `+0.0011` ($p_{\mathrm{Holm}}=0.089$).
   - Unweighted `PRESAGE K35` drops from `0.0754` ($r_{\mathrm{sys}}$) to `0.0530` ($r_{\mathrm{sys}}^{\perp}$), matching unified IDF two-block (`0.0528`) and trailing `Tier-MKL + CpxIDF` (`0.0571`).
   - Matched-initialization `S5` (`Tier-MKL + CpxIDF` vs `Tier-MKL`) concentrates `+0.0152` ($p=0.0049$) on the `1,409` Complex Portal members with `+0.0001` ($p=0.88$, `2%` share) across the `7,578` non-members — confirming zero non-member leak.
3. **HCT116 per-complex biological recovery (`104` complexes with $\ge 5$ tested subunits):** Adding IDF Complex Portal to `Tier-MKL` improves **`77/104` (`74.0%`)** assemblies on $r_{\mathrm{sys}}^{\perp}$ (median `+0.043`), led by INO80 (`+0.265`, retrieval `0.415 -> 0.860`, top-20 DE sign `57% -> 83%`), SRCAP (`+0.211`), TFIID (`+0.203`), SAGA-KAT2A (`+0.158`, sign `77% -> 89%`), Integrator (`+0.151`), NuA4 (`+0.138`), 39S mitoribosome ($n=38$, `+0.122`), Spliceosomal B-act-II (`+0.100`, sign `88% -> 96%`), and 28S mitoribosome ($n=21$, `+0.095`). Lowest deltas occur on Respiratory Complex IV (`-0.046`) and TIM23 (`-0.042`).

---

## 2. `OWL-RO` 5-Block Ontology Kernel & `DM-OrthMKL` ($2 \times 2$ Factorial Evaluation)

Prototyped strictly on the 6 active development folds (seed 2 K562/RPE1, fold 1 Nadig/GWPS/OOD) and frozen before scoring all 8 screens:
- **Axis 1 (`OWL-RO` 5-block):** Beats collision-free information-matched `Flat OWL-RO concat` across active screens (`+0.006` to `+0.021` MSE, 4/5 Holm-sig full CV; `+0.007` to `+0.016` DM-Orth, 5/5 Holm-sig full CV), complex-held-out `GWPS CPX-OOD` (`+0.004`, $p_{\mathrm{Holm}}=0.0046$), and second-generation HCT116 (`+0.0070 [+0.0051, +0.0090]`, raw $p=0.0001$). On HCT116, standalone `OWL-RO (MSE)` reaches `0.0569`, beating Untyped GO (`0.0477`), Flat OWL-RO (`0.0499`), two-block IDF (`0.0528`), PRESAGE K35 (`0.0530`), F40 (`0.0546`), and Tier-MKL (`0.0547`). On `GWPS CPX-OOD`, where two-block IDF collapses to Untyped GO (`0.182` vs `0.182`), `OWL-RO (MSE)` rises to `0.188` (`+0.006`, $p_{\mathrm{Holm}}=0.0015$) and `OWL-Orth` reaches `0.193` (`+0.011`, $p_{\mathrm{Holm}}=0.0006$; `+0.002` overall and `+0.004` on held-out complex subunits from complex-targeted GO-Plus bridges).
- **Axis 2 (`DM-OrthMKL`) & low-SNR regime boundary:** Standalone `OWL-Orth` sweeps 5/5 active screens (`0.539`, `0.356`, `0.290`, `0.332`, `0.238`), beating unweighted K35 and F40 on all 5 screens and unmodified `Genentech/PRESAGE F40` on both K562 and RPE1. Multi-source `Tier-MKL + OWL-Orth` achieves #1 single-screen $r_{\mathrm{sys}}^{\perp}$ on **6/7** benchmarks (`0.569`, `0.391`, `0.326`, `0.357`, `0.264`, and HCT116 `0.0614`, beating `Tier-MKL + CpxIDF` by `+0.0043` and `Tier-MKL + OWL-RO MSE` by `+0.0031`, raw $p=0.0001$). On low-SNR regimes (HEK293T overall `0.006`--`0.010` and HCT116 standalone ontology `0.0569 -> 0.0498`), greedy inner-CV correlation search overfits noise and lower-variance MSE selection (`OWL-RO MSE` on HCT116, `Tier-MKL + OWL-RO MSE` on HEK293T `0.0094`) is superior.

---

## 3. Pre-Registered Single-Shot Holdout History & Execution Provenance

1. **HEK293T (`v1.2.0-pre-orion`, $n=4{,}297$, 62 complex-partnered targets / 20 clusters):** `0/8` registered primary contrasts `P1`--`P8` passed ($p_{\mathrm{Holm}} \ge 0.16$); residual weighting pruned `57.1%` of features and trailed PRESAGE F40 (`-0.020` on $r_{\mathrm{sys}}$; unified IDF two-block matched K35/F40 at `0.040`). Registered secondary `F40+7-blk` passed (`+0.010`, secondary $p_{\mathrm{Holm}}=0.004$).
2. **HCT116 (`v1.3.0-pre-hct116`, $n=8{,}987$, `1,409` Complex Portal members, `609` complex-partnered / 94 clusters):** The tagged runner stopped before producing output due to one out-of-memory error and three call-signature errors; two documented commits (`3363822`, `b2731d6`) fixed execution only without modifying the contract, models, or tests, and the corrected runner ran once (`docs/hct116_run_logs/` archives all 28 Slurm logs; `orion_prospective_hct116.json` records provenance; `compile_confirmatory_results.py` enforces `<1e-12` zero-drift identity with the runner's exact $p$-values). On registered $r_{\mathrm{sys}}$, five Complex Portal contrasts (`H1`, `H2`, `H4`--`H6`; `+0.004` to `+0.006`) and two rejected-extension tests (`H7`, `H8`; `+0.002` each) passed, while `H3` failed (`+0.027 [-0.008, +0.052]`, $p_{\mathrm{Holm}}=0.25$).

---

## 4. Official Upstream Baseline Validations (`v1.4.0`)

1. **Strict 85% `train-only` Official `ArcInstitute/PIE` (`pie_matched_comparison_trainonly.json`):** Retrained 79.1M-param `arc-pie` on single-screen splits of `PIE_replogle_nadig_essential` (zero cross-cell-line/Orion exposure; exact script `scripts/pie_retrain_4cl.sbatch`, splits `manifests/splits/pie_single_screen/`, and Hydra configs `docs/pie_run_configs/`), with kernels trained strictly on identical 85% `train-only` rows (excluding PIE validation genes). Under $r_{\mathrm{sys}}^{\perp}$: PIE (+shift) scored `0.375` (K562), `0.243` (RPE1), `0.219` (HepG2), `0.240` (Jurkat); standalone `OWL-Orth` beat PIE by `+0.107` to `+0.154` (all $p_{\mathrm{Holm}}=0.0004$); `Tier-MKL + OWL-Orth` reached `0.557`, `0.385`, `0.392`, `0.413` (`+0.142` to `+0.182` over PIE, all $p_{\mathrm{Holm}}=0.0004$; `+0.007` to `+0.016` over `Tier-MKL + CpxIDF`, 3/4 Holm-sig).
2. **Official Unmodified `Genentech/PRESAGE` Parity (`presage_official_parity.json` + `endpoint_audit_summary.json`):** Executed unmodified `Genentech/PRESAGE` (`train_presage.py`, 3 seeds) on seed-1 splits. Under $r_{\mathrm{sys}}^{\perp}$ ($r_{\mathrm{sys}}$): K562 `Official K35/F40/F40+Cpx` = `0.471 (0.512)` / `0.502 (0.538)` / `0.514 (0.542)` (MSE `0.113`--`0.120`); RPE1 = `0.296 (0.415)` / `0.334 (0.461)` / `0.343 (0.472)` (MSE `0.233`--`0.235`). Standalone `OWL-Orth` beat Official F40 on both lines (`+0.037` K562, `+0.022` RPE1) at lower MSE (`0.098`, `0.207`), and `Tier-MKL + OWL-Orth` led Official F40 by `+0.067` (K562) and `+0.056` (RPE1).
3. **Archived `GEARS 0.1.2` RPE1 Diagnosis (`gears_rpe1_diagnosis.json`):** Mean-shift bias $\|\bar{P} - \mu_{\mathrm{tr}}\|_2 = 2.45$ (`bias/signal=1.49` vs `0.46` K562) attenuated standard $r_{\mathrm{sys}}$ from `0.179` (prediction-centered) to `0.037`.
