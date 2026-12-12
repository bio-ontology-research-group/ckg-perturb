# Confirmatory Evaluation Results and Boundary Conditions

All results map explicitly to the frozen specification in [`CONFIRMATORY_CONTRACT.json`](../CONFIRMATORY_CONTRACT.json) (`CONFIRMATORY_CONTRACT.sha256`). Because audit of development logs revealed that Gate-1 method selection inspected Nadig/GWPS fold 1 and Replogle seed 1 training (overlapping 189/272 K562 and 266/384 RPE1 seed 2 test genes), primary reporting uses the **strictly untouched held-out splits** ($n = 2{,}272$: Nadig HepG2 fold 0, Jurkat fold 0, GWPS fold 0, K562 seed 1 test, RPE1 seed 1 test; zero overlap with any Gate-1 split), alongside exploratory full CV across all folds/seeds. Full machine-readable outputs are archived in [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json) and [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md).

---

## 1. Contract-to-Analysis Hypothesis Mapping (H1–H5, S1–S2, E1–E2)

Global family-wise Holm-Bonferroni correction spans all **198 declared primary contract tests** (`p_global < 0.05`). Neural contrasts additionally report per-seed paired-difference standard deviations across the three training seeds; GWPS OOD clusters by Complex Portal connected components (2,521 components).

| Family | Contrast | Status & Outcome | Key Quantitative Summary |
| :--- | :--- | :--- | :--- |
| **H1a** | `CKG-Pert` vs `Untyped GO KRR` (+ matched `do`) | **6/6** significant gains | Full CV `+0.041`–`+0.077` vs base (all `p_global = 0.020`); matched `+do`: `+0.010`–`+0.059` (`p_Holm = 0.0006`) |
| **H1b** | `CKG-Pert (no do)` vs zero-overwrite `flat_concat_vi` | **5/5** main significant; neutral/negative OOD | Main screens `+0.010`–`+0.020` full CV (`+0.008`–`+0.025` untouched, all `p_global < 0.05`); GWPS OOD `-0.004` (`p_global = 0.126`) |
| **S1a** | `CKG-Pert (no do)` vs membership-preserving `random_7group_mkl_vi` | **5/5** main significant; neutral OOD | Main screens `+0.012`–`+0.029` full CV (`+0.011`–`+0.031` untouched, `p_Holm = 0.0006`); OOD `-0.001` (`p = 0.713`) |
| **S1c–d** | `CKG-Pert (no do)` vs `complex_only_vi` & `cpx_plus_direct_go_vi` | **6/6** over Complex-only; **3/6** over Cpx+dirGO | `+0.026`–`+0.091` main & `+0.104` OOD over Complex-only; `+0.007`–`+0.014` on Jurkat/GWPS/OOD over Cpx+dirGO |
| **H2a** | `GO-Plus` vs true `go.obo` (`include_ldefs=False`) | **Partly supported / modest** | Positive on 5/6 full-CV splits (`+0.0008` to `+0.0058`; Jurkat `+0.0039`, `p_global = 0.020`; OOD `+0.0043`, CI `[+0.0011,+0.0078]`, `p_Holm = 0.057`; K562 `-0.0010`); mixed on untouched fold 0 (GWPS `-0.0098`) |
| **H2b** | Empirical `VI` vs `IDF` MKL | **Split-dependent tradeoff** | Gains on K562 (`+0.009`/`+0.017`, `p_global = 0.020`), RPE1 (`+0.009`/`+0.012`), OOD (`+0.009`/`+0.007`, `p_global = 0.020`); neutral HepG2/Jurkat; lowers GWPS $r_{\mathrm{sys}}$ (`-0.009`) while cutting GWPS `top20_mse` (`0.0628` vs `0.0640`) |
| **H2c** | On-target correction $\mathrm{do}(g\downarrow)$ | **6/6** significant gains | `+0.006`–`+0.031` $r_{\mathrm{sys}}$, `+0.021`–`+0.067` $r_{\mathrm{sys20}}$, `-0.005` to `-0.014` `top20_mse` (`p_Holm = 0.0006`) |
| **S2a** | 1,000-readout VI (`ckg_pert_top1000`) vs full-transcriptome VI | **Equivalent within ±0.003** | `-0.003` to `+0.002` across all 6 splits (`0.000` on untouched HepG2/Jurkat) |
| **H3** | Standalone `CKG-Pert` vs published/faithful baselines | **Leads `r_sys` on 5/5 screens** | Beats two-sided Ahlmann-Eltze LPM (`5/5`), frozen `GEARS`/`scGPT` (`2/2`), `TxPert`/`TxPert-MG` (`5/5`), `PertAdapt` (`4/4` on $r_{\mathrm{sys}}$), `PRESAGE GAT K35+do` (`5/5`), and `PRESAGE GAT F40+do` (`5/5` on $r_{\mathrm{sys}}$, $r_{\mathrm{sys20}}$, $L_2$). Metric nuance: `PertAdapt (CKG+do)` wins single-architecture `top20_mse` on untouched RPE1/Jurkat; `PRESAGE F40+do` edges `centroid_acc`/`retrieval` on several screens |
| **H4a–b** | Plug-in `TxPert` (unmodified Exphormer-MG, leak-free) | **5/5** single-graph full CV; mixed multi-graph | Single-graph CKG vs GO (no `do`): `+0.010`–`+0.087` full CV (`p_Holm <= 0.007`); untouched 4/5 positive (HepG2 fold 0 `-0.062`, seed SD `0.154`). Multi-graph matched `+do`: gains on K562/RPE1/GWPS, neutral HepG2 (`-0.001`), trails unrestricted GO on pre-2024 Jurkat (`-0.014`, seed SD `0.024`) |
| **H4c–g** | Plug-in 5-head GATPool `PRESAGE` (3 tiers × 5 screens, leak-free) | **Cleanest neural gains** | Matched `+do` CKG beats MSigDB GO (`5/5`, `+0.024`–`+0.105`), K35 (`5/5`, `+0.014`–`+0.036`), F40 (`4/5` full CV `+0.005`–`+0.020`, HepG2 `+0.003` `p=0.08`; `4/5` untouched, GWPS `-0.008` seed SD `0.033`). Combined `+CKG+do` vs base wins `15/15` on both $r_{\mathrm{sys}}$ and $L_2$. Leak-free 3-fold CV `PRESAGE KRR` beats `GATPool NN` on `5/5` screens |
| **H4h–j** | Plug-in adaptive-loss `PertAdapt` (`GB.Cell-3M`, 4 cell lines, leak-free) | **Endpoint/screen-dependent** | Matched `+do` CKG raises K562 $r_{\mathrm{sys}}$ (`+0.029`, seed SD `0.047`) and lowers RPE1 $L_2$ (`-0.169`), neutral on RPE1/HepG2/Jurkat $r_{\mathrm{sys}}$. Combined `+CKG+do` vs GO lowers `top20_mse` on `4/4` cell lines (`-0.010` to `-0.026`, seed SD `0.001`–`0.007`). Shuffled collapses below zero (`-0.051` to `-0.031`) |
| **H5** | Curveball-shuffled null control | **6/6** collapse near zero | Shuffled $r_{\mathrm{sys}} \in [0.022, 0.081]$; centroid accuracy `0.501–0.505` |
| **E1–E2** | Exploratory fusion (`STRING`, `Track B`, matched `+do`) | **5/5** significant gains | `STRING+CKG` beats `STRING+GO (+do)` by `+0.012`–`+0.027` full CV; `Track B+CKG` beats `Track B (+do)` by `+0.014`–`+0.096` (up to `0.6322` untouched K562) |

---

## 2. Learned MKL Block Weights and Exploratory GO-Plus Bridge Diagnostics

Saved in [`results/confirmatory/goplus_diagnostic.json`](../results/confirmatory/goplus_diagnostic.json):

- **Normalized MKL block shares learned via exact full-output inner CV:**
  - Standard screens: `complex` **48.5%–71.8%**, `goplus_enriched_dir + goplus_sharp_bridge` **12.7%–24.8%**, `part_of` **2.5%–11.6%**, `tax_go` **3.8%–16.0%**, `reg1_goplus_unsigned` **0.5%–9.3%**, `goplus_ext` **0.0%–1.1%**.
  - Component-grouped `GWPS CPX-OOD`: `complex` drops to **16.5%**, while `goplus_enriched_dir` (**22.1%**) and `goplus_sharp_bridge` (**22.1%**) absorb **44.2%** of kernel mass (`part_of` 8.7%, `tax_go` 15.0%, `reg1` 15.5%, `goplus_ext` 0.1%).
- **Exploratory bridged non-complex subset (`<2` complex mates + new GO-Plus bridge to a training gene, $n=122$–$1{,}530$):** Post-hoc point differences vs true `go.obo` are positive on 5/6 splits (`+0.0044` to `+0.0064`; K562 `-0.0014`), with 95% CIs excluding zero only on GWPS (`[+0.0013, +0.0094]`), requiring independent replication.

---

## 3. Extensions Pruned During Development

Four candidate extensions were evaluated on development splits (`allow_test=False`) and pruned prior to freezing `CONFIRMATORY_CONTRACT.json`:

1. **Bilateral readout-side CKG smoothing:** Inner CV selected $\gamma = 0$.
2. **Hard-coded $-1$ sign inversion on `negatively_regulates` edges:** Degraded steady-state correlation on 7-day CRISPRi screens.
3. **Per-gene cosine renormalization of $K_{\mathrm{comb}}$:** No consistent development improvement over scale-normalized MKL.
4. **OmniPath signaling block:** Received zero learned MKL weight once GO-Plus and Complex Portal were included.
