# Confirmatory Evaluation Results and Boundary Conditions

All confirmatory benchmarks were pre-registered in [`CONFIRMATORY_CONTRACT.json`](../CONFIRMATORY_CONTRACT.json) (frozen at Git commit `25e1615` before touching any held-out test split). Full machine-readable outputs are archived in [`results/confirmatory/master_confirmatory_stats.json`](../results/confirmatory/master_confirmatory_stats.json) and [`results/confirmatory/MASTER_CONFIRMATORY_REPORT.md`](../results/confirmatory/MASTER_CONFIRMATORY_REPORT.md).

---

## 1. Pre-Registered Hypothesis Outcomes (H1–H5)

| Family | Contrast | Outcome Across Confirmatory Splits | Statistical Summary ($p_{\mathrm{Holm}}$) |
| :--- | :--- | :--- | :--- |
| **H1a** | `CKG-Pert` vs `Untyped GO KRR` | **6/6** significant gains | `+0.051` to `+0.080` $r_{\mathrm{sys}}$, all $p_{\mathrm{Holm}} = 0.0006$ |
| **H1b** | `CKG-Pert (no do)` vs identical-fact `Flat+VI` | **6/6** significant gains | `+0.008` (K562, $p=0.033$), `+0.017` (RPE1, $p=0.004$), `+0.015`–`+0.021` (HepG2/Jurkat/GWPS/OOD, $p=0.0006$) |
| **H1c** | `CKG-Pert` vs degree-preserving `Shuffled CKG` | **6/6** significant gains | Shuffled collapses to $r_{\mathrm{sys}} \in [0.024, 0.083]$; centroid accuracy `0.501–0.502` |
| **H2a** | `GO-Plus` vs `go.obo` MKL (all genes pooled) | **Null globally; localized positive** | Pooled $\Delta r_{\mathrm{sys}} \in [-0.001, +0.001]$ ($p_{\mathrm{Holm}} \ge 0.89$); see §2 below |
| **H2b** | Proposition 1 `VI` vs `IDF cosine` | **6/6** positive; **2/6** significant | Significant on largest/OOD screens: K562 GWPS (`+0.004`, $p=0.0006$) and GWPS CPX-OOD (`+0.009`, $p=0.0006$) |
| **H2c** | Explicit target knockdown $\mathrm{do}(g\downarrow)$ | **6/6** significant gains | `+0.006` to `+0.030` $r_{\mathrm{sys}}$, `+0.021` to `+0.066` $r_{\mathrm{sys20}}$, `-3%` to `-11%` `top20_mse` ($p=0.0006$) |
| **H3** | Standalone `CKG-Pert` vs published SOTA | **New standalone SOTA** | Beats `lpm_selftrained` (`5/5`), `GEARS` (`2/2`), `scGPT` (`2/2`), `TxPert GO` (`5/5`), `TxPert-MG` (`5/5`), `PertAdapt` (`4/4` on $r_{\mathrm{sys}}$ & `top20_mse`), `PRESAGE K35` (`5/5`), and `PRESAGE Full_40` (`3/5` wins, `2/5` ties) |
| **H4a–b** | Plug-in `TxPert` (Exphormer-MG) | **5/5** single-graph & **5/5** multi-graph | `CKG vs GO` before $\mathrm{do}$: `+0.003` to `+0.078` ($p\le 0.031$); `MG(STR+CKG+do)` vs `MG(STR+GO)`: `+0.008` to `+0.057` ($p\le 0.012$) |
| **H4c–g** | Plug-in `PRESAGE NN` (3 tiers × 5 screens) | **15/15** significant with `+CKG+do` | All 15/15 $p_{\mathrm{Holm}}=0.0005$; `Full_40+CKG+do` reaches `0.542`, `0.466`, `0.420`, `0.371`, `0.296` |
| **H4i–j** | Plug-in `PertAdapt` (`GB.Cell-3M`, 4 cell lines) | **4/4** significant on both metrics | `+0.024` to `+0.095` $r_{\mathrm{sys}}$ ($p\le 0.002$) and `-6.8%` to `-15.5%` `top20_mse` ($p\le 0.0005$); shuffled `0.009–0.047` |
| **H5** | Complementary fusion (`STRING`, `Track B`) | **5/5** significant gains | `STRING+CKG` beats `STRING+GO` by `+0.027`–`+0.046` ($p=0.0005$); `Track B+CKG` beats `Track B` by `+0.028`–`+0.113` ($p=0.0005$, reaching `0.630` K562) |

---

## 2. Learned MKL Block Weights and Localized GO-Plus Bridge Diagnostics

Saved in [`results/confirmatory/goplus_diagnostic.json`](../results/confirmatory/goplus_diagnostic.json):

- **Normalized MKL block shares learned strictly inside training folds:**
  - `complex` (Complex Portal): **55%–71%**
  - `goplus_enriched_dir` + `goplus_sharp_bridge`: **12%–27%** (`goplus_sharp_bridge` alone receives **2.9%–13.7%** across all 6 splits, peaking at 13.7% on Replogle K562 essential)
  - `part_of` + `occurs_in`: **3%–12%**
  - `tax_go` (`is_a` ancestors): **7%–14%**
  - `reg1_goplus_unsigned`: **0%–7%**
  - `goplus_ext` (ChEBI/PR/CL/UBERON/SO): **0.0%–1.3%**
- **Why pooled H2a is small while localized bridge effects are consistent:** Once Complex Portal and `part_of`/`occurs_in` are already separated inside relation-typed MKL, most strongly co-perturbed genes share direct constitutive annotations. Across all 6 splits, however, GO-Plus `EquivalentClasses` improves full-split `centroid_acc` (`+0.0002` to `+0.0048`, largest on `GWPS CPX-OOD`), improves `noCPX` $r_{\mathrm{sys}}$ (`+0.0003` to `+0.0021`), and improves non-complex perturbations that acquire a new GO-Plus sharp cross-branch bridge to a training gene (`bridged & noCPX`, $n=122$–$1{,}530$ across splits): `+0.0045` (K562), `+0.0028` (RPE1), `+0.0006` (HepG2), `+0.0045` (Jurkat), `+0.0029` (K562 GWPS), and `+0.0033` (GWPS OOD).

---

## 3. Extensions Pruned During Development (Prior to Confirmatory Freeze)

Four candidate extensions were evaluated exclusively on development/training splits (`allow_test=False`) and pruned prior to freezing `CONFIRMATORY_CONTRACT.json`:

1. **Bilateral readout-side CKG smoothing:** Inner-CV consistently selected $\gamma = 0$.
2. **Hard-coded $-1$ sign inversion on `negatively_regulates` edges:** Degraded correlation on 7-day steady-state CRISPRi screens because homeostatic feedback remodeling induces positive residual correlation between regulators and targets.
3. **Per-gene cosine renormalization of $K_{\mathrm{comb}}$:** No consistent development improvement over scale-normalized MKL.
4. **OmniPath signaling block:** Received zero learned MKL weight once GO-Plus and Complex Portal were included.
