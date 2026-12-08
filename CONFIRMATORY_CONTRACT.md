# Frozen Confirmatory Contract (`CKG-Pert` v1.0, ISMB/ECCB 2027)

**Frozen timestamp:** 2026-12-08 (prior to loading or scoring any confirmatory test split)  
**Machine-readable spec:** [`CONFIRMATORY_CONTRACT.json`](CONFIRMATORY_CONTRACT.json)

## 1. Anti-Leakage Lock
- Every hyperparameter, feature block, VI weighting rule, and pruning decision was finalized strictly during Gate 1 on dev/training splits (`allow_test=False`).
- Every confirmatory test split listed in §3 below will be scored **once** with `allow_test=True`. No architecture, hyperparameter, block list, or alpha grid will be modified after viewing any confirmatory test result.
- For Nadig HepG2 and Jurkat (released May 2024), strict temporal isolation is enforced: `go-plus-2023-11-15-elk.json` and human GAF filtered to annotation date `<= 20231231`.

## 2. Frozen `CKG-Pert v1.0` Method
- **7 semantically typed blocks** (purely `GO-Plus` + `Complex Portal`; zero LLMs, PPI, or other screens):
  1. `complex`: Complex Portal constitutive subunits
  2. `goplus_enriched_dir`: direct GO annotations enriched with sharp GO-Plus BP↔CC↔MF logical-definition targets (`RO_0002588`, `RO_0002592`, `RO_0002590`, `RO_0002215`, `RO_0002216`, `RO_0004009[GO]`)
  3. `part_of`: constitutive `part_of` + `occurs_in` closure
  4. `tax_go`: taxonomic GO `is_a` ancestors
  5. `goplus_sharp_bridge`: aligned sharp GO-Plus bridge space
  6. `reg1_goplus_unsigned`: 1-hop regulatory + GO-Plus bridge targets (unsigned for 7-day steady-state CRISPRi)
  7. `goplus_ext`: GO-Plus cross-ontology external fillers (ChEBI/PR/CL/UBERON/SO) + `has_participant` + ChEBI `has_role`
- **Inference:** Proposition 1 residual-agreement weighting (`VI`, power=1.0, `with_idf=True`) fit strictly on training full readouts → scale-normalized MKL (`K_comb = sum(w_b K_b) / sum(w)`, `-MSE` inner 3-fold CV) → KRR (`alpha` tuned via `-MSE` inner 3-fold CV) → explicit target knockdown intervention `do(g↓)` (median training on-target shift when `g` is among top-1000 readouts).
- **Pruned at Gate 1 (excluded from confirmatory):** readout CKG smoothing (`C2b`), hard-coded `-1` sign flip on `negatively_regulates`, per-gene `CosNorm`, and `OmniPath`.

## 3. Confirmatory Test Benchmarks (Scored Once)
1. **Replogle K562 essential:** GEARS official `split['test']`, seeds 1 & 2 (train on `split['train']`, matching Ahlmann-Eltze 2025 & published GEARS/scGPT/Geneformer/UCE/scBERT splits!).
2. **Replogle RPE1 essential:** GEARS official `split['test']`, seeds 1 & 2.
3. **Nadig HepG2 (GSE264667):** All 5 outer test folds `0..4` from `contract.json` `target_folds` (train on the other 4 folds; strict pre-May-2024 GO-Plus & GAF).
4. **Nadig Jurkat (GSE264667):** All 5 outer test folds `0..4` from `contract.json` `target_folds` (train on the other 4 folds; strict pre-May-2024 GO-Plus & GAF).
5. **Replogle K562 GWPS (strong perturbations `p < 0.01`, `n_cells >= 50`):** All 5 outer test folds `0..4` (`seed=20261208`).
6. **Replogle K562 GWPS Complex-Held-Out OOD:** 5-fold outer test split partitioning Complex Portal connected components atomically so `leaked_mates == 0` on every fold (`seed=20261208`).

## 4. Primary & Secondary Metrics and Statistical Tests
- **Primary:** Systema `r_sys` (perturbed-reference Pearson Δ) and `r_sys20` (top-20 DE perturbed-reference Pearson).
- **Secondary:** Ahlmann-Eltze `r_delta` and `L2`, Systema `centroid_acc`, TxPert `retrieval`, PertAdapt `top20_mse`, and the `noCPX` stratum (`< 2` Complex Portal mates in training).
- **Uncertainty & hypothesis tests:** Paired gene-cluster bootstrap (`n_boot=5000`, `seed=20261208`) for 95% CIs and paired two-sided gene-cluster sign-flip p-values with Holm-Bonferroni correction.

## 5. Pre-Specified Hypotheses (H1–H5)
- **H1:** `CKG-Pert` improves `r_sys`, `r_delta`, and `L2` over `Untyped GO KRR` and `Flat GO-Plus + VI` across all 5 benchmarks.
- **H2:** GO-Plus logical definitions improve `r_sys` over `MKL go.obo-only + VI` on `K562_gwps` and `K562_gwps Complex-Held-Out OOD`, and Proposition 1 VI improves `r_sys` over `MKL GO-Plus no-VI`.
- **H3:** Standalone `CKG-Pert` outperforms `lpm_selftrained`, `TxPert`, `PertAdapt (GB.Cell-3M)`, and `PRESAGE Knowledge_35` across all 5 benchmarks, and `PRESAGE Full_40` on K562 ess, HepG2, Jurkat, and `K562_gwps`.
- **H4:** Plugging our typed GO-Plus CKG (+ `do(g↓)`) into `PRESAGE_NN`, `TxPert (Exphormer-MG)`, and `PertAdapt (GB.Cell-3M)` improves `r_sys` and `L2` over each model's native untyped GO / knowledge pool.
- **H5:** Curveball-shuffled CKG collapses to `train_mean` (`r_sys ≈ 0`, `centroid_acc ≈ 0.50`) across all benchmarks.
