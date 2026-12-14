# Python API Reference

All primary classes and functions are re-exported from the top-level `ckg_perturb` package.

---

## `ckg_perturb.config`

### `CKGPaths`
Frozen dataclass holding resolved `Path` objects for ontologies (`go_plus_2025`, `go_plus_2023`, `gaf`, `complex_portal`, `omnipath`), Perturb-seq screens (`gears_dir`, `perturbseq_dir`, `nadig_dir`), external baseline repositories/caches (`string_parquet`, `txpert_repo`, `presage_cache`, `pertadapt_root`, `hf_gbcell_dir`, `frozen_pred_dir`), and outputs (`results_dir`, `paper_ckg_dir`).

### `get_paths() -> CKGPaths`
Resolves all paths from environment variables (`CKG_DATA_ROOT`, `CKG_EXTERNAL_DIR`, `CKG_RESULTS_DIR`, `CKG_PAPER_DIR`, and per-resource overrides) with repository-relative fallbacks.

---

## `ckg_perturb.ontology`

### Constants
- `OWL_RO_5BLOCKS`: Five-block `OWL-RO` tuple `["complex", "owl_go_cpx_bridged", "gaf_bp_reg", "gaf_mf", "gaf_loc"]`.
- `CKG_V1_BLOCKS`: Frozen 7-block tuple `["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned", "goplus_ext"]`.
- `GO_OBO_V1_BLOCKS`: 5-block ablation list `["complex", "direct_go", "part_of", "tax_go", "reg1_go_unsigned"]`.

### `OntologyCKG`
Dataclass encapsulating an ELK-classified GO-Plus ontology graph, human GAF annotations, and Complex Portal memberships.

- **`OntologyCKG.load(go_plus_elk_json, gaf_gz, complex_portal_tsv, omnipath_tsv=None, gaf_date_cutoff=None, exclude_evidence=('ND',), include_ldefs=True) -> OntologyCKG`**  
  Parses ELK-classified GO-Plus JSON (`nodes`, `edges`, and when `include_ldefs=True`, `logicalDefinitionAxioms`), loads human GAF 2.2 excluding `NOT` qualifiers, `exclude_evidence`, and annotations dated after `gaf_date_cutoff` (`YYYYMMDD`), and parses Complex Portal human complexes. When `include_ldefs=False`, reads strictly `edges` so zero GO-Plus logical-definition restrictions enter `part_of`, `occurs_in`, or regulatory maps. Populates `.stats` with verified node/edge/axiom counts.
- **`owl_protein_complex_classes() -> Set[str]`**  
  Returns all ELK-entailed `GO:0032991` (*protein-containing complex*) subclasses and `BFO:0000050` (`part_of`) classes.
- **`extract_owl_ro_blocks(genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]`**  
  Materializes the five `OWL_RO_5BLOCKS` plus the collision-free information-matched `flat_owl_ro_concat` control and the bridge-ablated `owl_go_cpx_nobridge` variant.
- **`extract_ckg_v1_blocks(genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]`**  
  Materializes all 7 `CKG_V1_BLOCKS`, `GO_OBO_V1_BLOCKS`, `untyped_go`, `flat_all_obo`, `flat_all_goplus`, zero-overwrite `flat_concat_goplus`, and zero-overwrite 6-block `flat_non_cpx_goplus` (used by the 2-block `Complex Portal | flat non-complex GO` ablation).
- **`transitive_closure(rel_map, seeds, max_depth=10) -> Set[str]`**  
  Bounded-depth transitive closure over a directed relation map (`part_of` or `is_a`).
- **`early_response_knockdown(gene, max_mech_steps=1, include_goplus=True) -> Tuple[Dict[str, int], Set[str]]`**  
  Signed early-response qualitative propagation under gene knockdown returning `(signed_targets, conflicted_nodes)` with explicit abstention whenever minimal opposing paths exist.

---

## `ckg_perturb.models`

### Feature Matrices and Kernels
- **`build_feature_matrix(genes, feat_dict, train_idx, min_train_df=2, max_train_df=250) -> Tuple[np.ndarray, List[str]]`**  
  Builds a dense `(n_genes, n_features)` matrix filtering columns strictly by training document frequency (`min_train_df <= df_train <= max_train_df`).
- **`idf_cosine_kernel(X, train_idx) -> np.ndarray`**  
  Standard IDF-weighted cosine kernel fit on `train_idx` (used for the `IDF-only MKL` and `Untyped GO` ablations).
- **`svd_embedding_cosine_kernel(X, train_idx, n_components=128) -> np.ndarray`**  
  Dense truncated-SVD ontology-embedding cosine kernel (train-only IDF + exact Gram-matrix eigendecomposition, `GO-Plus SVD-128`).
- **`residual_agreement_weights(X_train, R_res_train, power=1.0, use_odds=False) -> np.ndarray`**  
  Computes per-feature off-diagonal perturbation-specific residual agreement $a_j$, clipping $a_j \le 0$ to zero.
- **`version_invariant_kernel_loo(X_train, D_train, power=1.0, use_odds=False, with_idf=True) -> Tuple[np.ndarray, np.ndarray]`**  
  Fits empirical residual-agreement weights $w_j = \max(0, a_j)^{\mathrm{power}} \cdot \mathrm{idf}_j^2$ on training profiles and returns `(K_train, w)`.
- **`apply_weighted_kernel(X_all, w) -> np.ndarray`**  
  Applies learned feature weights $\sqrt{w_j}$ across all genes and returns the L2-normalized positive semi-definite cosine kernel.
- **`combine_kernels(Ks, weights, cos_norm=False) -> np.ndarray`**  
  Scale-normalized convex combination $K_{\mathrm{comb}} = (\sum_b \gamma_b K_b)/(\sum_b \gamma_b)$.

### Exact MKL, KRR, Surgical Controls, and Intervention
- **`optimize_mkl_mse(inner_splits, fold_Ks, Y_train, block_order, ...) -> Tuple[Dict[str, float], float]`**  
  Two-pass coordinate search minimizing **exact full-output 3-fold inner-CV MSE** directly via Cholesky factorization across all target columns of `Y_train` (no low-rank target projection), followed by exact full-output inner-CV selection of ridge parameter `alpha`.
- **`select_single_alpha_mse(inner_splits, fold_Ks, Y_train, block_name, ...) -> float`**  
  Selects ridge parameter `alpha` via exact full-output 3-fold inner-CV MSE for single-kernel comparators (`Untyped GO`, `flat_concat_vi`, `STRING`).
- **`project_mean_decomp(Y, train_mean) -> Tuple[np.ndarray, np.ndarray]`**  
  Decomposes residual matrix `Y - train_mean` into its exact parallel-plus-constant component and orthogonal component $P_{\perp}(Y - \mu_{\mathrm{tr}})$.
- **`temper_orth_targets(Y_orth, power, tau_frac=0.25) -> np.ndarray`**  
  Applies power tempering $z_i(p) = y_i^{\perp}/(\|y_i^{\perp}\|_2 + \tau_0)^p - \bar{z}(p)$ with noise-floor stabilizer $\tau_0 = \mathrm{tau\_frac} \cdot \mathrm{median}_k \|y_k^{\perp}\|_2$.
- **`optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_train, block_order, ...) -> Dict`**  
  Two-pass Cholesky-cached coordinate search maximizing exact 3-fold inner-CV $r_{\mathrm{sys}}^{\perp}$ over block weights $\gamma^{\perp}$, ridge $\alpha^{\perp}$, and power $p \in \{0, 0.25, 0.5, 0.75, 1\}$, returning optimal hyperparameters and zero-intercept inner-OOF amplitude $\beta_0 \ge 0$.
- **`predict_dm_orth(K_full, n_tr, Y_train, fit, pred_mse_base=None) -> np.ndarray`**  
  Reconstructs $\hat{Y}_{\mathrm{DM}} = \hat{Y}_{\mathrm{MSE}}^{\parallel} + \beta_0 P_{\perp}(\hat{D}_{\mathrm{te}})$. When `pred_mse_base` (from an independently fitted MSE-MKL baseline) is passed, locks the parallel-plus-constant component identically (`<1e-12` discrepancy pre-shift) even when directional and MSE block weights differ, and yields exact `0.000` pre-shift orthogonal residual for unannotated test genes ($K_{\mathrm{te,tr}}^{\perp} = 0$).
- **`krr_fit_predict(K_train, K_eval_train, Y_train, alpha) -> np.ndarray`**  
  Closed-form kernel ridge regression with $10^4$ intercept offset.
- **`ahlmann_eltze_lpm_fit_predict(Y_train_full, Y_train_top, train_genes, eval_genes, readout_genes_full, inner_splits, ...) -> np.ndarray`**  
  Two-sided linear perturbation model (`solve_y_axb`) following Ahlmann-Eltze et al. (2025) with training-only PCA embeddings and inner-CV selection of $(\lambda_A, \lambda_B)$.
- **`compute_complex_component_ids(genes, gene_complexes) -> List[str]`**  
  Computes Complex Portal connected-component cluster IDs across all perturbations so shared macromolecular subunits are resampled together in paired inference on every screen.
- **`make_random_feature_partition(flat_concat_dict, genes, n_groups=7, block_sizes=None, seed=20261208) -> Dict[str, Dict[str, Dict[str, float]]]`**  
  Membership-preserving random partition of a flat union feature dictionary into `n_groups` equal-size or exact `block_sizes`-matched MKL blocks for semantic-partitioning controls (7-block CKG and 5-block `Rand 5-blk OWL-RO`).
- **`make_component_grouped_inner_splits(train_genes, component_ids, n_folds=3, seed=20261208) -> List[Tuple[np.ndarray, np.ndarray]]`**  
  Groups inner 3-fold CV splits atomically by Complex Portal connected components for zero-mate OOD hyperparameter selection.
- **`apply_self_knockdown_intervention(preds, eval_genes, readout_genes_top, train_genes, Y_train_top) -> np.ndarray`**  
  Applies the on-target knockdown shift by setting only the single self-coordinate $\hat{Y}_{g,g}$ to the training-median on-target knockdown shift whenever $g$ belongs to `readout_genes_top`.
- **`curveball_shuffle_features(genes, feat_dict, seed=20261208, n_trades=50) -> Dict[str, Dict[str, float]]`**  
  Degree-preserving bipartite randomization (Strona et al. Curveball algorithm) preserving exact per-gene and per-class degrees.

---

## `ckg_perturb.datasets`

### `PerturbFold`
Dataclass containing `name`, `train_genes`, `eval_genes`, `readout_genes`, `top_idx` (top-1,000 highest-expression control readouts), `D_train_full`, `D_train_top`, `D_eval_top` (`None` unless `allow_test=True`), and `ctrl_full`.

### Loaders (Strict `allow_test=False` Guard by Default)
- **`load_replogle_gears(ds, seed=1, top_k=1000, allow_test=False) -> PerturbFold`**: Official GEARS splits for `replogle_k562_essential` and `replogle_rpe1_essential`.
- **`load_nadig_outer_folds(cell_line, top_k=1000, allow_test=False) -> List[PerturbFold]`**: All 5 outer CV folds for `hepg2` and `jurkat`.
- **`load_replogle_gwps_outer_folds(min_cells=50, top_k=1000, strong_only=True, allow_test=False, seed=20261208) -> List[PerturbFold]`**: 5-fold outer CV on Replogle K562 GWPS strong perturbations ($n=3{,}646$).
- **`load_replogle_gwps_cpx_ood_folds(ckg, min_cells=50, top_k=1000, strong_only=True, allow_test=False, seed=20261208) -> List[PerturbFold]`**: 5-fold Complex-Held-Out OOD split partitioning Complex Portal connected components atomically across folds (asserts `leaked_mates == 0` on every fold).

---

## `ckg_perturb.metrics`

- **`mean_orth_pearson_rows(pred_delta, obs_delta, train_mean_delta) -> np.ndarray`**  
  Computes mean-orthogonalized residual correlation $r_{\mathrm{sys}}^{\perp}$ (Eq. 1), projecting out the unit centered training-mean vector $\hat{u}$ so both the constant training mean and no-change ($\hat{y}_i = 0$) score exact `0.000`.
- **`prediction_centered_pearson_rows(pred_delta, obs_delta, train_mean_delta) -> np.ndarray`**  
  Prediction-centered residual correlation used in the GEARS mean-shift bias diagnosis.
- **`retrieval_score(pred_delta, obs_delta) -> np.ndarray`**  
  Fold-scoped Pearson-delta retrieval with exact mid-rank fractional tie credit (`(strict_wins + 0.5 * ties) / (n - 1)` excluding self, treating undefined zero-variance correlations as `0.0`), assigning exact chance score `0.500` to constant or zero predictions.
- **`evaluate_predictions(pred_delta, obs_delta, train_mean_delta) -> dict[str, np.ndarray]`**  
  Returns per-perturbation vectors for `r_sys_orth`, `r_sys`, `r_sys20` (top-20 largest $|\tilde{y}|$ residual readouts), `r_delta`, `l2`, `centroid_acc`, `retrieval` (fractional tie credit), and `top20_mse` (top-20 largest $|y|$ control-subtracted readouts).
- **`summarize_metrics(m, mask=None) -> dict[str, float]`**  
  Computes finite means across all observations or a boolean stratum mask (e.g., `noCPX` or `untouched`).
- **`paired_gene_bootstrap(vals_a, vals_b, clusters, n_boot=5000, seed=20261208) -> dict[str, float]`**  
  Paired cluster bootstrap returning `delta`, `ci_lo`, `ci_hi`, and `p_two_sided` using Complex Portal connected-component clusters across every screen.
- **`paired_gene_signflip_p(vals_a, vals_b, clusters, n_perm=10000, seed=20261208) -> float`**  
  Two-sided exact/Monte Carlo paired cluster sign-flip permutation $p$-value.
- **`holm_bonferroni(pvals: list[float]) -> list[float]`**  
  Step-down Holm-Bonferroni family-wise error rate adjustment.
