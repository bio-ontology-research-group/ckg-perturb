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
- `CKG_V1_BLOCKS`: Frozen 7-block tuple `["complex", "goplus_enriched_dir", "part_of", "tax_go", "goplus_sharp_bridge", "reg1_goplus_unsigned", "goplus_ext"]`.
- `GO_OBO_V1_BLOCKS`: 5-block ablation list `["complex", "direct_go", "part_of", "tax_go", "reg1_go_unsigned"]`.

### `OntologyCKG`
Dataclass encapsulating an ELK-classified GO-Plus ontology graph, human GAF annotations, and Complex Portal memberships.

- **`OntologyCKG.load(go_plus_elk_json, gaf_gz, complex_portal_tsv, omnipath_tsv=None, gaf_date_cutoff=None, exclude_evidence=('ND',)) -> OntologyCKG`**  
  Parses ELK-classified GO-Plus JSON (`nodes`, `edges`, `logicalDefinitionAxioms`), loads human GAF 2.2 excluding `NOT` qualifiers, `exclude_evidence`, and annotations dated after `gaf_date_cutoff` (`YYYYMMDD`), and parses Complex Portal human complexes. Populates `.stats` with verified node/edge/axiom counts.
- **`extract_ckg_v1_blocks(genes: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]`**  
  Materializes all 7 frozen `CKG_V1_BLOCKS`, `GO_OBO_V1_BLOCKS`, `untyped_go`, `flat_all_obo`, and `flat_all_goplus` (`block_name -> gene_symbol -> {feature_key: weight}`). Flat comparators are built after `reg1` alignment so they carry the exact same materialized facts without block separation.
- **`transitive_closure(rel_map, seeds, max_depth=10) -> Set[str]`**  
  Bounded-depth transitive closure over a directed relation map (`part_of` or `is_a`).
- **`early_response_knockdown(gene, max_mech_steps=1, include_goplus=True) -> Tuple[Dict[str, int], Set[str]]`**  
  Signed early-response qualitative propagation under `do(gene↓)` returning `(signed_targets, conflicted_nodes)` with explicit abstention whenever minimal opposing paths exist.

---

## `ckg_perturb.models`

### Feature Matrices and Kernels
- **`build_feature_matrix(genes, feat_dict, train_idx, min_train_df=2, max_train_df=250) -> Tuple[np.ndarray, List[str]]`**  
  Builds a dense `(n_genes, n_features)` matrix filtering columns strictly by training document frequency (`min_train_df <= df_train <= max_train_df`).
- **`idf_cosine_kernel(X, train_idx) -> np.ndarray`**  
  Standard IDF-weighted cosine kernel fit strictly on `train_idx` (used for the `no-VI` and `Untyped GO` ablations).
- **`residual_agreement_weights(X_train, R_res_train, power=1.0, use_odds=False) -> np.ndarray`**  
  Computes per-feature Proposition 1 off-diagonal perturbation-specific residual agreement $a_j$, clipping $a_j \le 0$ to zero.
- **`version_invariant_kernel_loo(X_train, D_train_full, power=1.0, use_odds=False, with_idf=True) -> Tuple[np.ndarray, np.ndarray]`**  
  Fits Proposition 1 VI weights $w_j = \max(0, a_j)^{\mathrm{power}} \cdot \mathrm{idf}_j^2$ strictly on training profiles and returns `(K_train, w)`.
- **`apply_weighted_kernel(X_all, w) -> np.ndarray`**  
  Applies learned feature weights $\sqrt{w_j}$ across all genes and returns the L2-normalized positive semi-definite cosine kernel.
- **`combine_kernels(Ks, weights, cos_norm=False) -> np.ndarray`**  
  Scale-normalized convex combination $K_{\mathrm{comb}} = (\sum_b \gamma_b K_b)/(\sum_b \gamma_b)$.

### Nested Inner-CV MKL, KRR, Intervention, and Null Controls
- **`optimize_mkl_mse(inner_splits, fold_Ks, Y_train, block_order, ...) -> Tuple[Dict[str, float], float]`**  
  Two-pass coordinate search minimizing exact 3-fold inner-CV MSE in the top-64 SVD subspace of `Y_train`, followed by exact full-1,000-gene inner-CV MSE selection of ridge parameter `alpha`.
- **`select_single_alpha_mse(inner_splits, fold_Ks, Y_train, block_name, ...) -> float`**  
  Selects ridge parameter `alpha` via exact 3-fold inner-CV MSE for single-kernel comparators (`Untyped GO`, `Flat+VI`, `STRING`).
- **`krr_fit_predict(K_train, K_eval_train, Y_train, alpha) -> np.ndarray`**  
  Closed-form kernel ridge regression with $10^4$ intercept offset.
- **`apply_self_knockdown_intervention(preds, eval_genes, readout_genes_top, train_genes, Y_train_top) -> np.ndarray`**  
  Applies explicit $\mathrm{do}(g\downarrow)$ by setting $\hat{Y}_{g,g}$ to the training-median on-target knockdown shift whenever $g$ belongs to `readout_genes_top`.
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
- **`load_nadig_dev_fold(...)` / `load_replogle_gwps(...)`**: Development-split loaders used strictly prior to confirmatory freezing.

---

## `ckg_perturb.metrics`

- **`evaluate_predictions(pred_delta, obs_delta, train_mean_delta) -> dict[str, np.ndarray]`**  
  Returns per-perturbation vectors for `r_sys`, `r_sys20`, `r_delta`, `l2`, `centroid_acc`, `retrieval`, and `top20_mse`.
- **`summarize_metrics(m, mask=None) -> dict[str, float]`**  
  Computes finite means across all observations or a boolean stratum mask (e.g., `noCPX`).
- **`paired_gene_bootstrap(vals_a, vals_b, genes, n_boot=5000, seed=20261208) -> dict[str, float]`**  
  Paired gene-cluster bootstrap returning `delta`, `ci_lo`, `ci_hi`, and `p_two_sided`, keeping repeated seed observations of the same gene together.
- **`paired_gene_signflip_p(vals_a, vals_b, genes, n_perm=10000, seed=20261208) -> float`**  
  Two-sided exact/Monte Carlo paired gene-cluster sign-flip permutation $p$-value.
- **`holm_bonferroni(pvals: list[float]) -> list[float]`**  
  Step-down Holm-Bonferroni family-wise error rate adjustment.
