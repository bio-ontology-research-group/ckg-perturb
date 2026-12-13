# X-Atlas/Orion HCT116 Prospective Holdout Execution Logs

This directory archives the verbatim Slurm stdout and stderr logs from all three execution attempts of `scripts/run_hct116_prospective.py` after contract registration tag `v1.3.0-pre-hct116` (`22:00 UTC+3`, 2026-12-12):

1. **Jobs `456507` (folds 0–3, commit at `v1.3.0-pre-hct116`):**
   - `hct116_f{0,1,2,3}_456507.{out,err}`
   - Verified SHA-256 checksums of the four Orion arrays and loaded `n_perts = 8,987`.
   - Terminated by Slurm OOM killer (`56G` node memory limit) before any model fit or evaluation metric was computed or logged.
   - Resolved by commit `3363822` (explicit `gc.collect()` and freeing intermediate kernel matrices between steps; zero change to contract, splits, models, or statistics).

2. **Jobs `456611` (folds 0–3, commit `3363822`):**
   - `hct116_f{0,1,2,3}_456611.{out,err}`
   - Completed steps 3–7 inside fold 0 and raised `TypeError: linear_ridge_kernel_dense() missing 1 required positional argument: 'tr_idx'` at step 8 before fold 0 finished, before any fold cache was written, and before any metric was printed.
   - Resolved by commit `b2731d6` (fixing three call-signature errors: passing `tr_idx` to `linear_ridge_kernel_dense`, `alphas_full` to `select_single_alpha_mse`, and positional `comp_ids` to `paired_gene_bootstrap`/`paired_gene_signflip_p`; zero change to contract, splits, models, or statistics).

3. **Jobs `456701` (folds 0–4) and `456702` (merge, commit `b2731d6`):**
   - `hct116_f{0,1,2,3,4}_456701.{out,err}`, `hct116_merge_456702.{out,err}`
   - Completed all five outer folds and merged `results/confirmatory/orion_prospective_hct116.json`, `orion_prospective_hct116_per_pert.npz`, and `orion_prospective_hct116_predictions.npz` with empty stderr on every job.
