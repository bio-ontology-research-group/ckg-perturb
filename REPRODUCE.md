# Quick Reproduction Cheat-Sheet (v1.4.0)

For complete data download links, environment variable configuration (`CKG_DATA_ROOT`, `CKG_EXTERNAL_DIR`, `CKG_RESULTS_DIR`, `CKG_PAPER_DIR`), and directory layout, see [docs/data_and_reproduction.md](docs/data_and_reproduction.md).

## 1. Offline Verification

```bash
uv sync --extra dev
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
sha256sum -c PROSPECTIVE_ORION_CONTRACT.sha256
sha256sum -c PROSPECTIVE_HCT116_CONTRACT.sha256
```

## 2. Fast Clean-Clone Table, Figure & HCT116 Prediction Audit (Release Archive)

```bash
curl -L -o per_pert_metrics_v1.4.0.tar.gz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.4.0/per_pert_metrics_v1.4.0.tar.gz
tar -xzf per_pert_metrics_v1.4.0.tar.gz -C results/confirmatory/
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py

# Optional: download full HCT116 prediction matrices (515 MB) to reproduce the endpoint & per-complex audit directly
curl -L -o results/confirmatory/orion_prospective_hct116_predictions.npz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.4.0/orion_prospective_hct116_predictions.npz
```

## 3. Ontology & Biological Sanity Checks

```bash
export CKG_DATA_ROOT=/path/to/data
uv run python scripts/toy_verify.py
uv run python scripts/verify_ontology_ids.py
```

## 4. Core IDF Models, OWL-RO / DM-OrthMKL, Ablations, and Prospective Holdouts (CPU)

```bash
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
uv run python scripts/run_confirmatory_ckg.py \
    --datasets replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood \
    --out-dir results/confirmatory
uv run python scripts/run_supplementary_controls.py
uv run python scripts/run_fusion_controls.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_presage_reweight_controls.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_orion_prospective.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_hct116_prospective.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"

# Unified IDF core models across non-HCT116 screens, full endpoint audit (r_sys_orth + per-complex biology),
# and OWL-RO 5-block + DM-OrthMKL confirmatory evaluation across all 8 screens:
uv run python scripts/run_idf_core_models.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_endpoint_audit.py
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood orion_hek293t orion_hct116; do
    uv run python scripts/run_owl_dmorth_confirmatory.py --dataset "$ds" --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
done
uv run python scripts/eval_frozen_gears_scgpt.py --out-dir results/confirmatory
uv run python scripts/diagnose_gears_rpe1.py
```

## 5. Official Upstream Baseline Validations (PIE & Genentech/PRESAGE)

```bash
# Official unmodified Genentech/PRESAGE parity (3 seeds on K562 and RPE1 seed-1 splits)
uv run python scripts/run_official_presage_parity.py \
    --datasets replogle_k562_essential replogle_rpe1_essential --seeds 0 1 2

# Official ArcInstitute/PIE single-screen retraining (see scripts/pie_retrain_4cl.sbatch,
# docs/pie_run_configs/{k562,rpe1,hepg2,jurkat}/, and manifests/splits/pie_single_screen/)
# followed by strict train-only (85% parity) and train+val kernel evaluation:
uv run python scripts/eval_pie_matched.py --train-only
uv run python scripts/eval_pie_matched.py
```

## 6. Local Pseudobulk Neural Plug-in Sensitivity Tests (GPU Recommended)

```bash
export CKG_EXTERNAL_DIR=/path/to/external
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    uv run --extra neural python scripts/confirmatory_presage.py --dataset "$ds" --mode krr --out-dir results/confirmatory
    uv run --extra neural python scripts/confirmatory_presage.py --dataset "$ds" --mode nn --device cuda --seeds 0 1 2 --out-dir results/confirmatory
    uv run --extra neural python scripts/confirmatory_txpert.py --dataset "$ds" --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat; do
    uv run --extra neural python scripts/confirmatory_pertadapt.py --dataset "$ds" --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
```

## 7. Statistical Compilation, Diagnostics, Tables, and Figures

```bash
uv run python scripts/diagnose_goplus_bridges.py
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py
```
