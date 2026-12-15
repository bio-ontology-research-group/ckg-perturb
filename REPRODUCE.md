# Quick Reproduction Cheat-Sheet (v1.8.0)

For complete data download links, environment variable configuration (`CKG_DATA_ROOT`, `CKG_EXTERNAL_DIR`, `CKG_RESULTS_DIR`, `CKG_PAPER_DIR`), and directory layout, see [docs/data_and_reproduction.md](docs/data_and_reproduction.md).

## 1. Offline Verification

```bash
uv sync --extra dev
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
sha256sum -c PROSPECTIVE_ORION_CONTRACT.sha256
sha256sum -c PROSPECTIVE_HCT116_CONTRACT.sha256
sha256sum -c PROSPECTIVE_KOLF_CONTRACT.sha256
```

## 2. Fast Clean-Clone Table, Figure & Prediction Audits (Release Archive)

```bash
# 1. Per-perturbation metric archives across all 9 screens (including frozen KOLF2.1J) + comprehensive PIE & PRESAGE + STRING v12 / Zo-1 + R7 audits
curl -L -o per_pert_metrics_v1.8.0.tar.gz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.8.0/per_pert_metrics_v1.8.0.tar.gz
tar -xzf per_pert_metrics_v1.8.0.tar.gz -C results/confirmatory/
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py

# 2. Frozen KOLF2.1J strong-perturbation hiPSC full float16 predictions (50 MB; CC BY 4.0)
curl -L -o results/confirmatory/kolf_prospective_hipsc_predictions.npz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.8.0/kolf_prospective_hipsc_predictions.npz

# 3. Standalone clean-clone HCT116 endpoint, parallel-axis, and per-complex audit (515 MB; ~4 min, no extra per-pert archive required)
curl -L -o results/confirmatory/orion_prospective_hct116_predictions.npz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.8.0/orion_prospective_hct116_predictions.npz
uv run python scripts/run_endpoint_audit.py --hct116-only

# 4. Full float16 OWL-RO & DM-OrthMKL predictions across all 8 exploratory screens with target & readout gene IDs
curl -L -o owl_dmorth_predictions_v1.8.0.tar \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.8.0/owl_dmorth_predictions_v1.8.0.tar
tar -xf owl_dmorth_predictions_v1.8.0.tar -C results/confirmatory/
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
uv run python scripts/run_kolf_prospective.py --h5ad "$CKG_DATA_ROOT/kolf/KOLF_Strong_Perturbations.h5ad"

# Unified IDF core models, OWL-RO / DM-OrthMKL + controls (Rand 5-blk, Eq-norm, p=0),
# plain STRING v12 KRR + reimplemented Zo-1 single-screen arm, on-target/OOD audits, 20-seed Rand 5-blk + asserted go-basic:
uv run python scripts/run_idf_core_models.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
for ds in replogle_k562_essential replogle_rpe1_essential replogle_k562_gwps replogle_k562_gwps_cpx_ood; do
    uv run python scripts/run_owl_dmorth_confirmatory.py --dataset "$ds" --pre2022
    uv run python scripts/run_rand5_distribution.py --dataset "$ds" --pre2022
done
for ds in nadig_hepg2 nadig_jurkat orion_hek293t orion_hct116; do
    uv run python scripts/run_owl_dmorth_confirmatory.py --dataset "$ds" --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
done
for ds in nadig_hepg2 nadig_jurkat orion_hct116; do
    uv run python scripts/run_rand5_distribution.py --dataset "$ds" --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
done
uv run python scripts/run_zo1_single_screen.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_r7_audits.py --pre2022 --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_endpoint_audit.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/eval_frozen_gears_scgpt.py --out-dir results/confirmatory
uv run python scripts/diagnose_gears_rpe1.py
```

## 5. Official Upstream Baseline Validations (Exact 85% Train-Only PIE & Genentech/PRESAGE)

```bash
# Official unmodified Genentech/PRESAGE parity (3 seeds on K562 and RPE1 seed-1 splits;
# configure PRESAGE_REPO or --presage-repo / --work-dir as needed)
uv run python scripts/run_official_presage_parity.py \
    --datasets replogle_k562_essential replogle_rpe1_essential --seeds 0 1 2
# Exact 85% train-only kernel parity against saved official Genentech/PRESAGE predictions:
uv run python scripts/eval_presage_parity_trainonly.py

# Official ArcInstitute/PIE single-screen retraining (see scripts/pie_retrain_4cl.sbatch,
# docs/pie_run_configs/{k562,rpe1,hepg2,jurkat}/, and manifests/splits/pie_single_screen/;
# set PIE_REPO and PIE_PIXI_BIN to your local ArcInstitute/pie clone)
# followed by exact 85% train-only and train+val kernel evaluation:
uv run python scripts/eval_pie_matched.py --split-mode train_only
uv run python scripts/eval_pie_matched.py --split-mode train_plus_val
# Comprehensive 3-seed (42-44), 4,000-step convergence, and official released PIE_replogle_wdataset / PIE_replogle_xdataset audit:
uv run python scripts/eval_pie_comprehensive.py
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
