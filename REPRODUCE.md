# Quick Reproduction Cheat-Sheet

For complete data download links, environment variable configuration (`CKG_DATA_ROOT`, `CKG_EXTERNAL_DIR`, `CKG_RESULTS_DIR`, `CKG_PAPER_DIR`), and directory layout, see [docs/data_and_reproduction.md](docs/data_and_reproduction.md).

## 1. Offline Verification

```bash
uv sync --extra dev
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
sha256sum -c PROSPECTIVE_ORION_CONTRACT.sha256
```

## 2. Fast Clean-Clone Table & Figure Reproduction (Release Archive)

```bash
curl -L -o per_pert_metrics_v1.2.2.tar.gz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.2.2/per_pert_metrics_v1.2.2.tar.gz
tar -xzf per_pert_metrics_v1.2.2.tar.gz -C results/confirmatory/
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py
```

## 3. Ontology & Biological Sanity Checks

```bash
export CKG_DATA_ROOT=/path/to/data
uv run python scripts/toy_verify.py
uv run python scripts/verify_ontology_ids.py
```

## 4. Standalone CKG-Pert, Supplementary Controls, Fusion Controls, and Orion Holdout (CPU)

```bash
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
uv run python scripts/run_confirmatory_ckg.py \
    --datasets replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood \
    --out-dir results/confirmatory
uv run python scripts/run_supplementary_controls.py
uv run python scripts/run_fusion_controls.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_presage_reweight_controls.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_orion_prospective.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/eval_frozen_gears_scgpt.py --out-dir results/confirmatory
```

## 5. Local Pseudobulk Neural Plug-ins (GPU Recommended)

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

## 6. Statistical Compilation, Diagnostics, and Figures

```bash
uv run python scripts/diagnose_goplus_bridges.py
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py
```
