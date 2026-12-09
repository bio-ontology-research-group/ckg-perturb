# Quick Reproduction Cheat-Sheet

For complete data download links, environment variable configuration (`CKG_DATA_ROOT`, `CKG_EXTERNAL_DIR`, `CKG_RESULTS_DIR`, `CKG_PAPER_DIR`), and directory layout, see [docs/data_and_reproduction.md](docs/data_and_reproduction.md).

## 1. Offline Verification

```bash
uv sync --extra dev
uv run --extra dev pytest -v
sha256sum -c CONFIRMATORY_CONTRACT.sha256
```

## 2. Ontology & Biological Sanity Checks

```bash
export CKG_DATA_ROOT=/path/to/data
uv run python scripts/toy_verify.py
uv run python scripts/verify_ontology_ids.py
```

## 3. Standalone CKG-Pert, Ablations, and Fusion

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood; do
    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    uv run python scripts/run_confirmatory_ckg.py --dataset "$ds" --out-dir results/confirmatory
done
uv run python scripts/eval_frozen_gears_scgpt.py --out-dir results/confirmatory
```

## 4. Neural SOTA Plug-ins (GPU Recommended)

```bash
export CKG_EXTERNAL_DIR=/path/to/external

# PRESAGE (KRR + NN)
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    uv run --extra neural python scripts/confirmatory_presage.py --dataset "$ds" --mode krr --out-dir results/confirmatory
    uv run --extra neural python scripts/confirmatory_presage.py --dataset "$ds" --mode nn --device cuda --out-dir results/confirmatory
done

# TxPert (Exphormer-MG)
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    uv run --extra neural python scripts/confirmatory_txpert.py --dataset "$ds" --device cuda --out-dir results/confirmatory
done

# PertAdapt (GB.Cell-3M)
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat; do
    uv run --extra neural python scripts/confirmatory_pertadapt.py --dataset "$ds" --device cuda --out-dir results/confirmatory
done
```

## 5. Statistical Compilation, Diagnostics, and Figures

```bash
uv run python scripts/diagnose_goplus_bridges.py
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py
```
