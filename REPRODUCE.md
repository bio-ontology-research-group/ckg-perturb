# Reproducing the CKG-Pert Confirmatory Benchmarks

All confirmatory experiments follow the pre-committed specification in [`CONFIRMATORY_CONTRACT.json`](CONFIRMATORY_CONTRACT.json) (`sha256sum -c CONFIRMATORY_CONTRACT.sha256`).

## 1. Required Public Data Sources

1. **GO-Plus ELK-classified OWL JSON releases**:
   - `go-plus-2025-10-10` (used for Replogle K562 essential, RPE1 essential, K562 GWPS, and GWPS CPX-OOD).
   - `go-plus-2023-11-15` (pre-May-2024 temporal holdout used for Nadig HepG2 and Jurkat).
2. **Human Gene Ontology Annotations (`goa_human.gaf.gz`)**:
   - Excludes `NOT` qualifiers and `ND` evidence codes.
   - Nadig benchmarks additionally filter annotations strictly to dates `<= 2023-12-31`.
3. **Human Complex Portal (`9606.tsv`)**: EBI Complex Portal human macromolecular complexes (`2,229` curated complexes).
4. **Perturb-seq screens**:
   - Replogle et al. (2022) K562 essential, RPE1 essential (official GEARS test splits, seeds 1 and 2), and K562 genome-wide Perturb-seq (GWPS, strong perturbations with energy-test $p < 0.01$ and $\ge 50$ cells).
   - Nadig et al. (2025) HepG2 and Jurkat Perturb-seq (`GSE264667`).
5. **Published neural baseline resources**:
   - **STRING v11.5** human protein links (`9606.protein.links.v11.5.txt.gz`).
   - **TxPert**: official `Exphormer-MG` repository and shipped `go_top_50.csv`.
   - **PRESAGE**: official 40-embedding Zenodo release (record `15587986`).
   - **PertAdapt**: official `PertAdapt` model code and open HuggingFace `genbio-ai/GB.Cell-3M` weights (`aido_cell_3m`).

Set `CKG_DATA_ROOT` (or update paths in `ckg_perturb/datasets.py` and `ckg_perturb/ontology.py`) to point to your local mirror of these files.

## 2. Verification Checks

```bash
uv run python scripts/toy_verify.py
uv run python scripts/verify_ontology_ids.py
sha256sum -c CONFIRMATORY_CONTRACT.sha256
```

## 3. Standalone CKG-Pert, Controlled Ablations, and Fusion

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood; do
    uv run python scripts/run_confirmatory_ckg.py --dataset "$ds" --out-dir results/confirmatory
done
```

Evaluate frozen GEARS and scGPT predictions on the identical Replogle K562 and RPE1 confirmatory test splits:

```bash
uv run python scripts/eval_frozen_gears_scgpt.py --out-dir results/confirmatory
```

## 4. Published Neural SOTA Plug-in Benchmarks (GPU Recommended)

### PRESAGE (KRR and PyTorch attention-pooling NN, 3 seeds)
```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    python scripts/confirmatory_presage.py --dataset "$ds" --mode krr --out-dir results/confirmatory
    python scripts/confirmatory_presage.py --dataset "$ds" --mode nn --device cuda --out-dir results/confirmatory
done
```

### TxPert (Unmodified Exphormer-MG, 3 seeds)
```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    python scripts/confirmatory_txpert.py --dataset "$ds" --device cuda --out-dir results/confirmatory
done
```

### PertAdapt (`genbio-ai/GB.Cell-3M`, 3 seeds)
```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat; do
    python scripts/confirmatory_pertadapt.py --dataset "$ds" --device cuda --out-dir results/confirmatory
done
```

## 5. Statistical Compilation, Diagnostics, and Figures

```bash
uv run python scripts/diagnose_goplus_bridges.py
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py
```

`compile_confirmatory_results.py` asserts strict 1-to-1 perturbation, fold, and stratum alignment across every saved NPZ file before computing 5,000-draw paired gene-cluster bootstrap confidence intervals and 10,000-permutation Holm-Bonferroni adjusted sign-flip $p$-values.
