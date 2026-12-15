# Data Acquisition and Benchmark Reproduction Guide

All evaluation protocols follow [`CONFIRMATORY_CONTRACT.json`](../CONFIRMATORY_CONTRACT.json) (exploratory scoring rounds on the five established Perturb-seq screens), [`PROSPECTIVE_ORION_CONTRACT.json`](../PROSPECTIVE_ORION_CONTRACT.json) (pre-registered single-shot HEK293T holdout, $n=4{,}297$, tagged `v1.2.0-pre-orion`), [`PROSPECTIVE_HCT116_CONTRACT.json`](../PROSPECTIVE_HCT116_CONTRACT.json) (pre-registered single-shot HCT116 holdout, $n=8{,}987$, 609 complex-partnered targets across 94 full-graph clusters, tagged `v1.3.0-pre-hct116`), and [`PROSPECTIVE_KOLF_CONTRACT.json`](../PROSPECTIVE_KOLF_CONTRACT.json) (pre-registered single-shot KOLF2.1J hiPSC holdout on $r_{\mathrm{sys}}^{\perp}$, $n=1{,}642$, `1,303` clusters, tagged `v1.7.0-pre-kolf`). Verify contract integrity before running reproductions:

```bash
sha256sum -c CONFIRMATORY_CONTRACT.sha256
sha256sum -c PROSPECTIVE_ORION_CONTRACT.sha256
sha256sum -c PROSPECTIVE_HCT116_CONTRACT.sha256
sha256sum -c PROSPECTIVE_KOLF_CONTRACT.sha256
```

---

## 1. Environment Variables and Directory Layout

`ckg_perturb/config.py` resolves all data and output directories from environment variables so no hardcoded local paths are needed:

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CKG_DATA_ROOT` | `<repo>/data` | Root directory for ontologies, GAF, Complex Portal, and Perturb-seq screens |
| `CKG_EXTERNAL_DIR` | `<repo>/external` | Optional directory for TxPert, PRESAGE Zenodo cache, PertAdapt, and `GB.Cell-3M` |
| `CKG_RESULTS_DIR` | `<repo>/results` | Output directory for benchmark JSON/NPZ files |
| `CKG_PAPER_DIR` | `<repo>/results/paper_exports` | Output directory for LaTeX macros, tables, and vector PDF figures |

Per-resource overrides (`CKG_GO_PLUS_2025`, `CKG_GO_PLUS_2023`, `CKG_GO_PLUS_2022`, `CKG_GAF`, `CKG_COMPLEX_PORTAL`, `CKG_OMNIPATH`, `CKG_GEARS_DIR`, `CKG_PERTURBSEQ_DIR`, `CKG_NADIG_DIR`, `CKG_STRING_PARQUET`, `CKG_TXPERT_REPO`, `CKG_PRESAGE_CACHE`, `CKG_PERTADAPT_ROOT`, `CKG_HF_GBCELL_DIR`, `CKG_FROZEN_PRED_DIR`) are also supported.

Expected layout under `$CKG_DATA_ROOT` and `$CKG_EXTERNAL_DIR`:

```text
$CKG_DATA_ROOT/
├── go/
│   ├── go-plus-2022-05-16.json             # Pre-June-2022 GO-Plus (primary Replogle screens)
│   ├── go-basic-2022-05-16.json            # Pre-June-2022 asserted go-basic (ablation)
│   ├── go-plus-2023-11-15-elk.json         # Pre-2024 GO-Plus (Nadig & Orion screens)
│   ├── go-basic-2023-11-15.json            # Pre-2024 asserted go-basic (ablation)
│   └── go-plus-2025-10-10-elk.json         # Legacy sensitivity snapshot
```
├── complexes/
│   ├── goa_human.gaf.gz                    # Human Gene Ontology Annotations (GAF 2.2)
│   └── complexportal_9606.tsv              # EBI Complex Portal human complexes (9606.tsv)
├── gears_pert_data/
│   ├── replogle_k562_essential/pseudobulk.npz
│   ├── replogle_rpe1_essential/pseudobulk.npz
│   └── splits/replogle_{k562,rpe1}_essential_seed{1,2}.json
├── nadig/
│   ├── hepg2/{pseudobulk.npz,contract.json}
│   └── jurkat/{pseudobulk.npz,contract.json}
├── perturbseq/
│   └── K562_gwps_raw_bulk_01.h5ad          # Replogle K562 genome-wide Perturb-seq pseudobulk
└── orion/preprocessed/
    └── {meta.json,ctrl_means.npy,ctx_ids.npy,pert_ids.npy,delta_p.npy}

$CKG_EXTERNAL_DIR/
├── TxPert/                                 # https://github.com/valence-labs/TxPert (pinned in INPUT_MANIFEST.sha256)
├── presage_cache/cache/                    # Zenodo record 15587986 (40 PRESAGE gene embeddings)
├── PertAdapt/                              # https://github.com/BaiDing1234/PertAdapt (pinned in INPUT_MANIFEST.sha256)
└── hf_cache/GB.Cell-3M/                    # HuggingFace genbio-ai/GB.Cell-3M
```

---

## 2. Public Data Sources, Versions, and Exact Reconstruction

Exact SHA256 digests of every input file and pinned upstream repository commits are recorded in [`docs/INPUT_MANIFEST.sha256`](INPUT_MANIFEST.sha256), and all eight split definitions (`replogle_{k562,rpe1}_essential_seed{1,2}.json`, `nadig_{hepg2,jurkat}_contract.json`, `orion_hek293t_5fold.json`, `orion_hct116_5fold.json`) are bundled under [`manifests/splits/`](../manifests/splits/).

1. **GO-Plus and asserted `go-basic` OWL/JSON releases:**
   - Official Gene Ontology releases: `https://release.geneontology.org/2022-05-16/ontology/extensions/go-plus.json` (`go-plus-2022-05-16.json`, pre-June-2022 Replogle primary), `https://release.geneontology.org/2022-05-16/ontology/go-basic.json`, `https://release.geneontology.org/2023-11-15/ontology/extensions/go-plus.owl` (classified with ELK via ROBOT), `https://release.geneontology.org/2023-11-15/ontology/go-basic.json`, and `https://release.geneontology.org/2025-10-10/ontology/extensions/go-plus.owl` (legacy sensitivity).
   - **Asserted-only `go-basic` ablation:** Loads `go-basic-{2022-05-16,2023-11-15}.json` with `include_ldefs=False`, removing all ELK cross-ontology logical definitions and bridge projections.
2. **Human GAF (`goa_human.gaf.gz`):**
   - Official Gene Ontology release archive: `https://release.geneontology.org/2026-03-01/annotations/goa_human.gaf.gz` (generated `2026-03-04`, SHA256 pinned in `INPUT_MANIFEST.sha256`). `NOT` qualifiers and `ND` evidence codes are excluded.
   - **Temporal restriction:** All primary Replogle ontology and Tier-MKL evaluations (Tables 1--3) use pre-June-2022 `go-plus-2022-05-16.json` and GAF rows dated `<= 20220531`. Nadig HepG2/Jurkat (May 2024 preprint) and X-Atlas/Orion HEK293T/HCT116 (2025) use pre-2024 `go-plus-2023-11-15-elk.json` and GAF rows dated `<= 20231231`.
3. **Human Complex Portal (`9606.tsv`):**
   - EBI Complex Portal human TSV (`https://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/9606.tsv`, pinned snapshot of 2,229 human complexes, SHA256 in `INPUT_MANIFEST.sha256`; direct PMID search confirmed zero Replogle `35688146` and zero Nadig `40259084` citations).
4. **Replogle et al. (2022) Perturb-seq (`doi:10.1016/j.cell.2022.05.013`):**
   - **K562 essential and RPE1 essential:** Reconstruct `pseudobulk.npz` from GEARS Harvard Dataverse (`https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/CEEZHC`, `perturb_processed.h5ad`) via:
     ```bash
     uv run python scripts/prepare_pseudobulk.py --mode gears --h5ad perturb_processed.h5ad --out $CKG_DATA_ROOT/gears_pert_data/replogle_k562_essential/pseudobulk.npz
     ```
     Copy split JSONs from `manifests/splits/replogle_*_seed{1,2}.json` to `$CKG_DATA_ROOT/gears_pert_data/splits/`.
   - **Genome-wide K562 Perturb-seq (`K562_gwps_raw_bulk_01.h5ad`):** Replogle et al. Figshare record `20029387` (`https://figshare.com/articles/dataset/20029387`, SHA256 pinned in `INPUT_MANIFEST.sha256`; strong perturbations filtered by energy-test $p < 0.01$ and $\ge 50$ cells, yielding $n=3{,}646$ genes).
5. **Nadig et al. (2025) Perturb-seq (`doi:10.1038/s41588-025-02169-3`, GEO `GSE264667`):**
   - Reconstruct HepG2 and Jurkat `pseudobulk.npz` from GEO `GSE264667` cell-level `.h5ad` files (`log1p(10000 * count / obs.UMI_count)`, averaged per designed target gene) via:
     ```bash
     uv run python scripts/prepare_pseudobulk.py --mode nadig --h5ad hepg2_raw.h5ad --out $CKG_DATA_ROOT/nadig/hepg2/pseudobulk.npz
     ```
     Copy `manifests/splits/nadig_{hepg2,jurkat}_contract.json` to `$CKG_DATA_ROOT/nadig/{hepg2,jurkat}/contract.json`.
6. **X-Atlas/Orion HEK293T and HCT116 (Huang et al., 2025, `doi:10.1101/2025.06.11.659105`; Verma et al., 2026):**
   - Preprocessed arrays (`meta.json`, `ctrl_means.npy`, `ctx_ids.npy`, `pert_ids.npy`, `delta_p.npy`) from HuggingFace `https://huggingface.co/datasets/arcinstitute/PIE_x_atlas_orion` (`preprocessed/`), SHA256 digests verified automatically by `scripts/run_orion_prospective.py` and `scripts/run_hct116_prospective.py`.
   - **Upstream PIE knockdown selection rule (`ArcInstitute/pie` `configs/process.yaml`, `knockdown.py`, ported from `cell-load 0.10.4`):** mean residual target expression `< 0.30` of non-targeting control, per-cell residual `< 0.50`, `>= 30` surviving cells, `>= 5.0` CPM. No further outcome filtering is applied by our runners.
7. **KOLF2.1J human hiPSC Perturb-seq atlas (Nourreddine et al., *Nature Biotechnology* 2026, `doi:10.1038/s41587-026-03199-w`):**
   - `KOLF_Strong_Perturbations.h5ad` from Figshare+ (`https://doi.org/10.25452/figshare.plus.27261219.v1`, CC BY 4.0, verified MD5 `28bcfff0679e7c6c35bdd584f3626362`; `232,438` cells, `38,606` genes, `35,424` NTCs, `1,642` targets $\ge 30$ cells across 3 batches). Preprocessed and scored via `scripts/run_kolf_prospective.py` under pre-2024 GO-Plus/GAF (all 16 Slurm logs archived in `docs/kolf_run_logs/`).
8. **Published Neural and Multi-Source Resources:**
   - **Official `ArcInstitute/PIE` (`arc-pie`, Verma et al., 2026):** Pinned `PIE_replogle_nadig_essential@d4b7b6bb` and `PIE_sources@fb624a51` retrained from scratch on matched single-screen splits across 3 seeds (`42–44`, 2,000 steps) plus a 4,000-step convergence check (`seed=42`, `constant_steps=3200`) and supplemented with native `pie eval` runs of the official released `PIE_replogle_wdataset` and `PIE_replogle_xdataset` checkpoints (`scripts/eval_pie_comprehensive.py`, split manifests `manifests/splits/pie_single_screen/`, Hydra configs `docs/pie_run_configs/`).
   - **Official `Genentech/PRESAGE`:** Official 40 gene-embedding bundle on Zenodo (`https://zenodo.org/records/15587986`, repo `https://github.com/Genentech/PRESAGE` commit `2c7b231c`), validated directly via unmodified `train_presage.py` (`scripts/run_official_presage_parity.py`, parameterized via `PRESAGE_REPO` / `--work-dir`) and compared against kernels trained on the identical 85% `train-only` rows (623 K562 / 880 RPE1) via `scripts/eval_presage_parity_trainonly.py`.
   - **Closed-form Zo-1 single-screen arm & STRING v12:** Because `https://huggingface.co/zolabs/zo1` is gated (`gated: auto`, returning HTTP 401 anonymously), `scripts/run_zo1_single_screen.py` implements Equations (7)–(9) of Brilli & Georgila (arXiv:2612.04139v2) directly on public STRING v12 detailed links (`https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz` and `https://stringdb-downloads.org/download/protein.links.detailed.v12.0/9606.protein.links.detailed.v12.0.txt.gz`, SHA256 pinned in `INPUT_MANIFEST.sha256`), using strictly the `experimental` + `database` channels ($\ge 0.7$, top $m=32$).
   - **TxPert & STRING v11.5:** `https://github.com/valence-labs/TxPert` (commit `08d82eea`, `go_top_50.csv` and `data/graphs/string/v11.5.parquet`, SHA256 pinned in `INPUT_MANIFEST.sha256`).
   - **PertAdapt & GB.Cell-3M:** `https://github.com/BaiDing1234/PertAdapt` (commit `63882d60`) and HuggingFace `https://huggingface.co/genbio-ai/GB.Cell-3M`.
   - **Archived GEARS & scGPT predictions:** Precomputed split-aligned pseudobulk prediction matrices from Ahlmann-Eltze et al. `run_gears.py` (`gears==0.1.2`, 20 epochs) and `run_scgpt.py` on Replogle K562 and RPE1 essential seeds 1 and 2, evaluated via `scripts/eval_frozen_gears_scgpt.py` and diagnosed for mean-shift bias via `scripts/diagnose_gears_rpe1.py`. Their per-perturbation metric arrays are included in the public GitHub Release asset.

---

## 3. Clean-Clone Table, Figure & Prediction Audit (Using Release `v1.7.0` Archives)

Per-perturbation metric archives (`per_pert_metrics_v1.7.0.tar.gz`), full KOLF2.1J float16 predictions (`kolf_prospective_hipsc_predictions.npz`, 50 MB), full HCT116 float16 predictions (`orion_prospective_hct116_predictions.npz`, 515 MB), and full 8-screen float16 `OWL-RO`/`DM-OrthMKL` predictions with target and readout gene IDs (`owl_dmorth_predictions_v1.7.0.tar`, pre-June-2022 Replogle and pre-2024 Nadig/Orion) are published as GitHub Release assets alongside tag `v1.7.0` so any clean clone can independently verify every table, figure, standalone ~4-minute HCT116 endpoint/parallel-axis/per-complex audit, and prediction rescore without retraining GPU models:

```bash
# 1. Download and extract per-perturbation metric archives from GitHub Release v1.7.0
curl -L -o per_pert_metrics_v1.7.0.tar.gz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.7.0/per_pert_metrics_v1.7.0.tar.gz
tar -xzf per_pert_metrics_v1.7.0.tar.gz -C results/confirmatory/

# 2. Recompile all statistics, component-clustered intervals, LaTeX tables, and vector PDF figures
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py

# 3. Standalone clean-clone HCT116 prediction, parallel-axis, and per-complex audit (515 MB; ~4 min)
curl -L -o results/confirmatory/orion_prospective_hct116_predictions.npz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.7.0/orion_prospective_hct116_predictions.npz
uv run python scripts/run_endpoint_audit.py --hct116-only

# 4. Pre-registered KOLF2.1J hiPSC float16 predictions (50 MB) & 8-screen exploratory OWL-RO / DM-OrthMKL archive
curl -L -o results/confirmatory/kolf_prospective_hipsc_predictions.npz \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.7.0/kolf_prospective_hipsc_predictions.npz
curl -L -o owl_dmorth_predictions_v1.7.0.tar \
  https://github.com/bio-ontology-research-group/ckg-perturb/releases/download/v1.7.0/owl_dmorth_predictions_v1.7.0.tar
tar -xf owl_dmorth_predictions_v1.7.0.tar -C results/confirmatory/
```

Remaining legacy raw prediction arrays (~1.4 GB) will be archived on Zenodo prior to camera-ready release.

---

## 4. Verification Suite

```bash
# Offline unit and invariant tests (no external downloads required)
uv run --extra dev pytest -v

# Biological toy verification (RPL5/RPL11/BOP1/NMD3/LSG1 bridges, TORC1 polarity, 4 planted-error tests)
uv run python scripts/toy_verify.py

# Verify every cited GO/RO/BFO/ChEBI ID and axiom count against pinned GO-Plus JSON releases
uv run python scripts/verify_ontology_ids.py
```

---

## 5. Full End-to-End Benchmark Execution

### 5.1 Standalone CKG-Pert, Controlled Ablations, STRING & Cross-Screen Fusion (CPU)

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
uv run python scripts/run_confirmatory_ckg.py \
    --datasets replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood \
    --out-dir results/confirmatory
```

### 5.2 Supplementary Controls: 2-Block Complex|GO, Wide Grid, SVD-128, GenePert, K35 KRR, Pre-2022 GAF (CPU)

```bash
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
uv run python scripts/run_supplementary_controls.py
```

### 5.3 Exploratory Matched PRESAGE F40 Fusion & Source-Reweighting Controls (CPU)

```bash
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
uv run python scripts/run_fusion_controls.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_presage_reweight_controls.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
```

### 5.4 Prospective Single-Shot X-Atlas/Orion Holdouts, Unified IDF Core, Endpoint Audit, and `OWL-RO` / `DM-OrthMKL` (CPU)

```bash
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
uv run python scripts/run_orion_prospective.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_hct116_prospective.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_idf_core_models.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood orion_hek293t orion_hct116; do
    uv run python scripts/run_owl_dmorth_confirmatory.py --dataset "$ds" --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
done
uv run python scripts/run_zo1_single_screen.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
uv run python scripts/run_endpoint_audit.py --orion-dir "$CKG_DATA_ROOT/orion/preprocessed"
```

### 5.5 Frozen GEARS and scGPT Baselines (CPU)

```bash
uv run python scripts/eval_frozen_gears_scgpt.py \
    --frozen-dir "$CKG_FROZEN_PRED_DIR" \
    --out-dir results/confirmatory
```

### 5.6 Local Pseudobulk Neural Plug-ins: PRESAGE, TxPert, PertAdapt (GPU Recommended)

Note: these scripts execute local pseudobulk adaptations on the shared benchmark splits (for example, Exphormer-MG TxPert without its single-cell basal-state encoder) rather than official single-cell checkpoints.

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    uv run --extra neural python scripts/confirmatory_presage.py --dataset "$ds" --mode krr --out-dir results/confirmatory
    uv run --extra neural python scripts/confirmatory_presage.py --dataset "$ds" --mode nn --device cuda --seeds 0 1 2 --out-dir results/confirmatory
    uv run --extra neural python scripts/confirmatory_txpert.py --dataset "$ds" --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat; do
    uv run --extra neural python scripts/confirmatory_pertadapt.py --dataset "$ds" --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
```

---

## 6. Statistical Compilation, Diagnostics, Tables, and Figures

Once the per-perturbation NPZ and JSON files are present in `results/confirmatory/`:

```bash
uv run python scripts/diagnose_goplus_bridges.py
uv run python scripts/compile_confirmatory_results.py
uv run python scripts/make_ismb_figures.py
```

By default in a standalone clone, generated LaTeX macros/tables and vector PDF figures are written to `results/paper_exports/` (override with `CKG_PAPER_DIR`).
