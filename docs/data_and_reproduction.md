# Data Acquisition and Confirmatory Reproduction Guide

All confirmatory experiments follow [`CONFIRMATORY_CONTRACT.json`](../CONFIRMATORY_CONTRACT.json). Verify its integrity before running reproductions:

```bash
sha256sum -c CONFIRMATORY_CONTRACT.sha256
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

Per-resource overrides (`CKG_GO_PLUS_2025`, `CKG_GO_PLUS_2023`, `CKG_GAF`, `CKG_COMPLEX_PORTAL`, `CKG_OMNIPATH`, `CKG_GEARS_DIR`, `CKG_PERTURBSEQ_DIR`, `CKG_NADIG_DIR`, `CKG_STRING_PARQUET`, `CKG_TXPERT_REPO`, `CKG_PRESAGE_CACHE`, `CKG_PERTADAPT_ROOT`, `CKG_HF_GBCELL_DIR`, `CKG_FROZEN_PRED_DIR`) are also supported.

Expected layout under `$CKG_DATA_ROOT` and `$CKG_EXTERNAL_DIR`:

```text
$CKG_DATA_ROOT/
├── go/
│   ├── go-plus-2025-10-10-elk.json         # ELK-classified GO-Plus (Replogle screens)
│   └── go-plus-2023-11-15-elk.json         # Pre-May-2024 GO-Plus (Nadig screens)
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
└── perturbseq/
    └── K562_gwps_raw_bulk_01.h5ad          # Replogle K562 genome-wide Perturb-seq pseudobulk

$CKG_EXTERNAL_DIR/
├── TxPert/                                 # https://github.com/valence-labs/TxPert (contains v11.5.parquet & go_top_50.csv)
├── presage_cache/cache/                    # Zenodo record 15587986 (40 PRESAGE gene embeddings)
├── PertAdapt/                              # https://github.com/BaiDing1234/PertAdapt
└── hf_cache/GB.Cell-3M/                    # HuggingFace genbio-ai/GB.Cell-3M
```

---

## 2. Public Data Sources and Versions

1. **GO-Plus OWL releases (ELK-classified JSON):**
   - Official Gene Ontology archive: `https://release.geneontology.org/2025-10-10/ontology/extensions/go-plus.json` (classified with ELK) and `https://release.geneontology.org/2023-11-15/ontology/extensions/go-plus.json`.
   - Temporal anti-leakage rule: Nadig HepG2 and Jurkat (released May 2024, published *Nature Genetics* 2025) strictly use `go-plus-2023-11-15` and human GAF filtered to `date <= 20231231`.
2. **Human GAF (`goa_human.gaf.gz`):** Gene Ontology Annotation database (`https://current.geneontology.org/annotations/goa_human.gaf.gz`). `NOT` qualifiers and `ND` evidence codes are excluded.
3. **Human Complex Portal (`9606.tsv`):** EBI Complex Portal (`https://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/9606.tsv`, 2,229 curated human complexes).
4. **Replogle et al. (2022) Perturb-seq:**
   - K562 essential and RPE1 essential GEARS splits (seeds 1 and 2) matching Ahlmann-Eltze et al. (2025) and GEARS (`https://doi.org/10.1016/j.cell.2022.05.013`).
   - Genome-wide K562 Perturb-seq pseudobulk (`K562_gwps_raw_bulk_01.h5ad`, Figshare record from Replogle et al. 2022; strong perturbations filtered by energy-test $p < 0.01$ and $\ge 50$ cells, yielding $n=3{,}646$ genes).
5. **Nadig et al. (2025) Perturb-seq:** HepG2 and Jurkat screens from GEO `GSE264667` (`https://doi.org/10.1038/s41588-025-02169-3`).
6. **Published Neural Baseline Resources:**
   - **TxPert & STRING v11.5:** `https://github.com/valence-labs/TxPert` (`go_top_50.csv` and `data/graphs/string/v11.5.parquet`).
   - **PRESAGE:** Official 40 gene-embedding bundle on Zenodo (`https://zenodo.org/records/15587986`).
   - **PertAdapt & GB.Cell-3M:** `https://github.com/BaiDing1234/PertAdapt` and open HuggingFace model `genbio-ai/GB.Cell-3M` (`https://huggingface.co/genbio-ai/GB.Cell-3M`).

---

## 3. Verification Suite

```bash
# Offline unit and invariant tests (no external downloads required)
uv run --extra dev pytest -v

# Biological toy verification (RPL5/RPL11/BOP1/NMD3/LSG1 bridges, TORC1 polarity, 4 planted-error tests)
uv run python scripts/toy_verify.py

# Verify every cited GO/RO/BFO/ChEBI ID and axiom count against pinned GO-Plus JSON releases
uv run python scripts/verify_ontology_ids.py
```

---

## 4. Reproducing All 27 Confirmatory Benchmark Runs

### 4.1 Standalone CKG-Pert, 14 Controlled Ablations, STRING & Cross-Screen Fusion (CPU)

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps replogle_k562_gwps_cpx_ood; do
    OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
    uv run python scripts/run_confirmatory_ckg.py \
        --dataset "$ds" \
        --out-dir results/confirmatory
done
```

### 4.2 Frozen GEARS and scGPT Baselines (CPU)

```bash
uv run python scripts/eval_frozen_gears_scgpt.py \
    --frozen-dir "$CKG_FROZEN_PRED_DIR" \
    --out-dir results/confirmatory
```

### 4.3 PRESAGE (KRR & PyTorch Attention-Pooling NN) + CKG Plug-in (GPU Recommended for NN)

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    uv run --extra neural python scripts/confirmatory_presage.py \
        --dataset "$ds" --mode krr --out-dir results/confirmatory
    uv run --extra neural python scripts/confirmatory_presage.py \
        --dataset "$ds" --mode nn --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
```

### 4.4 TxPert (Unmodified Exphormer-MG) + CKG Multi-Graph Plug-in (GPU)

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat replogle_k562_gwps; do
    uv run --extra neural python scripts/confirmatory_txpert.py \
        --dataset "$ds" --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
```

### 4.5 PertAdapt (`genbio-ai/GB.Cell-3M`) + CKG Plug-in (GPU)

```bash
for ds in replogle_k562_essential replogle_rpe1_essential nadig_hepg2 nadig_jurkat; do
    uv run --extra neural python scripts/confirmatory_pertadapt.py \
        --dataset "$ds" --device cuda --seeds 0 1 2 --out-dir results/confirmatory
done
```

---

## 5. Statistical Compilation, Diagnostics, Tables, and Figures

Once the confirmatory NPZ/JSON files are present in `results/confirmatory/`:

```bash
# Compute MKL weight shares and bridged & noCPX GO-Plus bridge diagnostics
uv run python scripts/diagnose_goplus_bridges.py

# Assert strict 1-to-1 gene/fold/stratum alignment, run 5,000-draw paired gene-cluster
# bootstraps & 10,000-perm Holm-Bonferroni sign-flip tests, and emit LaTeX tables/macros
uv run python scripts/compile_confirmatory_results.py

# Generate all four publication-ready vector PDF figures
uv run python scripts/make_ismb_figures.py
```

By default in a standalone clone, generated LaTeX macros/tables and vector PDF figures are written to `results/paper_exports/` (override with `CKG_PAPER_DIR`).
