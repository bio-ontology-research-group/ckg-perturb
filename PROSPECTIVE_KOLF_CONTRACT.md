# Pre-Registered Prospective Holdout Contract: KOLF2.1J hiPSC Perturb-seq (`v1.7.0-pre-kolf`)

**Status:** Frozen and committed **before downloading or inspecting any file** from the KOLF2.1J Perturbation Cell Atlas.  
**Freeze date:** 2026-12-15  
**Target tag:** `v1.7.0-pre-kolf`  
**Runner:** `scripts/run_kolf_prospective.py`

## 1. Unseen Holdout Screen & Temporal Isolation
- **Screen:** `KOLF_Strong_Perturbations.h5ad` from the *KOLF2.1J Perturbation Cell Atlas* (Doctor, Nourreddine, Mali, *Nature Biotechnology* 2026; bioRxiv `10.1101/2024.11.03.621734`; Figshare+ DOI `10.25452/figshare.plus.27261219.v1`; CC BY 4.0; published MD5 `28bcfff0679e7c6c35bdd584f3626362`).
- **Pre-publication knowledge snapshots:**
  - Gene Ontology: `go-plus-2023-11-15-elk.json` (and asserted `go-basic-2023-11-15.json`) + `goa_human.gaf.gz` restricted to annotations `<= 2023-12-31` (predating both the Nov 2024 preprint and May 2026 publication).
  - Protein interactions & multi-source embeddings: pinned `STRING v12.0` (2023, `experimental`+`database` $\ge 0.7$, top $m=32$), pinned EBI Complex Portal `9606.tsv`, and `PRESAGE` Zenodo record 15587986 (40 sources, May 2025).

## 2. Deterministic Preprocessing & Cross-Validation
- Read counts from `layers["counts"]` (fallback `X`), apply per-cell `CP10K + log1p` if raw/unlogged (`max > 50` or integer dtype).
- Non-targeting controls (NTC): `obs["perturbed"] == "False"` (fallback `obs["gene_target"] == "NTC"`).
- Retain single-gene targets (`obs["gene_target"]` excluding NTC, missing, or multi-guide `|`) with **$\ge 30$ cells**.
- Select the **top 1,000 control-expressed readout genes** by global NTC mean expression.
- Compute batch-aware control-subtracted pseudobulk shifts ($\Delta_g = \sum_b w_{g,b}(\bar{x}_{g,b} - \bar{x}_{\mathrm{NTC},b})$, fallback global NTC if `< 10` NTC cells in batch or no `batch` column).
- Deterministic 5-fold CV over sorted target genes (`seed = 20261215`), 3-fold strided inner CV (`seed = 20261215 + fold_i`), full-graph Complex Portal connected-component cluster inference (`5,000` asymmetric bootstrap draws, `10,000` two-sided sign-flip permutations).

## 3. Primary Endpoint & Five-Contrast Confirmatory Family
- **Primary endpoint:** Mean-orthogonalized residual correlation $r_{\mathrm{sys}}^{\perp}$ (with uniform training-median on-target shift `+shift`).
- **Multiplicity control:** Holm–Bonferroni across the 5 primary contrasts at $\alpha = 0.05$ (two-sided).

| ID | Model A | Model B | Endpoint | Question |
| :--- | :--- | :--- | :---: | :--- |
| **K1** | `OWL-RO (MSE)` | `Rand 5-blk (MSE)` | $r_{\mathrm{sys}}^{\perp}$ | Semantic ontology partitioning beats block-size-matched random partitioning |
| **K2** | `OWL-RO (MSE)` | `OWL-RO Eq-norm (MSE)` | $r_{\mathrm{sys}}^{\perp}$ | Inner-CV MKL block weighting beats equal block weights |
| **K3** | `Tier-MKL + OWL-Orth` | `PRESAGE F40 Tier-MKL` | $r_{\mathrm{sys}}^{\perp}$ | Adding complex blocks + `DM-OrthMKL` improves multi-source `Tier-MKL` |
| **K4** | `Tier-MKL + OWL-Orth` | `Tier-MKL + OWL-RO (MSE)` | $r_{\mathrm{sys}}^{\perp}$ | Multi-source `DM-OrthMKL` improves over MSE-selected multi-source MKL |
| **K5** | `Tier-MKL + OWL-Orth` | `STRING v12 KRR` | $r_{\mathrm{sys}}^{\perp}$ | Multi-source `Tier-MKL + OWL-Orth` beats plain `STRING v12 KRR` |

## 4. Secondary Diagnostics (Reported Completely Regardless of Sign)
- **KS1–KS6:** `OWL-RO` vs `Untyped GO KRR` (`KS1`), `OWL-RO` vs asserted `go-basic` (`KS2`), standalone `OWL-Orth` vs `OWL-RO` (`KS3`, including retrieval and top-20 MSE), standalone `OWL-RO` vs `STRING v12 KRR` (`KS4`), `Tier-MKL + OWL-Orth` vs unweighted `PRESAGE F40` (`KS5`), and `Tier-MKL + OWL-Orth` vs reimplemented `Zo-1` (`KS6`).
- **20-seed `Rand 5-blk` distribution** (`seeds 20261213..20261232`) across $r_{\mathrm{sys}}^{\perp}$, tie-corrected retrieval, and top-20 MSE.
- **Off-target-masked $r_{\mathrm{sys}}^{\perp}$** for every evaluated model, `Train mean + shift` on-target floor, `No-change` null audit, and per-complex recovery ($\ge 5$ tested subunits).

## 5. Reporting Rule
All five primary contrasts (`K1`–`K5`), all secondary contrasts (`KS1`–`KS6`), and all negative or null outcomes are reported verbatim from a single execution of `scripts/run_kolf_prospective.py`, with no post-outcome retuning of models, hyperparameters, or splits.
