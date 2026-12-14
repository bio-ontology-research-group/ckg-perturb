"""Centralized path configuration for CKG-Pert.

All data, ontology, external repository, and output directories are resolved
from environment variables with sensible repository-relative defaults, avoiding
any machine-specific hardcoded paths.

Environment variables
---------------------
CKG_DATA_ROOT
    Root directory containing ontology files, GAF, Complex Portal, and
    Perturb-seq screens (default: ``<repo>/data``, falling back to a sibling
    ``../data`` directory if present).
CKG_EXTERNAL_DIR
    Root directory containing optional external baseline repositories and
    caches (TxPert, PRESAGE Zenodo embeddings, PertAdapt, GB.Cell-3M weights;
    default: ``<repo>/external``).
CKG_RESULTS_DIR
    Root directory for benchmark outputs (default: ``<repo>/results``).
CKG_PAPER_DIR
    Optional directory for exporting LaTeX macros, tables, and vector PDF
    figures (default: ``<repo>/results/paper_exports`` unless a sibling
    ``../paper/ckg`` directory exists).

Per-resource overrides are also supported: ``CKG_GO_PLUS_2025``,
``CKG_GO_PLUS_2023``, ``CKG_GO_PLUS_2022``, ``CKG_GAF``, ``CKG_COMPLEX_PORTAL``, ``CKG_OMNIPATH``,
``CKG_GEARS_DIR``, ``CKG_PERTURBSEQ_DIR``, ``CKG_NADIG_DIR``,
``CKG_STRING_PARQUET``, ``CKG_TXPERT_REPO``, ``CKG_PRESAGE_CACHE``,
``CKG_PERTADAPT_ROOT``, ``CKG_HF_GBCELL_DIR``, and ``CKG_FROZEN_PRED_DIR``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


def _first_existing(candidates: Sequence[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def _env_or(var: str, candidates: Sequence[Path]) -> Path:
    val = os.environ.get(var)
    if val:
        return Path(val).expanduser()
    return _first_existing(candidates)


@dataclass(frozen=True)
class CKGPaths:
    """Resolved filesystem paths for ontologies, Perturb-seq screens, and baselines."""

    repo_root: Path
    data_root: Path
    external_dir: Path
    results_dir: Path
    go_plus_2025: Path
    go_plus_2023: Path
    go_plus_2022: Path
    gaf: Path
    complex_portal: Path
    omnipath: Path
    gears_dir: Path
    perturbseq_dir: Path
    nadig_dir: Path
    string_parquet: Path
    txpert_repo: Path
    presage_cache: Path
    pertadapt_root: Path
    hf_gbcell_dir: Path
    frozen_pred_dir: Path
    paper_ckg_dir: Path


def get_paths() -> CKGPaths:
    """Resolve all CKG-Pert paths from environment variables and relative defaults."""
    parent = REPO_ROOT.parent
    data_root = _env_or(
        "CKG_DATA_ROOT",
        [REPO_ROOT / "data", parent / "data"],
    )
    external_dir = _env_or(
        "CKG_EXTERNAL_DIR",
        [REPO_ROOT / "external", REPO_ROOT / "repos", parent / "literature/ismb_2027_perturb/repos"],
    )
    results_dir = _env_or("CKG_RESULTS_DIR", [REPO_ROOT / "results"])

    go_plus_2025 = _env_or(
        "CKG_GO_PLUS_2025",
        [data_root / "go/go-plus-2025-10-10-elk.json"],
    )
    go_plus_2023 = _env_or(
        "CKG_GO_PLUS_2023",
        [data_root / "go/go-plus-2023-11-15-elk.json"],
    )
    go_plus_2022 = _env_or(
        "CKG_GO_PLUS_2022",
        [data_root / "go/go-plus-2022-05-16.json"],
    )
    gaf = _env_or(
        "CKG_GAF",
        [
            data_root / "complexes/goa_human.gaf.gz",
            data_root / "go/goa_human.gaf.gz",
            parent / "implementation/go_perturb/data/goa_human.gaf.gz",
        ],
    )
    complex_portal = _env_or(
        "CKG_COMPLEX_PORTAL",
        [
            data_root / "complexes/complexportal_9606.tsv",
            data_root / "complexes/9606.tsv",
        ],
    )
    omnipath = _env_or(
        "CKG_OMNIPATH",
        [
            data_root / "omnipath/omnipath_interactions.tsv",
            data_root / "omnipath_20261027/omnipath_interactions.tsv",
        ],
    )
    gears_dir = _env_or("CKG_GEARS_DIR", [data_root / "gears_pert_data"])
    perturbseq_dir = _env_or("CKG_PERTURBSEQ_DIR", [data_root / "perturbseq"])
    nadig_dir = _env_or(
        "CKG_NADIG_DIR",
        [
            data_root / "nadig",
            parent / "src/nmi_applications/goal_20261027/perturbseq/part2_external/inputs/external_profiles",
        ],
    )
    txpert_repo = _env_or("CKG_TXPERT_REPO", [external_dir / "TxPert"])
    string_parquet = _env_or(
        "CKG_STRING_PARQUET",
        [
            txpert_repo / "data/graphs/string/v11.5.parquet",
            data_root / "string/v11.5.parquet",
        ],
    )
    presage_cache = _env_or(
        "CKG_PRESAGE_CACHE",
        [
            external_dir / "presage_cache/cache",
            data_root / "presage_cache/cache",
        ],
    )
    pertadapt_root = _env_or(
        "CKG_PERTADAPT_ROOT",
        [external_dir / "PertAdapt/AIDOCell/PertAdapter"],
    )
    hf_gbcell_dir = _env_or(
        "CKG_HF_GBCELL_DIR",
        [external_dir / "hf_cache/GB.Cell-3M", data_root / "hf_cache/GB.Cell-3M"],
    )
    frozen_pred_dir = _env_or(
        "CKG_FROZEN_PRED_DIR",
        [data_root / "frozen_predictions", external_dir / "frozen_predictions"],
    )
    paper_ckg_dir = _env_or(
        "CKG_PAPER_DIR",
        [parent / "paper/ckg", results_dir / "paper_exports"],
    )

    return CKGPaths(
        repo_root=REPO_ROOT,
        data_root=data_root,
        external_dir=external_dir,
        results_dir=results_dir,
        go_plus_2025=go_plus_2025,
        go_plus_2023=go_plus_2023,
        go_plus_2022=go_plus_2022,
        gaf=gaf,
        complex_portal=complex_portal,
        omnipath=omnipath,
        gears_dir=gears_dir,
        perturbseq_dir=perturbseq_dir,
        nadig_dir=nadig_dir,
        string_parquet=string_parquet,
        txpert_repo=txpert_repo,
        presage_cache=presage_cache,
        pertadapt_root=pertadapt_root,
        hf_gbcell_dir=hf_gbcell_dir,
        frozen_pred_dir=frozen_pred_dir,
        paper_ckg_dir=paper_ckg_dir,
    )
