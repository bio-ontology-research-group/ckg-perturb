"""Self-contained offline unit and invariant tests for CKG-Pert.

Runs without requiring multi-gigabyte Perturb-seq or GO-Plus downloads by
constructing minimal synthetic GO-Plus OWL JSON, GAF, Complex Portal, and
perturbation datasets alongside verifying the frozen confirmatory contract hash.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ckg_perturb import (
    CKG_V1_BLOCKS,
    GO_OBO_V1_BLOCKS,
    OntologyCKG,
    REPO_ROOT,
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_kernels,
    curveball_shuffle_features,
    evaluate_predictions,
    get_paths,
    holm_bonferroni,
    idf_cosine_kernel,
    krr_fit_predict,
    optimize_mkl_mse,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    residual_agreement_weights,
    select_single_alpha_mse,
    summarize_metrics,
    version_invariant_kernel_loo,
)


def _write_synthetic_ontology(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create minimal ELK-classified GO-Plus JSON, GAF, and Complex Portal fixtures."""
    go_json = {
        "graphs": [
            {
                "nodes": [
                    {"id": "http://purl.obolibrary.org/obo/GO_0000027", "lbl": "ribosomal large subunit assembly", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "biological_process"}]}},
                    {"id": "http://purl.obolibrary.org/obo/GO_0000055", "lbl": "ribosomal large subunit export from nucleus", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "biological_process"}]}},
                    {"id": "http://purl.obolibrary.org/obo/GO_0015934", "lbl": "large ribosomal subunit", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "cellular_component"}]}},
                    {"id": "http://purl.obolibrary.org/obo/GO_0044391", "lbl": "ribosomal subunit", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "cellular_component"}]}},
                    {"id": "http://purl.obolibrary.org/obo/GO_0005840", "lbl": "ribosome", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "cellular_component"}]}},
                    {"id": "http://purl.obolibrary.org/obo/GO_0038202", "lbl": "TORC1 signaling", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "biological_process"}]}},
                    {"id": "http://purl.obolibrary.org/obo/GO_0032007", "lbl": "negative regulation of TOR signaling", "meta": {"basicPropertyValues": [{"pred": "http://www.geneontology.org/formats/oboInOwl#hasOBONamespace", "val": "biological_process"}]}},
                    {"id": "http://purl.obolibrary.org/obo/CHEBI_33697", "lbl": "ribonucleic acid"},
                ],
                "edges": [
                    {"sub": "http://purl.obolibrary.org/obo/GO_0015934", "pred": "is_a", "obj": "http://purl.obolibrary.org/obo/GO_0044391"},
                    {"sub": "http://purl.obolibrary.org/obo/GO_0015934", "pred": "http://purl.obolibrary.org/obo/BFO_0000050", "obj": "http://purl.obolibrary.org/obo/GO_0005840"},
                    {"sub": "http://purl.obolibrary.org/obo/GO_0032007", "pred": "http://purl.obolibrary.org/obo/RO_0002212", "obj": "http://purl.obolibrary.org/obo/GO_0038202"},
                ],
                "logicalDefinitionAxioms": [
                    {
                        "definedClassId": "http://purl.obolibrary.org/obo/GO_0000027",
                        "genusIds": ["http://purl.obolibrary.org/obo/GO_0022607"],
                        "restrictions": [
                            {"propertyId": "http://purl.obolibrary.org/obo/RO_0002588", "fillerId": "http://purl.obolibrary.org/obo/GO_0015934"},
                            {"propertyId": "http://purl.obolibrary.org/obo/RO_0004009", "fillerId": "http://purl.obolibrary.org/obo/CHEBI_33697"},
                        ],
                    },
                    {
                        "definedClassId": "http://purl.obolibrary.org/obo/GO_0000055",
                        "genusIds": ["http://purl.obolibrary.org/obo/GO_0051168"],
                        "restrictions": [
                            {"propertyId": "http://purl.obolibrary.org/obo/RO_0004009", "fillerId": "http://purl.obolibrary.org/obo/GO_0015934"},
                        ],
                    },
                ],
            }
        ]
    }
    go_path = tmp_path / "go-plus-mini.json"
    go_path.write_text(json.dumps(go_json))

    # GAF 2.2 rows: col2=symbol, col3=qualifier, col4=GO_ID, col6=evidence, col13=date
    gaf_rows = [
        ("UniProtKB", "P1", "RPL5", "", "GO:0015934", "PMID:1", "IDA", "", "C", "", "", "protein", "taxon:9606", "20220101", "GOA"),
        ("UniProtKB", "P2", "RPL11", "", "GO:0015934", "PMID:1", "IDA", "", "C", "", "", "protein", "taxon:9606", "20220101", "GOA"),
        ("UniProtKB", "P3", "BOP1", "", "GO:0000027", "PMID:2", "IMP", "", "P", "", "", "protein", "taxon:9606", "20230501", "GOA"),
        ("UniProtKB", "P4", "NMD3", "", "GO:0000055", "PMID:2", "IMP", "", "P", "", "", "protein", "taxon:9606", "20230501", "GOA"),
        ("UniProtKB", "P5", "TSC2", "", "GO:0032007", "PMID:3", "IDA", "", "P", "", "", "protein", "taxon:9606", "20230501", "GOA"),
        # Excluded by NOT qualifier, ND evidence, and 2024 temporal cutoff
        ("UniProtKB", "P6", "NMD3", "NOT", "GO:0038202", "PMID:4", "IDA", "", "P", "", "", "protein", "taxon:9606", "20220101", "GOA"),
        ("UniProtKB", "P7", "BOP1", "", "GO:0038202", "PMID:4", "ND", "", "P", "", "", "protein", "taxon:9606", "20220101", "GOA"),
        ("UniProtKB", "P8", "RPL5", "", "GO:0038202", "PMID:5", "IDA", "", "P", "", "", "protein", "taxon:9606", "20240601", "GOA"),
    ]
    gaf_path = tmp_path / "mini.gaf.gz"
    with gzip.open(gaf_path, "wt") as fh:
        fh.write("!gaf-version: 2.2\n")
        for row in gaf_rows:
            fh.write("\t".join(row) + "\n")

    cpx_path = tmp_path / "mini_complexes.tsv"
    cpx_path.write_text(
        "#Complex ac\tRecommended name\tAliases for complex\tTaxonomy identifier\tIdentifiers (and stoichiometry) of molecules in complex\tConfidence\tExperimental evidence\tGo Annotations\tCross references\tDescription\tComplex properties\tComplex assembly\tLigand\tDisease\tAgonist\tAntagonist\tComment\tSource\tExpanded participant list\n"
        "CPX-1\t60S ribosome\t-\t9606\tP1(1)|P2(1)\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\tP1(1)[RPL5]|P2(1)[RPL11]\n"
    )
    return go_path, gaf_path, cpx_path


def test_config_env_overrides(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("CKG_DATA_ROOT", str(tmp_path / "custom_data"))
    monkeypatch.setenv("CKG_RESULTS_DIR", str(tmp_path / "custom_res"))
    paths = get_paths()
    assert paths.data_root == tmp_path / "custom_data"
    assert paths.results_dir == tmp_path / "custom_res"
    assert paths.go_plus_2025 == tmp_path / "custom_data/go/go-plus-2025-10-10-elk.json"


def test_ontology_loading_bridges_and_temporal_cutoff(tmp_path: Path):
    go_path, gaf_path, cpx_path = _write_synthetic_ontology(tmp_path)
    ckg = OntologyCKG.load(go_path, gaf_path, cpx_path, gaf_date_cutoff="20231231")

    # NOT, ND, and post-2023 annotations must be excluded
    assert "GO:0038202" not in ckg.gene_go_direct["NMD3"]
    assert "GO:0038202" not in ckg.gene_go_direct["BOP1"]
    assert "GO:0038202" not in ckg.gene_go_direct["RPL5"]
    assert ckg.stats["n_gaf_date_skipped"] == 1

    # GO-Plus sharp cross-branch bridges must align BOP1 & NMD3 onto GO:0015934 alongside RPL5/RPL11
    genes = ["RPL5", "RPL11", "BOP1", "NMD3", "TSC2"]
    blocks = ckg.extract_ckg_v1_blocks(genes)
    for b in CKG_V1_BLOCKS:
        assert b in blocks
    for b in GO_OBO_V1_BLOCKS:
        assert b in blocks
    assert "BR:GO:0015934" in blocks["goplus_sharp_bridge"]["BOP1"]
    assert "BR:GO:0015934" in blocks["goplus_sharp_bridge"]["NMD3"]
    assert "BR:GO:0015934" in blocks["goplus_sharp_bridge"]["RPL5"]
    assert any("CHEBI:33697" in k for k in blocks["goplus_ext"]["BOP1"])

    # Flat comparator must contain the exact union of materialized facts across the 7 CKG blocks
    for g in genes:
        expected_keys = (
            set(blocks["complex"][g])
            | set(blocks["goplus_enriched_dir"][g])
            | set(blocks["part_of"][g])
            | set(blocks["tax_go"][g])
            | set(blocks["goplus_sharp_bridge"][g])
            | set(blocks["goplus_ext"][g])
            | {f"R:{k}" for k in blocks["reg1_goplus_unsigned"][g]}
        )
        assert set(blocks["flat_all_goplus"][g].keys()) == expected_keys

    # Early-response polarity: TSC2 knockdown relieves negative regulation -> TORC1 (+1)
    er_tsc2, conflicts = ckg.early_response_knockdown("TSC2", include_goplus=True)
    assert er_tsc2.get("GO:0038202") == 1
    assert not conflicts


def test_version_invariance_prunes_incoherent_classes():
    rng = np.random.default_rng(42)
    n_tr, n_out = 40, 60
    # Two coherent clusters (0..19 and 20..39)
    sig_a = rng.standard_normal(n_out)
    sig_b = -sig_a + 0.2 * rng.standard_normal(n_out)
    D = np.zeros((n_tr, n_out))
    D[:20] = sig_a + 0.1 * rng.standard_normal((20, n_out))
    D[20:] = sig_b + 0.1 * rng.standard_normal((20, n_out))

    # Feature 0 = coherent cluster A; Feature 1 = incoherent across A & B
    X = np.zeros((n_tr, 2))
    X[:20, 0] = 1.0
    X[:10, 1] = 1.0
    X[20:30, 1] = 1.0

    _, w = version_invariant_kernel_loo(X, D, power=1.0, with_idf=True)
    assert w[0] > 0.0
    assert w[1] == 0.0  # negative/zero residual agreement must be pruned


def test_mkl_krr_and_explicit_self_knockdown():
    rng = np.random.default_rng(7)
    n_tr, n_te, n_genes = 36, 12, 30
    genes = [f"G{i}" for i in range(n_tr + n_te)]
    readouts = [f"G{i}" for i in range(n_genes)]

    # Informative block 1 vs pure noise block 2
    lat = rng.standard_normal((4, n_genes))
    grp = np.arange(n_tr + n_te) % 4
    Y_all = lat[grp] + 0.15 * rng.standard_normal((n_tr + n_te, n_genes))
    # Inject strong on-target knockdown on diagonal for readout genes
    for i in range(n_tr + n_te):
        if i < n_genes:
            Y_all[i, i] -= 1.2

    Y_tr = Y_all[:n_tr]
    Y_te = Y_all[n_tr:]
    train_idx = np.arange(n_tr)

    f_good = {genes[i]: {f"C{grp[i]}": 1.0} for i in range(n_tr + n_te)}
    f_noise = {genes[i]: {f"N{int(rng.integers(0, 6))}": 1.0} for i in range(n_tr + n_te)}
    Xg, _ = build_feature_matrix(genes, f_good, train_idx, min_train_df=2, max_train_df=100)
    Xn, _ = build_feature_matrix(genes, f_noise, train_idx, min_train_df=2, max_train_df=100)

    # 3-fold inner CV MKL should prioritize good block over noise block
    perm = rng.permutation(n_tr)
    inner_splits = [
        (np.setdiff1d(perm, perm[k::3]), perm[k::3])
        for k in range(3)
    ]
    fold_Ks = []
    for itr, iva in inner_splits:
        fk = {}
        for bname, Xb in (("good", Xg), ("noise", Xn)):
            _, w = version_invariant_kernel_loo(Xb[itr], Y_tr[itr])
            K_sub = apply_weighted_kernel(Xb[:n_tr], w)
            fk[bname] = (K_sub[np.ix_(itr, itr)], K_sub[np.ix_(iva, itr)], np.ones(len(itr)), np.ones(len(iva)))
        fold_Ks.append(fk)

    weights, alpha = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, ["good", "noise"])
    assert weights["good"] > weights["noise"]
    assert select_single_alpha_mse(inner_splits, fold_Ks, Y_tr, "good") > 0.0

    _, wg = version_invariant_kernel_loo(Xg[:n_tr], Y_tr)
    _, wn = version_invariant_kernel_loo(Xn[:n_tr], Y_tr)
    K_all = combine_kernels({"good": apply_weighted_kernel(Xg, wg), "noise": apply_weighted_kernel(Xn, wn)}, weights)
    pred = krr_fit_predict(K_all[:n_tr, :n_tr], K_all[n_tr:, :n_tr], Y_tr, alpha)
    m_base = summarize_metrics(evaluate_predictions(pred, Y_te, Y_tr.mean(axis=0)))
    assert m_base["r_sys"] > 0.7

    # Explicit self-knockdown must only alter coordinates where eval_gene in readout_genes_top
    pred_do = apply_self_knockdown_intervention(
        pred,
        eval_genes=genes[n_tr:],
        readout_genes_top=readouts,
        train_genes=genes[:n_tr],
        Y_train_top=Y_tr,
    )
    assert pred_do.shape == pred.shape
    assert np.allclose(pred_do, pred)  # eval genes G36..G47 are outside G0..G29
    # Now check when eval gene IS in readout set
    pred_do2 = apply_self_knockdown_intervention(
        pred,
        eval_genes=["G0"] + genes[n_tr + 1 :],
        readout_genes_top=readouts,
        train_genes=genes[:n_tr],
        Y_train_top=Y_tr,
    )
    assert pred_do2[0, 0] < -0.5
    assert np.allclose(pred_do2[1:], pred[1:])


def test_curveball_preserves_bipartite_degrees():
    genes = [f"G{i}" for i in range(10)]
    feat = {
        "G0": {"T0": 1.0, "T1": 1.0},
        "G1": {"T1": 1.0, "T2": 1.0},
        "G2": {"T2": 1.0, "T3": 1.0},
        "G3": {"T0": 1.0, "T3": 1.0, "T4": 1.0},
        "G4": {"T4": 1.0},
        "G5": {"T0": 1.0, "T2": 1.0},
        "G6": {"T1": 1.0, "T4": 1.0},
        "G7": {"T3": 1.0},
        "G8": {"T0": 1.0, "T4": 1.0},
        "G9": {"T1": 1.0, "T3": 1.0},
    }
    shuf = curveball_shuffle_features(genes, feat, seed=123, n_trades=40)
    # Row degrees (per-gene feature counts) strictly preserved
    for g in genes:
        assert len(shuf[g]) == len(feat[g])
    # Column degrees (per-term gene counts) strictly preserved
    orig_col: dict[str, int] = {}
    shuf_col: dict[str, int] = {}
    for g in genes:
        for t in feat[g]:
            orig_col[t] = orig_col.get(t, 0) + 1
        for t in shuf[g]:
            shuf_col[t] = shuf_col.get(t, 0) + 1
    assert shuf_col == orig_col


def test_metrics_bootstrap_signflip_and_holm():
    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(30)] * 2  # repeated observations per gene cluster
    a = 0.4 + 0.05 * rng.standard_normal(60)
    b = 0.2 + 0.05 * rng.standard_normal(60)
    ci = paired_gene_bootstrap(a, b, genes, n_boot=500, seed=1)
    assert ci["delta"] > 0.15
    assert ci["ci_lo"] > 0.10
    p = paired_gene_signflip_p(a, b, genes, n_perm=1000, seed=1)
    assert p < 0.005

    adj = holm_bonferroni([0.001, 0.04, 0.02])
    assert pytest.approx(adj, abs=1e-9) == [0.003, 0.04, 0.04]


def test_frozen_confirmatory_contract_sha256():
    sha_file = REPO_ROOT / "CONFIRMATORY_CONTRACT.sha256"
    assert sha_file.exists()
    for line in sha_file.read_text().splitlines():
        if not line.strip():
            continue
        expected_hash, rel_name = line.split()
        actual_hash = hashlib.sha256((REPO_ROOT / rel_name).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Digest mismatch for {rel_name}"
