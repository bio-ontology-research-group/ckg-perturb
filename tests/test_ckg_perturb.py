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
    ahlmann_eltze_lpm_fit_predict,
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
    make_component_grouped_inner_splits,
    make_random_feature_partition,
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


def test_go_obo_true_excludes_logical_definitions_and_flat_concat_has_zero_overwrites(tmp_path: Path):
    """Verify R1.14 (include_ldefs=False excludes ldef restrictions from part_of/occurs_in/reg)
    and R1.7 (flat_concat_goplus preserves uniquely prefixed keys with zero numerical overwrites).
    """
    go_path, gaf_path, cpx_path = _write_synthetic_ontology(tmp_path)
    # Inject a part_of restriction ONLY inside logicalDefinitionAxioms (not in edges)
    data = json.loads(go_path.read_text())
    data["graphs"][0]["logicalDefinitionAxioms"].append(
        {
            "definedClassId": "http://purl.obolibrary.org/obo/GO_0000027",
            "genusIds": ["http://purl.obolibrary.org/obo/GO_0022607"],
            "restrictions": [
                {"propertyId": "http://purl.obolibrary.org/obo/BFO_0000050", "fillerId": "http://purl.obolibrary.org/obo/GO_0005840"},
            ],
        }
    )
    go_path.write_text(json.dumps(data))

    ckg_full = OntologyCKG.load(go_path, gaf_path, cpx_path, gaf_date_cutoff="20231231", include_ldefs=True)
    ckg_obo = OntologyCKG.load(go_path, gaf_path, cpx_path, gaf_date_cutoff="20231231", include_ldefs=False)

    assert "GO:0005840" in ckg_full.part_of.get("GO:0000027", set())
    assert "GO:0005840" not in ckg_obo.part_of.get("GO:0000027", set())
    assert len(ckg_obo.ldefs) == 0
    assert len(ckg_obo.goplus_bridges) == 0

    genes = ["RPL5", "RPL11", "BOP1", "NMD3", "TSC2"]
    blocks = ckg_full.extract_ckg_v1_blocks(genes)
    # Every (block, key) pair must appear uniquely prefixed in flat_concat_goplus with exact value preserved
    for g in genes:
        expected = {
            f"{b}::{k}": v
            for b in CKG_V1_BLOCKS
            for k, v in blocks[b][g].items()
        }
        assert blocks["flat_concat_goplus"][g] == expected


def test_random_feature_partition_preserves_exact_memberships():
    """Verify R1.8: membership-preserving random 7-group partition retains exact union and values."""
    genes = [f"G{i}" for i in range(12)]
    flat = {g: {f"b{k % 3}::f{k}": float(k + 1) / 10.0 for k in range(21)} for g in genes}
    parts = make_random_feature_partition(genes, flat, n_groups=7, seed=42)
    assert len(parts) == 7
    for g in genes:
        reconstructed: dict[str, float] = {}
        for pname, pmap in parts.items():
            for fk, fv in pmap[g].items():
                assert fk not in reconstructed, f"Feature {fk} duplicated across partitions"
                reconstructed[fk] = fv
        assert reconstructed == flat[g]


def test_ahlmann_eltze_two_sided_lpm_recovers_low_rank_signal():
    """Verify R1.6: exact two-sided solve_y_axb LPM recovers low-rank synthetic perturbation signal."""
    rng = np.random.default_rng(123)
    n_tr, n_va, n_ro, r = 60, 20, 80, 6
    genes = [f"G{i}" for i in range(n_ro)]
    # Construct correlated low-rank response matrix across all genes so training PCA loadings
    # span the latent perturbation + readout space
    U_lat = rng.standard_normal((n_ro, r))
    K_true = rng.standard_normal((r, r)) * 0.5
    D_clean = U_lat @ K_true @ U_lat.T
    D_noisy = D_clean + 0.05 * rng.standard_normal(D_clean.shape)
    perm = rng.permutation(n_tr)
    inner_splits = [(np.setdiff1d(perm, perm[f::3]), perm[f::3]) for f in range(3)]
    pred, best_pair = ahlmann_eltze_lpm_fit_predict(
        D_noisy[:n_tr],
        D_noisy[:n_tr],
        genes[:n_tr],
        genes[n_tr : n_tr + n_va],
        genes,
        np.arange(n_ro),
        inner_splits,
        pca_dim=r,
        ridge_grid=(0.01, 0.1, 1.0),
    )
    assert pred.shape == (n_va, n_ro)
    assert len(best_pair) == 2
    corr = float(np.corrcoef(pred.ravel(), D_clean[n_tr : n_tr + n_va].ravel())[0, 1])
    assert corr > 0.85


def test_component_grouped_inner_splits_zero_mate_leakage():
    """Verify R1.17: inner CV splits keep every Complex Portal connected component atomic."""
    genes = [f"G{i}" for i in range(30)]
    cpx_members = {
        "C1": {"G0", "G1", "G2", "G3"},
        "C2": {"G3", "G4", "G5"},  # bridged to C1 via G3 -> single component G0..G5
        "C3": {"G10", "G11", "G12"},
    }
    gene_cpx: dict[str, set[str]] = {}
    for cid, mem in cpx_members.items():
        for g in mem:
            gene_cpx.setdefault(g, set()).add(cid)
    splits, comp_ids = make_component_grouped_inner_splits(genes, gene_cpx, cpx_members, n_splits=3, seed=7)
    assert len(splits) == 3
    for itr, iva in splits:
        tr_comps = {comp_ids[genes[i]] for i in itr}
        va_comps = {comp_ids[genes[i]] for i in iva}
        assert tr_comps.isdisjoint(va_comps), "Complex connected component leaked across inner CV split!"


def test_exact_full_output_mkl_mse_matches_direct_krr():
    """Verify R1.13: optimize_mkl_mse evaluates exact full-output MSE even when n_outputs > 64."""
    rng = np.random.default_rng(99)
    n_tr, n_out = 30, 100
    # Put all signal in dimensions 64..99 (orthogonal to top-64 noise coordinates)
    Y_tr = np.zeros((n_tr, n_out))
    Y_tr[:, :64] = 0.05 * rng.standard_normal((n_tr, 64))
    grp = np.arange(n_tr) % 3
    sig = rng.standard_normal((3, 36))
    Y_tr[:, 64:] = sig[grp] + 0.05 * rng.standard_normal((n_tr, 36))

    # Good kernel aligns with grp; bad kernel is random noise
    G_good = np.eye(3)[grp]
    K_good = G_good @ G_good.T
    Z_bad = rng.standard_normal((n_tr, 10))
    Z_bad /= np.linalg.norm(Z_bad, axis=1, keepdims=True)
    K_bad = Z_bad @ Z_bad.T

    perm = rng.permutation(n_tr)
    inner_splits = [(np.setdiff1d(perm, perm[f::3]), perm[f::3]) for f in range(3)]
    fold_Ks = [
        {
            "good": (K_good[np.ix_(itr, itr)], K_good[np.ix_(iva, itr)], np.diag(K_good)[itr], np.diag(K_good)[iva]),
            "bad": (K_bad[np.ix_(itr, itr)], K_bad[np.ix_(iva, itr)], np.diag(K_bad)[itr], np.diag(K_bad)[iva]),
        }
        for itr, iva in inner_splits
    ]
    w, alpha = optimize_mkl_mse(inner_splits, fold_Ks, Y_tr, ["good", "bad"])
    assert w["good"] > w["bad"]
    assert alpha > 0.0


def test_run_confirmatory_ckg_command_smoke(tmp_path: Path):
    """Verify R1.18: scripts/run_confirmatory_ckg.py imports cleanly and executes run_benchmark
    end-to-end (loading, fitting all controls, prediction saving, and scoring) without NameError.
    """
    import importlib.util
    import pandas as pd
    from ckg_perturb.datasets import PerturbFold

    go_path, gaf_path, cpx_path = _write_synthetic_ontology(tmp_path)
    # Build synthetic 24-gene perturbation fold using the 5 ontology genes + 19 extra genes
    genes = ["RPL5", "RPL11", "BOP1", "NMD3", "TSC2"] + [f"G{i}" for i in range(19)]
    rng = np.random.default_rng(2026)
    n_ro = 24
    D_all = rng.standard_normal((len(genes), n_ro)) * 0.2
    D_all[:4] += rng.standard_normal((1, n_ro))  # coherent ribosome cluster
    tr_g, ev_g = genes[:18], genes[18:]
    fold = PerturbFold(
        name="smoke_fold0",
        train_genes=tr_g,
        eval_genes=ev_g,
        D_train_full=D_all[:18],
        D_train_top=D_all[:18],
        D_eval_top=D_all[18:],
        ctrl_full=np.zeros(n_ro),
        readout_genes=genes,
        top_idx=np.arange(n_ro),
    )

    # Write minimal STRING parquet using TxPert schema (regulator, target, weight)
    str_pq = tmp_path / "string_smoke.parquet"
    pd.DataFrame({"regulator": ["RPL5", "BOP1"], "target": ["RPL11", "NMD3"], "weight": [0.9, 0.8]}).to_parquet(str_pq)

    spec = importlib.util.spec_from_file_location("run_confirmatory_ckg", REPO_ROOT / "scripts/run_confirmatory_ckg.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Patch STRING path to our synthetic parquet and run full benchmark with empty source_screens
    orig_pq = mod.STRING_PARQUET
    try:
        mod.STRING_PARQUET = str_pq
        ckg = OntologyCKG.load(go_path, gaf_path, cpx_path, include_ldefs=True)
        ckg_obo = OntologyCKG.load(go_path, gaf_path, cpx_path, include_ldefs=False)
        out_dir = tmp_path / "out"
        res = mod.run_benchmark("smoke_ds", [fold], ckg, ckg_obo, source_screens=[], out_dir=out_dir, component_grouped_inner=True)
    finally:
        mod.STRING_PARQUET = orig_pq

    assert "ckg_pert" in res
    assert "random_7group_mkl_vi" in res
    assert "lpm_selftrained_exact" in res
    saved_json = json.loads((out_dir / "ckg_confirmatory_smoke_ds.json").read_text())
    assert "ckg_pert" in saved_json["variants"]
    assert (out_dir / "ckg_confirmatory_smoke_ds_per_pert.npz").exists()
    assert (out_dir / "ckg_confirmatory_smoke_ds_predictions.npz").exists()
    # Also verify other_screen_kernel no longer raises NameError on ds_mod
    K_empty = mod.other_screen_kernel(["RPL5", "RPL11"], [])
    assert K_empty.shape == (2, 2)


def test_flat_non_cpx_svd_kernel_and_component_ids(tmp_path):
    from ckg_perturb.models import compute_complex_component_ids, svd_embedding_cosine_kernel

    go_path, gaf_path, cpx_path = _write_synthetic_ontology(tmp_path)
    ckg = OntologyCKG.load(go_path, gaf_path, cpx_path, include_ldefs=True)
    genes = ["RPL5", "RPL11", "BOP1", "NMD3", "TSC2"]
    blks = ckg.extract_ckg_v1_blocks(genes)
    # flat_non_cpx_goplus must exclude all complex:: keys while keeping non-complex keys exact
    for g in genes:
        assert all(not k.startswith("complex::") for k in blks["flat_non_cpx_goplus"][g])
        expected_non_cpx = {k: v for k, v in blks["flat_concat_goplus"][g].items() if not k.startswith("complex::")}
        assert blks["flat_non_cpx_goplus"][g] == expected_non_cpx

    # Component clustering must group RPL5 and RPL11 into one cluster and keep NMD3 singleton
    comps = compute_complex_component_ids(genes, ckg.gene_complexes, ckg.complex_members)
    assert comps[0] == comps[1]
    assert comps[3] != comps[0]

    # Full-graph component clustering must bridge paths through unmeasured genes (A-X, X-Y, Y-B)
    bridge_cpx = {
        "CPX-1": {"A", "X"},
        "CPX-2": {"X", "Y"},
        "CPX-3": {"Y", "B"},
    }
    bridge_g2c = {"A": {"CPX-1"}, "X": {"CPX-1", "CPX-2"}, "Y": {"CPX-2", "CPX-3"}, "B": {"CPX-3"}}
    eval_comps = compute_complex_component_ids(["A", "B", "Z"], bridge_g2c, bridge_cpx)
    assert eval_comps[0] == eval_comps[1], "Full-graph complex path A-X-Y-B must merge A and B"
    assert eval_comps[2] != eval_comps[0]

    # Dense SVD/LSA cosine kernel must match direct truncated SVD exactly
    rng = np.random.default_rng(7)
    X = rng.integers(0, 2, size=(16, 40)).astype(np.float64)
    tr_idx = np.arange(12)
    K_svd = svd_embedding_cosine_kernel(X, tr_idx, n_components=6)
    assert K_svd.shape == (16, 16)
    assert np.allclose(K_svd, K_svd.T, atol=1e-10)
    # Check invariance to held-out feature values not changing training SVD basis
    X_tr = X[tr_idx]
    df = (X_tr != 0).sum(axis=0).astype(np.float64)
    idf = np.log((len(tr_idx) + 1.0) / (df + 1.0)) + 1.0
    _, _, Vt = np.linalg.svd(X_tr * idf[None, :], full_matrices=False)
    Z = (X * idf[None, :]) @ Vt[:6].T
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    assert np.allclose(K_svd, Zn @ Zn.T, atol=1e-8)


def test_prospective_orion_contract_sha256():
    sha_file = REPO_ROOT / "PROSPECTIVE_ORION_CONTRACT.sha256"
    assert sha_file.exists()
    for line in sha_file.read_text().splitlines():
        if not line.strip():
            continue
        expected_hash, rel_name = line.split()
        actual_hash = hashlib.sha256((REPO_ROOT / rel_name).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Digest mismatch for {rel_name}"


def test_orion_registered_family_matches_contract():
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "compile_confirmatory_results", REPO_ROOT / "scripts" / "compile_confirmatory_results.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    contract = json.loads((REPO_ROOT / "PROSPECTIVE_ORION_CONTRACT.json").read_text())
    # Reconstruct contrast_specs directly from source by running the helper against minimal matching specs
    alias = {"mkl_go_edge_only_vi": "mkl_go_obo_true_vi"}
    dummy_specs = []
    for item in contract["primary_contrasts"] + contract["secondary_contrasts"]:
        ma = alias.get(item["model_a"], item["model_a"])
        mb = alias.get(item["model_b"], item["model_b"])
        dummy_specs.append((f"key_{item['id']}", ma, mb, item["metric"], "all", ["orion_hek293t"], False))
    prim_map, sec_map = mod.load_orion_contract_families(dummy_specs)
    assert set(prim_map.values()) == {c["id"] for c in contract["primary_contrasts"]}
    assert len(prim_map) == 8
    assert set(sec_map.values()) == {c["id"] for c in contract["secondary_contrasts"]}
    assert len(sec_map) == 3
    # Verify actual saved master_confirmatory_stats.json once regenerated matches P1..P8 exact IDs
    master_p = REPO_ROOT / "results" / "confirmatory" / "master_confirmatory_stats.json"
    if master_p.exists():
        m = json.loads(master_p.read_text())
        if "orion_registered_p1_p8_map" in m:
            assert set(m["orion_registered_p1_p8_map"].values()) == {f"P{i}" for i in range(1, 9)}
            assert "H3k_CKG_vs_PRESAGE_KRR_K35DO_rsys" in m["orion_registered_p1_p8_map"]
            assert "H2b_VI_vs_noVI_rsys" not in m["orion_registered_p1_p8_map"]


def test_hct116_contract_integrity():
    import hashlib
    import importlib.util
    import json

    sha_file = REPO_ROOT / "PROSPECTIVE_HCT116_CONTRACT.sha256"
    assert sha_file.exists()
    for line in sha_file.read_text().splitlines():
        if not line.strip():
            continue
        expected_hash, rel_name = line.split()
        actual_hash = hashlib.sha256((REPO_ROOT / rel_name).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Digest mismatch for {rel_name}"

    spec = importlib.util.spec_from_file_location(
        "run_hct116_prospective", REPO_ROOT / "scripts" / "run_hct116_prospective.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    contract = mod.load_hct116_contract()
    assert contract["dataset"]["context"] == "hct116"
    assert contract["dataset"]["n_targets"] == 8987
    assert len(contract["primary_contrasts"]) == 8
    assert len(contract["secondary_contrasts"]) == 5
    assert {c["id"] for c in contract["primary_contrasts"]} == {f"H{i}" for i in range(1, 9)}
    assert {c["id"] for c in contract["secondary_contrasts"]} == {f"S{i}" for i in range(1, 6)}


def test_hct116_end_to_end_synthetic(tmp_path, monkeypatch):
    import importlib.util
    import json
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "run_hct116_prospective", REPO_ROOT / "scripts" / "run_hct116_prospective.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path)

    rng = np.random.default_rng(7)
    n_g, n_r = 30, 25
    pert_genes = [f"G{i}" for i in range(n_g)]
    readout_top = [f"G{i}" for i in range(n_r)]
    D_top = rng.normal(0.0, 0.2, size=(n_g, n_r))
    D_full = D_top.astype(np.float32)

    # Synthetic OntologyCKG-like stub with 2 complexes (6 genes each) so has_cpx & no_cpx are both non-empty
    cpx_mem = {"CPX1": set(pert_genes[:8]), "CPX2": set(pert_genes[8:16])}
    gene_cpx = {}
    for cid, mems in cpx_mem.items():
        for g in mems:
            gene_cpx.setdefault(g, set()).add(cid)
    ckg_stub = SimpleNamespace(complex_members=cpx_mem, gene_complexes=gene_cpx)

    def make_blks():
        out = {}
        all_keys = list(mod.CKG_V1_BLOCKS) + list(mod.GO_OBO_V1_BLOCKS) + [
            "untyped_go", "direct_go", "flat_concat_goplus", "flat_non_cpx_goplus"
        ]
        for k in set(all_keys):
            out[k] = {
                g: {f"{k}_t{j}": 1.0 for j in range(4) if (i + j) % 3 == 0}
                for i, g in enumerate(pert_genes)
            }
        return out

    blks = make_blks()
    shuf = blks["flat_concat_goplus"]
    rand7 = {f"r{i}": blks["complex"] for i in range(7)}
    M_genept = rng.normal(size=(n_g, 16))
    K_eye = np.eye(n_g, dtype=np.float64)
    K_tiers = {t: K_eye.copy() for t in mod.TIER_NAMES}
    fold_chunks = [np.sort(c) for c in np.array_split(np.arange(n_g), 5)]

    cache_dir = tmp_path / "cache"
    for fi in range(5):
        mod.run_single_fold(
            fi, fold_chunks, pert_genes, readout_top, D_full, D_top,
            ckg_stub, ckg_stub, blks, blks, shuf, rand7,
            M_genept, K_eye, K_eye, K_eye, K_tiers, cache_dir,
        )
    mod.merge_folds(cache_dir, pert_genes, readout_top, ckg_stub)
    rep = json.loads((tmp_path / "orion_prospective_hct116.json").read_text())
    assert rep["n_obs"] == n_g
    assert set(rep["primary_contrasts"].keys()) == {f"H{i}" for i in range(1, 9)}
    assert set(rep["secondary_contrasts"].keys()) == {f"S{i}" for i in range(1, 6)}
    assert (tmp_path / "orion_prospective_hct116_per_pert.npz").exists()


def test_hct116_registered_family_matches_contract():
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "compile_confirmatory_results", REPO_ROOT / "scripts" / "compile_confirmatory_results.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    contract = json.loads((REPO_ROOT / "PROSPECTIVE_HCT116_CONTRACT.json").read_text())
    alias = {
        "mkl_go_edge_only_vi": "mkl_go_obo_true_vi",
        "mkl_go_edge_only_vi_selfDO": "mkl_go_obo_true_vi_selfDO",
        "KRR_PRESAGE_Full_40_plus_2blk_selfDO": "KRR_PRESAGE_F40_plus_CpxRest2Blk_selfDO",
    }
    dummy_specs = []
    for item in contract["primary_contrasts"] + contract["secondary_contrasts"]:
        ma = alias.get(item["model_a"], item["model_a"])
        mb = alias.get(item["model_b"], item["model_b"])
        dummy_specs.append((f"key_{item['id']}", ma, mb, item["metric"], item["stratum"], ["orion_hct116"], False))
    prim_map, sec_map = mod.load_hct116_contract_families(dummy_specs)
    assert set(prim_map.values()) == {f"H{i}" for i in range(1, 9)}
    assert set(sec_map.values()) == {f"S{i}" for i in range(1, 6)}

    master_p = REPO_ROOT / "results" / "confirmatory" / "master_confirmatory_stats.json"
    if master_p.exists():
        m = json.loads(master_p.read_text())
        if "hct116_registered_h1_h8_map" in m:
            assert set(m["hct116_registered_h1_h8_map"].values()) == {f"H{i}" for i in range(1, 9)}
            assert set(m["hct116_registered_secondary_map"].values()) == {f"S{i}" for i in range(1, 6)}


def test_table2_uses_explicit_asymmetric_ci_bounds():
    for cand in (
        REPO_ROOT / "results" / "paper_exports" / "gen_table2_ablations.tex",
        REPO_ROOT.parent / "paper-ismb2027" / "gen_table2_ablations.tex",
    ):
        if cand.exists():
            txt = cand.read_text()
            assert "$\\pm$" not in txt, f"Symmetric +/- half-width found in {cand}"
            assert "\\ccell{" in txt


def test_mean_orth_and_prediction_centered_null_invariants():
    from ckg_perturb.metrics import mean_orth_pearson_rows, prediction_centered_pearson_rows

    rng = np.random.default_rng(20261213)
    n, g = 40, 200
    mu = rng.normal(loc=0.1, scale=0.4, size=(g,))
    obs = rng.normal(scale=0.3, size=(n, g)) + 0.5 * mu[None, :]
    fold_ids = np.repeat(np.arange(4), n // 4)

    # Every shrunken or shifted multiple of train_mean (including no-change a=0 and train_mean a=1)
    # must score identically 0.0 under mean_orth_pearson_rows.
    for a in (0.0, 0.25, 0.5, 1.0, 1.5, -0.3):
        pred = np.broadcast_to((a * mu + 0.7)[None, :], (n, g)).copy()
        r_orth = mean_orth_pearson_rows(pred, obs, mu)
        assert np.allclose(r_orth, 0.0, atol=1e-12), f"Failed for scale {a}: max={np.abs(r_orth).max()}"

    # Pure signal orthogonal to mu recovers exact correlation 1.0
    mc = mu - mu.mean()
    sig = rng.normal(size=(n, g))
    sig = sig - sig.mean(axis=1, keepdims=True)
    sig = sig - ((sig * mc).sum(axis=1, keepdims=True) / (mc * mc).sum()) * mc[None, :]
    obs_orth = mu[None, :] + sig
    pred_orth = 0.2 * mu[None, :] + 3.0 * sig
    assert np.allclose(mean_orth_pearson_rows(pred_orth, obs_orth, mu), 1.0, atol=1e-10)

    # Any fold-constant vector (even NOT aligned with train_mean) scores identically 0.0 under prediction_centered_pearson_rows
    const_fold_pred = np.zeros((n, g), dtype=np.float64)
    for fid in range(4):
        const_fold_pred[fold_ids == fid] = rng.normal(size=(1, g))
    r_pc = prediction_centered_pearson_rows(const_fold_pred, obs, mu, fold_ids=fold_ids)
    assert np.allclose(r_pc, 0.0, atol=1e-12)


def test_dm_orth_zero_shrinkage_inflation_and_unannotated_zero():
    from ckg_perturb.models import (
        combine_kernels,
        krr_fit_predict,
        optimize_mkl_dm_orth,
        predict_dm_orth,
        project_mean_decomp,
    )

    rng = np.random.default_rng(20261213)
    n_tr, n_te, g = 36, 12, 80
    n_all = n_tr + n_te
    # Construct two synthetic PSD kernels; last 3 test rows are completely unannotated (zero similarity)
    F1 = rng.normal(size=(n_all, 10))
    F2 = rng.normal(size=(n_all, 10))
    F1[-3:] = 0.0
    F2[-3:] = 0.0
    K1 = (F1 @ F1.T) / 10.0
    K2 = (F2 @ F2.T) / 10.0
    K_full = {"b1": K1, "b2": K2}

    mu_true = rng.normal(loc=0.2, scale=0.5, size=(g,))
    Y_tr = mu_true[None, :] + (F1[:n_tr] @ rng.normal(size=(10, g))) * 0.2 + rng.normal(scale=0.05, size=(n_tr, g))
    # Give 3 training rows 10x larger magnitude to test norm tempering
    Y_tr[:3] = mu_true[None, :] + 10.0 * (Y_tr[:3] - mu_true[None, :])

    inner_splits = [
        (np.setdiff1d(np.arange(n_tr), np.arange(k * 12, (k + 1) * 12)), np.arange(k * 12, (k + 1) * 12))
        for k in range(3)
    ]
    fold_Ks = []
    for itr, iva in inner_splits:
        ones_tr, ones_va = np.ones(len(itr)), np.ones(len(iva))
        fold_Ks.append({
            "b1": (K1[np.ix_(itr, itr)], K1[np.ix_(iva, itr)], ones_tr, ones_va),
            "b2": (K2[np.ix_(itr, itr)], K2[np.ix_(iva, itr)], ones_tr, ones_va),
        })

    fit = optimize_mkl_dm_orth(inner_splits, fold_Ks, Y_tr, ["b1", "b2"])
    # Independently fit MSE-MKL baseline with intentionally distinct block weights
    w_mse_indep = {"b1": 0.2, "b2": 2.0}
    K_mse_indep = combine_kernels(K_full, w_mse_indep)
    P_mse_base = krr_fit_predict(K_mse_indep[:n_tr, :n_tr], K_mse_indep[n_tr:, :n_tr], Y_tr, 1.0)
    P_dm = predict_dm_orth(K_full, n_tr, Y_tr, fit, pred_mse_base=P_mse_base)

    # Exact MSE parallel component guarantee against the INDEPENDENT MSE-MKL baseline (pre-shift)
    mu_tr = Y_tr.mean(axis=0)
    P_dm_orth, a_dm, rb_dm, _ = project_mean_decomp(P_dm, mu_tr)
    _, a_mse, rb_mse, _ = project_mean_decomp(P_mse_base, mu_tr)
    assert np.allclose(a_dm, a_mse, atol=1e-12)
    assert np.allclose(rb_dm, rb_mse, atol=1e-12)

    # Pre-shift unannotated test rows (K_te = 0) must have identically zero orthogonal component
    assert np.allclose(P_dm_orth[-3:], 0.0, atol=1e-12)


def test_retrieval_score_tie_and_zero_null():
    from ckg_perturb.metrics import retrieval_score

    rng = np.random.default_rng(20261213)
    obs = rng.normal(size=(15, 60))
    # Zero (no-change) and constant predictions must receive exact chance score 0.5, not 1.0
    assert np.allclose(retrieval_score(np.zeros_like(obs), obs), 0.5, atol=1e-12)
    const_pred = np.broadcast_to(obs.mean(axis=0, keepdims=True), obs.shape).copy()
    # Constant across genes (zero row variance) -> exact 0.5
    assert np.allclose(retrieval_score(np.full_like(obs, 3.14), obs), 0.5, atol=1e-12)
    # Identical non-constant row vector for every target -> average score across targets is exact 0.5
    r_const = retrieval_score(const_pred, obs)
    assert abs(float(np.mean(r_const)) - 0.5) < 1e-12
    # Exact recovery gives 1.0
    assert np.allclose(retrieval_score(obs, obs), 1.0, atol=1e-12)


def test_owl_ro_block_extraction():
    from ckg_perturb.ontology import CPX_ROOT_GO, OWL_RO_5BLOCKS, OntologyCKG, REL_ASSEMBLY_OF

    ckg = OntologyCKG()
    ckg.isa_go["GO:0015934"].add(CPX_ROOT_GO)
    ckg.isa_go["GO:0022625"].add("GO:0015934")
    ckg.ldefs["GO:0000027"].append((REL_ASSEMBLY_OF, "GO:0015934", ("GO:0022607",)))
    ckg.gene_go_direct["RPL5"].add("GO:0022625")
    ckg.gene_gaf_partof["RPL5"].add("GO:0022625")
    ckg.gene_go_direct["BOP1"].add("GO:0000027")
    ckg.gene_gaf_bp["BOP1"].add("GO:0000027")
    ckg.gene_gaf_loc["BOP1"].add("GO:0005730")

    cpx_cls = ckg.owl_protein_complex_classes()
    assert "GO:0015934" in cpx_cls and "GO:0022625" in cpx_cls and CPX_ROOT_GO not in cpx_cls
    blks = ckg.extract_owl_ro_blocks(["RPL5", "BOP1"])
    assert set(OWL_RO_5BLOCKS).issubset(blks.keys())
    # BOP1 (assembly factor) must bridge into GO:0015934 inside owl_go_cpx_bridged, matching RPL5's complex ancestor!
    assert "GO:0015934" in blks["owl_go_cpx_bridged"]["BOP1"]
    assert "GO:0015934" in blks["owl_go_cpx_bridged"]["RPL5"]
    assert "GO:0015934" not in blks["owl_go_cpx"]["BOP1"]
    assert "GO:0005730" in blks["gaf_loc"]["BOP1"]


def test_kolf_contract_integrity():
    import hashlib
    import json

    sha_file = REPO_ROOT / "PROSPECTIVE_KOLF_CONTRACT.sha256"
    assert sha_file.exists()
    for line in sha_file.read_text().splitlines():
        if not line.strip():
            continue
        expected, fname = line.split()
        actual = hashlib.sha256((REPO_ROOT / fname).read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {fname}"
    c = json.loads((REPO_ROOT / "PROSPECTIVE_KOLF_CONTRACT.json").read_text())
    assert [x["id"] for x in c["primary_contrasts"]] == ["K1", "K2", "K3", "K4", "K5"]
    assert all(x["metric"] == "r_sys_orth" for x in c["primary_contrasts"])
    assert c["dataset"]["expected_md5"] == "28bcfff0679e7c6c35bdd584f3626362"


def test_kolf_end_to_end_synthetic(tmp_path):
    import importlib.util
    import h5py
    from scipy import sparse
    from ckg_perturb.ontology import CPX_ROOT_GO, OntologyCKG, REL_ASSEMBLY_OF

    spec = importlib.util.spec_from_file_location(
        "run_kolf_prospective", REPO_ROOT / "scripts" / "run_kolf_prospective.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(20261215)
    n_genes_t, n_var = 25, 40
    pert_syms = [f"G{i}" for i in range(n_genes_t)]
    var_syms = [f"G{i}" for i in range(n_var)]

    # Build a synthetic AnnData-compatible HDF5 file with categorical obs, batches, and CSR layers/counts
    h5_path = tmp_path / "synthetic_kolf.h5ad"
    rows_target, rows_pert, rows_batch = [], [], []
    for bi in range(2):
        for _ in range(40):
            rows_target.append("NTC")
            rows_pert.append("False")
            rows_batch.append(f"B{bi}")
        for g in pert_syms:
            for _ in range(18):  # 36 cells/target total across 2 batches (>=30)
                rows_target.append(g)
                rows_pert.append("True")
                rows_batch.append(f"B{bi}")
    n_obs = len(rows_target)
    counts = rng.poisson(lam=2.0, size=(n_obs, n_var)).astype(np.float32)
    counts[:, :10] += 8.0
    csr = sparse.csr_matrix(counts)

    with h5py.File(h5_path, "w") as f:
        lg = f.create_group("layers")
        cg = lg.create_group("counts")
        cg.attrs["encoding-type"] = "csr_matrix"
        cg.create_dataset("data", data=csr.data)
        cg.create_dataset("indices", data=csr.indices)
        cg.create_dataset("indptr", data=csr.indptr)
        og = f.create_group("obs")
        for col_name, vals in (("gene_target", rows_target), ("perturbed", rows_pert), ("batch", rows_batch)):
            cats = sorted(set(vals))
            c2i = {c: i for i, c in enumerate(cats)}
            sub = og.create_group(col_name)
            sub.create_dataset("categories", data=np.array(cats, dtype="S"))
            sub.create_dataset("codes", data=np.array([c2i[v] for v in vals], dtype=np.int32))
        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array(var_syms, dtype="S"))

    cache_npz = tmp_path / "kolf_cache.npz"
    meta = mod.preprocess_kolf_h5ad(h5_path, cache_npz, min_cells=30, top_k=25, verify_md5=False, chunk_size=128)
    assert meta["n_targets"] == n_genes_t
    assert meta["top_k"] == 25
    assert meta["n_ntc_cells"] == 80

    # Verify CSC HDF5 layout produces bit-equivalent pseudobulk matrix to CSR
    csc = sparse.csc_matrix(counts)
    h5_csc = tmp_path / "synthetic_kolf_csc.h5ad"
    with h5py.File(h5_csc, "w") as f:
        lg = f.create_group("layers")
        cg = lg.create_group("counts")
        cg.attrs["encoding-type"] = "csc_matrix"
        cg.create_dataset("data", data=csc.data)
        cg.create_dataset("indices", data=csc.indices)
        cg.create_dataset("indptr", data=csc.indptr)
        og = f.create_group("obs")
        for col_name, vals in (("gene_target", rows_target), ("perturbed", rows_pert), ("batch", rows_batch)):
            cats = sorted(set(vals))
            c2i = {c: i for i, c in enumerate(cats)}
            sub = og.create_group(col_name)
            sub.create_dataset("categories", data=np.array(cats, dtype="S"))
            sub.create_dataset("codes", data=np.array([c2i[v] for v in vals], dtype=np.int32))
        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array(var_syms, dtype="S"))
    cache_csc = tmp_path / "kolf_cache_csc.npz"
    mod.preprocess_kolf_h5ad(h5_csc, cache_csc, min_cells=30, top_k=25, verify_md5=False, chunk_size=128)
    z_csr, z_csc = np.load(cache_npz, allow_pickle=True), np.load(cache_csc, allow_pickle=True)
    assert list(z_csr["pert_genes"]) == list(z_csc["pert_genes"])
    assert list(z_csr["readout_top"]) == list(z_csc["readout_top"])
    assert np.allclose(z_csr["D_top"], z_csc["D_top"], atol=1e-12)

    # Build minimal synthetic OntologyCKG + PRESAGE + STRING for full --fold/--merge test
    ckg = OntologyCKG()
    ckg.isa_go["GO:0015934"].add(CPX_ROOT_GO)
    ckg.isa_go["GO:0022625"].add("GO:0015934")
    ckg.ldefs["GO:0000027"].append((REL_ASSEMBLY_OF, "GO:0015934", ("GO:0022607",)))
    for i, g in enumerate(pert_syms):
        if i < 12:
            cid = f"CPX-{i // 6}"
            ckg.complex_members.setdefault(cid, set()).add(g)
            ckg.gene_complexes.setdefault(g, set()).add(cid)
            ckg.gene_go_direct[g].add("GO:0022625")
            ckg.gene_gaf_partof[g].add("GO:0022625")
        else:
            ckg.gene_go_direct[g].add("GO:0000027")
            ckg.gene_gaf_bp[g].add("GO:0000027")
        ckg.gene_gaf_mf[g].add(f"GO:000{1000 + (i % 4)}")
        ckg.gene_gaf_loc[g].add(f"GO:000{2000 + (i % 3)}")

    K_eye = np.eye(n_genes_t, dtype=np.float64)
    K_tiers = {t: K_eye.copy() for t in mod.TIER_NAMES}
    adj_str = {g: [(pert_syms[(i + 1) % n_genes_t], 0.85)] for i, g in enumerate(pert_syms)}

    for fi in range(5):
        mod.run_kolf_evaluation(
            cache_npz=cache_npz,
            out_dir=tmp_path,
            only_fold=fi,
            n_rand5_seeds=3,
            ckg_override=ckg,
            ckg_asserted_override=ckg,
            presage_kernels_override=(K_tiers, K_eye, K_eye),
            string_adj_override=adj_str,
        )
    rep = mod.run_kolf_evaluation(
        cache_npz=cache_npz,
        out_dir=tmp_path,
        merge_only=True,
        n_rand5_seeds=3,
        ckg_override=ckg,
        ckg_asserted_override=ckg,
    )
    assert rep["n_obs"] == n_genes_t
    assert [r["id"] for r in rep["primary_contrasts"]] == ["K1", "K2", "K3", "K4", "K5"]
    assert all("p_holm" in r for r in rep["primary_contrasts"])
    assert rep["rand5_20seed_summary"]["r_sys_orth"]["n_seeds"] == 3
    assert abs(rep["summary"]["train_mean"]["all"]["r_sys_orth"]) < 1e-12
    assert abs(rep["summary"]["train_mean_selfDO"]["all"]["r_sys_orth_offtarget"]) < 1e-12


def test_kolf_registered_family_matches_contract():
    """Verify compiled master stats lock KOLF2.1J K1-K5 strictly to PROSPECTIVE_KOLF_CONTRACT.json."""
    contract = json.loads((REPO_ROOT / "PROSPECTIVE_KOLF_CONTRACT.json").read_text())
    kolf_p = REPO_ROOT / "results" / "confirmatory" / "kolf_prospective_hipsc.json"
    master_p = REPO_ROOT / "results" / "confirmatory" / "master_confirmatory_stats.json"
    if not (kolf_p.exists() and master_p.exists()):
        return
    kolf = json.loads(kolf_p.read_text())
    master = json.loads(master_p.read_text())
    assert [r["id"] for r in kolf["primary_contrasts"]] == [r["id"] for r in contract["primary_contrasts"]]
    if "kolf_registered_k1_k5_map" in master:
        assert set(master["kolf_registered_k1_k5_map"].values()) == {"K1", "K2", "K3", "K4", "K5"}
        for r in kolf["primary_contrasts"]:
            got = master["kolf_by_id"][r["id"]]
            assert abs(got["delta"] - r["delta"]) < 1e-12
            assert abs(got["p_holm"] - r["p_holm"]) < 1e-12





