"""CKG-Pert: Ontology-typed Causal Knowledge Graphs for Perturb-seq prediction.

Public API overview
-------------------
- :mod:`ckg_perturb.config`: Environment-driven data and output path resolution.
- :mod:`ckg_perturb.ontology`: ELK-classified GO-Plus OWL parsing, GAF temporal
  filtering, Complex Portal loading, and seven-block CKG materialization.
- :mod:`ckg_perturb.models`: Empirical residual-agreement weighting,
  exact full-output MKL coordinate search, KRR inference, on-target shift,
  two-sided linear perturbation model, and curveball degree-preserving null controls.
- :mod:`ckg_perturb.datasets`: Anti-leakage Perturb-seq fold loaders (Replogle
  K562/RPE1 essential, Nadig HepG2/Jurkat, Replogle K562 GWPS, GWPS CPX-OOD).
- :mod:`ckg_perturb.metrics`: Systema, Ahlmann-Eltze, TxPert, and PertAdapt
  evaluation metrics plus paired gene-cluster bootstrap and Holm-Bonferroni
  sign-flip permutation inference.
"""
from __future__ import annotations

from ckg_perturb.config import CKGPaths, REPO_ROOT, get_paths
from ckg_perturb.datasets import (
    PerturbFold,
    load_nadig_dev_fold,
    load_nadig_outer_folds,
    load_replogle_gears,
    load_replogle_gwps,
    load_replogle_gwps_cpx_ood_folds,
    load_replogle_gwps_outer_folds,
)
from ckg_perturb.metrics import (
    centroid_accuracy,
    evaluate_predictions,
    holm_bonferroni,
    l2_rows,
    paired_gene_bootstrap,
    paired_gene_signflip_p,
    pearson_rows,
    retrieval_score,
    summarize_metrics,
    top_k_de_mse,
    top_k_de_pearson,
)
from ckg_perturb.models import (
    ahlmann_eltze_lpm_fit_predict,
    apply_self_knockdown_intervention,
    apply_weighted_kernel,
    build_feature_matrix,
    combine_inner_fold,
    combine_kernels,
    compute_complex_component_ids,
    curveball_shuffle_features,
    idf_cosine_kernel,
    krr_fit_predict,
    krr_kfold_vi_cv,
    krr_loo_exact,
    make_component_grouped_inner_splits,
    make_random_feature_partition,
    optimize_mkl_mse,
    residual_agreement_weights,
    select_single_alpha_mse,
    svd_embedding_cosine_kernel,
    version_invariant_kernel_loo,
)
from ckg_perturb.ontology import (
    CKG_V1_BLOCKS,
    GO_OBO_V1_BLOCKS,
    OntologyCKG,
)

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "CKGPaths",
    "REPO_ROOT",
    "get_paths",
    "CKG_V1_BLOCKS",
    "GO_OBO_V1_BLOCKS",
    "OntologyCKG",
    "PerturbFold",
    "load_replogle_gears",
    "load_nadig_dev_fold",
    "load_nadig_outer_folds",
    "load_replogle_gwps",
    "load_replogle_gwps_outer_folds",
    "load_replogle_gwps_cpx_ood_folds",
    "build_feature_matrix",
    "idf_cosine_kernel",
    "residual_agreement_weights",
    "version_invariant_kernel_loo",
    "apply_weighted_kernel",
    "krr_loo_exact",
    "krr_fit_predict",
    "krr_kfold_vi_cv",
    "ahlmann_eltze_lpm_fit_predict",
    "apply_self_knockdown_intervention",
    "curveball_shuffle_features",
    "combine_kernels",
    "combine_inner_fold",
    "compute_complex_component_ids",
    "make_component_grouped_inner_splits",
    "make_random_feature_partition",
    "select_single_alpha_mse",
    "svd_embedding_cosine_kernel",
    "optimize_mkl_mse",
    "pearson_rows",
    "l2_rows",
    "top_k_de_pearson",
    "top_k_de_mse",
    "centroid_accuracy",
    "retrieval_score",
    "evaluate_predictions",
    "summarize_metrics",
    "paired_gene_bootstrap",
    "paired_gene_signflip_p",
    "holm_bonferroni",
]
