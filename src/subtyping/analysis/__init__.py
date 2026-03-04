# Part 1 statistics pipeline: site disentanglement, stability, clinical, comparison.
# Compatible with ablation outputs (multiple methods = SD-BBCE variants + controls).
from .site_disentangle import site_classifier_accuracy, subtype_site_contingency, run_site_disentangle
from .stability import bootstrap_jaccard, leave_one_site_out_ari, run_stability
from .clinical import descriptives_by_subtype, cohens_d_matrix, run_clinical
from .run_full_statistics import load_methods_from_ablations_dir, run_full_statistics, build_comparison_table

__all__ = [
    "site_classifier_accuracy",
    "subtype_site_contingency",
    "run_site_disentangle",
    "bootstrap_jaccard",
    "leave_one_site_out_ari",
    "run_stability",
    "descriptives_by_subtype",
    "cohens_d_matrix",
    "run_clinical",
    "load_methods_from_ablations_dir",
    "run_full_statistics",
    "build_comparison_table",
]
