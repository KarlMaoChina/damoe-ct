"""
Control methods (§1.5.4): generate or load Control A (PCA + k-means), B (brain-only + GMM), C (rCCA + cluster).
Accepts precomputed labels/embeddings; optional internal generation for A and B.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans


def control_a_behavior_pca_gmm(
    behavior_matrix: np.ndarray,
    k: int = 3,
    n_components: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """
    Control A: PCA on behavior (rows = subjects), then GMM with k components.
    behavior_matrix: (n_subjects, n_behav_dims). Returns subtype labels (n_subjects,).
    """
    X = np.asarray(behavior_matrix, dtype=np.float64)
    X = np.nan_to_num(X, nan=np.nanmean(X))
    if X.shape[0] < k or X.shape[1] < 2:
        nc = min(n_components, X.shape[0], X.shape[1], 2)
    else:
        nc = min(n_components, X.shape[0], X.shape[1])
    if nc < 1:
        return np.zeros(X.shape[0], dtype=np.int32)
    pca = PCA(n_components=nc, random_state=random_state)
    Z = pca.fit_transform(X)
    gmm = GaussianMixture(n_components=k, random_state=random_state, n_init=3)
    return gmm.fit_predict(Z).astype(np.int32)


def control_b_brain_only_gmm(
    z_brain: np.ndarray,
    k: int = 3,
    random_state: int = 42,
) -> np.ndarray:
    """
    Control B: GMM on z_brain (no behavior). Returns subtype labels.
    """
    Z = np.asarray(z_brain, dtype=np.float64)
    if Z.shape[0] < k:
        k = max(2, Z.shape[0])
    gmm = GaussianMixture(n_components=k, random_state=random_state, n_init=3)
    return gmm.fit_predict(Z).astype(np.int32)


def build_method_from_control_a(
    behavior_matrix: np.ndarray,
    subject_ids: list[str],
    site_idx: np.ndarray,
    k: int = 3,
    name: str = "Control_A_PCA_kmeans",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Build a method dict for the comparison pipeline: Control A has no z_brain.
    """
    labels = control_a_behavior_pca_gmm(behavior_matrix, k=k, random_state=random_state)
    return {
        "name": name,
        "z_brain": None,
        "labels": labels,
        "subject_ids": subject_ids,
        "site_idx": np.asarray(site_idx),
    }


def build_method_from_control_b(
    z_brain: np.ndarray,
    subject_ids: list[str],
    site_idx: np.ndarray,
    k: int = 3,
    name: str = "Control_B_brain_only",
    random_state: int = 42,
) -> dict[str, Any]:
    """Build a method dict for Control B (brain-only GMM)."""
    labels = control_b_brain_only_gmm(z_brain, k=k, random_state=random_state)
    return {
        "name": name,
        "z_brain": np.asarray(z_brain),
        "labels": labels,
        "subject_ids": subject_ids,
        "site_idx": np.asarray(site_idx),
    }
