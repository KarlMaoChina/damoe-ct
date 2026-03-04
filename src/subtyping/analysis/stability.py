"""
Clustering stability validation (§1.5.2): Bootstrap Jaccard, leave-one-site-out ARI.
Compatible with multiple methods (SD-BBCE, ablation variants, controls).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score


def _jaccard_pairwise(labels_a: np.ndarray, labels_b: np.ndarray, k: int) -> float:
    """Mean pairwise Jaccard for matching clusters (greedy best match)."""
    labels_a = np.asarray(labels_a)
    labels_b = np.asarray(labels_b)
    n = len(labels_a)
    if n != len(labels_b):
        return float("nan")
    total = 0.0
    count = 0
    for i in range(k):
        for j in range(k):
            ma = labels_a == i
            mb = labels_b == j
            inter = np.logical_and(ma, mb).sum()
            union = np.logical_or(ma, mb).sum()
            if union > 0:
                total += inter / union
                count += 1
    return total / count if count else 0.0


def bootstrap_jaccard(
    z_brain: np.ndarray,
    site_idx: np.ndarray,
    k: int,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> tuple[float, float]:
    """
    Bootstrap resample subjects, fit GMM with k components each time,
    compute mean pairwise Jaccard between consecutive bootstrap labelings.
    Returns (mean_jaccard, std_jaccard). If z_brain is None, returns (nan, nan).
    """
    if z_brain is None:
        return float("nan"), float("nan")
    z_brain = np.asarray(z_brain, dtype=np.float64)
    n = z_brain.shape[0]
    if n < k:
        return float("nan"), float("nan")
    rng = np.random.default_rng(random_state)
    jaccards = []
    prev_labels = None
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        z_b = z_brain[idx]
        gmm = GaussianMixture(n_components=k, random_state=random_state + _, n_init=2)
        labels_b = gmm.fit_predict(z_b)
        if prev_labels is not None:
            # Compare with previous bootstrap (same n): align by index
            j = _jaccard_pairwise(labels_b, prev_labels, k)
            jaccards.append(j)
        prev_labels = labels_b
    if len(jaccards) < 2:
        return float("nan"), float("nan")
    return float(np.mean(jaccards)), float(np.std(jaccards))


def leave_one_site_out_ari(
    z_brain: np.ndarray,
    site_idx: np.ndarray,
    full_labels: np.ndarray,
    k: int,
    random_state: int = 42,
) -> tuple[list[float], float]:
    """
    For each site S, exclude S, fit GMM on rest, get labels for rest.
    Compare to full_labels restricted to same subjects; compute ARI.
    Returns (list of ARI per left-out site, mean_ARI).
    """
    if z_brain is None:
        return [], float("nan")
    z_brain = np.asarray(z_brain)
    site_idx = np.asarray(site_idx)
    full_labels = np.asarray(full_labels)
    n = z_brain.shape[0]
    if n != len(site_idx) or n != len(full_labels):
        return [], float("nan")
    sites = np.unique(site_idx)
    aris = []
    for leave_site in sites:
        mask_rest = site_idx != leave_site
        z_rest = z_brain[mask_rest]
        full_rest = full_labels[mask_rest]
        if z_rest.shape[0] < k:
            aris.append(float("nan"))
            continue
        gmm = GaussianMixture(n_components=k, random_state=random_state, n_init=2)
        pred_rest = gmm.fit_predict(z_rest)
        ari = adjusted_rand_score(full_rest, pred_rest)
        aris.append(float(ari))
    valid = [a for a in aris if not np.isnan(a)]
    mean_ari = float(np.mean(valid)) if valid else float("nan")
    return aris, mean_ari


def run_stability(
    methods: list[dict[str, Any]],
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """
    For each method (name, optional z_brain, labels, site_idx), compute
    bootstrap Jaccard (if z_brain) and LOSO ARI. Uses k = number of unique labels.
    """
    results = []
    for m in methods:
        name = m.get("name", "unknown")
        z_brain = m.get("z_brain")
        labels = m.get("labels")
        site_idx = m.get("site_idx")
        if labels is None:
            results.append({
                "method": name,
                "bootstrap_jaccard_mean": None,
                "bootstrap_jaccard_std": None,
                "loso_ari_mean": None,
                "loso_ari_per_site": None,
            })
            continue
        labels = np.asarray(labels)
        site_idx = np.asarray(site_idx) if site_idx is not None else None
        k = int(np.max(labels)) + 1
        b_mean, b_std = float("nan"), float("nan")
        if z_brain is not None and site_idx is not None:
            b_mean, b_std = bootstrap_jaccard(
                z_brain, site_idx, k, n_bootstrap=n_bootstrap, random_state=random_state
            )
        loso_aris, loso_mean = [], float("nan")
        if z_brain is not None and site_idx is not None:
            loso_aris, loso_mean = leave_one_site_out_ari(
                z_brain, site_idx, labels, k, random_state=random_state
            )
        results.append({
            "method": name,
            "bootstrap_jaccard_mean": b_mean if not np.isnan(b_mean) else None,
            "bootstrap_jaccard_std": b_std if not np.isnan(b_std) else None,
            "loso_ari_mean": loso_mean if not np.isnan(loso_mean) else None,
            "loso_ari_per_site": loso_aris,
        })
    return results
