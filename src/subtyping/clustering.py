"""
Clustering on z_p_brain: GMM with k in {2, 3, 4}, BIC/silhouette selection.
Export frozen subtype definition (centers + assign rule) for Part 2.
"""
import json
import numpy as np
from pathlib import Path
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


def _select_k_bic(z: np.ndarray, k_candidates=(2, 3, 4)):
    """Fit GMM for each k, return best k by BIC (lower is better)."""
    best_k, best_bic = None, np.inf
    models = {}
    for k in k_candidates:
        if z.shape[0] < k:
            continue
        gmm = GaussianMixture(n_components=k, random_state=42, n_init=3)
        gmm.fit(z)
        bic = gmm.bic(z)
        models[k] = gmm
        if bic < best_bic:
            best_bic = bic
            best_k = k
    return best_k or 2, models.get(best_k or 2)


def _select_k_silhouette(z: np.ndarray, k_candidates=(2, 3, 4)):
    """Fit GMM for each k, return best k by silhouette (higher is better)."""
    best_k, best_sil = None, -1.0
    models = {}
    for k in k_candidates:
        if z.shape[0] < k:
            continue
        gmm = GaussianMixture(n_components=k, random_state=42, n_init=3)
        labels = gmm.fit_predict(z)
        sil = silhouette_score(z, labels)
        models[k] = gmm
        if sil > best_sil:
            best_sil = sil
            best_k = k
    return best_k or 2, models.get(best_k or 2)


def cluster_gmm(z: np.ndarray, k: int = None, k_candidates=(2, 3, 4), select_by: str = "bic"):
    """
    Fit GMM on z (n_samples, d). If k is None, select k by BIC or silhouette.
    Returns: labels (n_samples,), centers (k, d), best_k, optional GMM and metrics.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("z must be 2D (n_samples, d)")

    if k is not None:
        if z.shape[0] < k:
            k = max(2, min(k, z.shape[0]))
        gmm = GaussianMixture(n_components=k, random_state=42, n_init=3)
        labels = gmm.fit_predict(z)
        centers = gmm.means_
        best_k = k
        bic = gmm.bic(z)
        sil = silhouette_score(z, labels) if len(np.unique(labels)) > 1 else 0.0
        return labels, centers, best_k, {"bic": bic, "silhouette": sil, "gmm": gmm}

    if select_by == "silhouette":
        best_k, gmm = _select_k_silhouette(z, k_candidates)
    else:
        best_k, gmm = _select_k_bic(z, k_candidates)

    labels = gmm.predict(z)
    centers = gmm.means_
    bic = gmm.bic(z)
    sil = silhouette_score(z, labels) if len(np.unique(labels)) > 1 else 0.0
    return labels, centers, best_k, {"bic": bic, "silhouette": sil, "gmm": gmm}


def assign_to_subtype(z_new: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assign each row of z_new (n, d) to nearest center. Returns subtype indices (n,)."""
    z_new = np.asarray(z_new)
    centers = np.asarray(centers)
    dists = np.linalg.norm(z_new[:, None, :] - centers[None, :, :], axis=2)
    return np.argmin(dists, axis=1)


def cluster_and_export(
    z_brain: np.ndarray,
    subject_ids: list,
    output_dir: str = None,
    k: int = None,
    k_candidates=(2, 3, 4),
    select_by: str = "bic",
):
    """
    Run GMM clustering on z_brain, optionally export centers and subject->subtype map.
    z_brain: (n_subjects, d). subject_ids: list of length n_subjects.
    Returns: labels, centers, best_k, metrics dict.
    """
    labels, centers, best_k, metrics = cluster_gmm(
        z_brain, k=k, k_candidates=k_candidates, select_by=select_by
    )
    result = {
        "labels": labels,
        "centers": centers.tolist(),
        "k": best_k,
        "bic": float(metrics["bic"]),
        "silhouette": float(metrics["silhouette"]),
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "subtype_centers.json", "w") as f:
            json.dump({"k": best_k, "centers": result["centers"]}, f, indent=2)
        import csv
        with open(out / "subject_subtypes.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["subject_id", "subtype_id"])
            for sid, lab in zip(subject_ids, labels):
                w.writerow([sid, int(lab)])
    return result
