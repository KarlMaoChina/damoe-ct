"""
Site disentanglement validation (§1.5.1): site classifier accuracy,
subtype × site contingency (Fisher/chi²), optional UMAP.
Compatible with multiple methods (SD-BBCE, ablation variants, controls).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


def site_classifier_accuracy(
    z_brain: np.ndarray,
    site_idx: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
) -> float:
    """
    Train MLP(z_brain → site), report test accuracy.
    Lower = better site disentanglement. Used for methods that have z_brain.
    """
    z_brain = np.asarray(z_brain, dtype=np.float64)
    site_idx = np.asarray(site_idx, dtype=np.int32)
    if z_brain.shape[0] != site_idx.shape[0]:
        raise ValueError("z_brain and site_idx length mismatch")
    n_sites = len(np.unique(site_idx))
    if n_sites < 2:
        return 0.0
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            z_brain, site_idx, test_size=test_size, stratify=site_idx, random_state=random_state
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            z_brain, site_idx, test_size=test_size, random_state=random_state
        )
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=random_state)
    clf.fit(X_train, y_train)
    return float(accuracy_score(y_test, clf.predict(X_test)))


def subtype_site_contingency(
    subtype_labels: np.ndarray,
    site_idx: np.ndarray,
    use_fisher: bool = True,
) -> dict[str, Any]:
    """
    Contingency table subtype × site; test independence (Fisher or chi²).
    Returns dict with contingency table, statistic, p_value, reject_independence.
    """
    subtype_labels = np.asarray(subtype_labels, dtype=np.int32)
    site_idx = np.asarray(site_idx, dtype=np.int32)
    if len(subtype_labels) != len(site_idx):
        raise ValueError("subtype_labels and site_idx length mismatch")
    # Build contingency table: rows = subtype, cols = site
    k = int(subtype_labels.max()) + 1
    s = int(site_idx.max()) + 1
    table = np.zeros((k, s), dtype=np.int64)
    for i in range(len(subtype_labels)):
        table[int(subtype_labels[i]), int(site_idx[i])] += 1
    if table.size == 0 or table.sum() < 2:
        return {
            "contingency_table": table.tolist(),
            "statistic": float("nan"),
            "p_value": float("nan"),
            "reject_independence": False,
        }
    if use_fisher and table.size == 4 and table.min() >= 0:
        try:
            stat, p = fisher_exact(table)
            return {
                "contingency_table": table.tolist(),
                "statistic": float(stat),
                "p_value": float(p),
                "reject_independence": p < 0.05,
            }
        except Exception:
            pass
    try:
        chi2, p, dof, expected = chi2_contingency(table)
        return {
            "contingency_table": table.tolist(),
            "statistic": float(chi2),
            "p_value": float(p),
            "reject_independence": p < 0.05,
        }
    except Exception:
        return {
            "contingency_table": table.tolist(),
            "statistic": float("nan"),
            "p_value": float("nan"),
            "reject_independence": False,
        }


def run_site_disentangle(
    methods: list[dict[str, Any]],
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """
    For each method in methods (each has name, optional z_brain, labels, site_idx, subject_ids),
    compute site classifier accuracy (if z_brain present) and subtype×site contingency.
    Returns list of dicts with method_name, site_classifier_accuracy (or None), subtype_site_p_value, etc.
    """
    results = []
    for m in methods:
        name = m.get("name", "unknown")
        z_brain = m.get("z_brain")
        labels = m.get("labels")
        site_idx = m.get("site_idx")
        if site_idx is None or labels is None:
            results.append({
                "method": name,
                "site_classifier_accuracy": None,
                "subtype_site_p_value": None,
                "reject_independence": None,
            })
            continue
        site_idx = np.asarray(site_idx)
        labels = np.asarray(labels)
        site_acc = None
        if z_brain is not None:
            site_acc = site_classifier_accuracy(
                np.asarray(z_brain), site_idx, random_state=random_state
            )
        cont = subtype_site_contingency(labels, site_idx, use_fisher=True)
        results.append({
            "method": name,
            "site_classifier_accuracy": site_acc,
            "subtype_site_p_value": cont["p_value"],
            "reject_independence": cont["reject_independence"],
        })
    return results
