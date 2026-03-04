"""
Clinical interpretability (§1.5.3): descriptives by subtype, Cohen's d between subtypes.
Compatible with multiple methods; requires phenotypic_df and behavior_columns.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d between two groups."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return 0.0
    mx, my = np.nanmean(x), np.nanmean(y)
    sx = np.nanstd(x, ddof=1) if nx > 1 else 0.0
    sy = np.nanstd(y, ddof=1) if ny > 1 else 0.0
    sp = np.sqrt(((nx - 1) * sx * sx + (ny - 1) * sy * sy) / (nx + ny - 2)) if (nx + ny) > 2 else 1.0
    if sp == 0:
        return 0.0
    return float((mx - my) / sp)


def descriptives_by_subtype(
    subtype_labels: np.ndarray,
    phenotypic_df: pd.DataFrame,
    subject_ids: list[str],
    value_columns: list[str],
    subject_id_col: str = "subject_id",
) -> pd.DataFrame:
    """
    For each value column and each subtype, compute n, mean, std.
    phenotypic_df must have subject_id_col and value_columns; subject_ids align rows to subtype_labels.
    """
    subtype_labels = np.asarray(subtype_labels)
    if len(subtype_labels) != len(subject_ids):
        raise ValueError("subtype_labels and subject_ids length mismatch")
    if subject_id_col not in phenotypic_df.columns:
        return pd.DataFrame()
    ids_to_idx = {sid: i for i, sid in enumerate(subject_ids)}
    subtypes = sorted(np.unique(subtype_labels).astype(int))
    rows = []
    for col in value_columns:
        if col not in phenotypic_df.columns:
            continue
        for st in subtypes:
            mask = subtype_labels == st
            sids = [subject_ids[i] for i in range(len(subject_ids)) if mask[i]]
            vals = phenotypic_df.loc[phenotypic_df[subject_id_col].isin(sids), col].dropna()
            n = len(vals)
            mean = float(vals.mean()) if n else float("nan")
            std = float(vals.std()) if n > 1 else 0.0
            rows.append({"variable": col, "subtype": st, "n": n, "mean": mean, "std": std})
    return pd.DataFrame(rows)


def cohens_d_matrix(
    subtype_labels: np.ndarray,
    phenotypic_df: pd.DataFrame,
    subject_ids: list[str],
    value_columns: list[str],
    subject_id_col: str = "subject_id",
) -> dict[str, Any]:
    """
    For each continuous variable, compute pairwise Cohen's d between subtypes.
    Returns dict: variable -> (max_abs_d, matrix as list of lists).
    """
    subtype_labels = np.asarray(subtype_labels)
    if subject_id_col not in phenotypic_df.columns:
        return {}
    subtypes = sorted(np.unique(subtype_labels).astype(int))
    out = {}
    for col in value_columns:
        if col not in phenotypic_df.columns:
            continue
        subj_to_label = {}
        for i, sid in enumerate(subject_ids):
            if i < len(subtype_labels):
                subj_to_label[sid] = int(subtype_labels[i])
        df = phenotypic_df[[subject_id_col, col]].dropna()
        df = df[df[subject_id_col].isin(subj_to_label)]
        df["subtype"] = df[subject_id_col].map(subj_to_label)
        k = len(subtypes)
        mat = np.zeros((k, k))
        for i, si in enumerate(subtypes):
            for j, sj in enumerate(subtypes):
                if i == j:
                    mat[i, j] = 0.0
                    continue
                xi = df.loc[df["subtype"] == si, col].values
                xj = df.loc[df["subtype"] == sj, col].values
                mat[i, j] = _cohens_d(xi, xj)
        max_d = float(np.nanmax(np.abs(mat))) if mat.size else 0.0
        out[col] = {"max_abs_cohens_d": max_d, "matrix": mat.tolist()}
    return out


def run_clinical(
    methods: list[dict[str, Any]],
    phenotypic_df: pd.DataFrame | None,
    behavior_columns: list[str],
    subject_id_col: str = "subject_id",
) -> list[dict[str, Any]]:
    """
    For each method (name, labels, subject_ids), compute descriptives and mean pairwise Cohen's d
    if phenotypic_df and behavior_columns are provided. Returns list of result dicts.
    """
    results = []
    for m in methods:
        name = m.get("name", "unknown")
        labels = m.get("labels")
        subject_ids = m.get("subject_ids") or []
        if labels is None or len(subject_ids) != len(labels):
            results.append({"method": name, "descriptives": None, "mean_pairwise_cohens_d": None})
            continue
        labels = np.asarray(labels)
        descriptives = None
        mean_d = None
        if phenotypic_df is not None and behavior_columns and subject_ids:
            descriptives = descriptives_by_subtype(
                labels, phenotypic_df, subject_ids, behavior_columns, subject_id_col
            )
            cohens = cohens_d_matrix(
                labels, phenotypic_df, subject_ids, behavior_columns, subject_id_col
            )
            if cohens:
                mean_d = float(np.nanmean([v["max_abs_cohens_d"] for v in cohens.values()]))
        results.append({
            "method": name,
            "descriptives": descriptives,
            "mean_pairwise_cohens_d": mean_d,
        })
    return results
