"""
Full Part 1 statistics pipeline: site disentanglement, stability, clinical, comparison table.
Accepts multiple methods (SD-BBCE, ablation variants, controls) and optional loading from
ablations output dir (--ablations_dir) for compatibility with ablation runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .site_disentangle import run_site_disentangle
from .stability import run_stability
from .clinical import run_clinical


def load_methods_from_ablations_dir(ablations_dir: str | Path) -> list[dict[str, Any]]:
    """
    Load method dicts from an ablation run that used --save_embeddings.
    Expects: ablations_dir / subject_site.csv (subject_id, site_idx) and
    ablations_dir / <variant_name> / z_brain.npy, labels.npy for each variant.
    Returns list of method dicts (name, z_brain, labels, subject_ids, site_idx) for use
    by run_site_disentangle, run_stability, run_clinical and the comparison table.
    """
    root = Path(ablations_dir)
    if not root.is_dir():
        return []
    manifest_path = root / "subject_site.csv"
    if not manifest_path.exists():
        return []
    manifest = pd.read_csv(manifest_path)
    if "subject_id" not in manifest.columns or "site_idx" not in manifest.columns:
        return []
    subject_ids = manifest["subject_id"].astype(str).tolist()
    site_idx = manifest["site_idx"].values

    methods = []
    for subdir in root.iterdir():
        if not subdir.is_dir() or subdir.name.startswith("."):
            continue
        z_path = subdir / "z_brain.npy"
        l_path = subdir / "labels.npy"
        if not z_path.exists() or not l_path.exists():
            continue
        z_brain = np.load(z_path)
        labels = np.load(l_path)
        if z_brain.shape[0] != len(subject_ids) or labels.shape[0] != len(subject_ids):
            continue
        methods.append({
            "name": subdir.name,
            "z_brain": z_brain,
            "labels": labels,
            "subject_ids": subject_ids,
            "site_idx": site_idx,
        })
    return methods


def build_comparison_table(
    site_results: list[dict],
    stability_results: list[dict],
    clinical_results: list[dict],
) -> list[dict[str, Any]]:
    """Build one row per method for table_comparison_methods.csv (§1.5.4)."""
    by_method = {}
    for r in site_results:
        by_method[r["method"]] = {"site_classifier_accuracy": r.get("site_classifier_accuracy"), "subtype_site_p_value": r.get("subtype_site_p_value")}
    for r in stability_results:
        if r["method"] not in by_method:
            by_method[r["method"]] = {}
        by_method[r["method"]]["bootstrap_jaccard_mean"] = r.get("bootstrap_jaccard_mean")
        by_method[r["method"]]["loso_ari_mean"] = r.get("loso_ari_mean")
    for r in clinical_results:
        if r["method"] not in by_method:
            by_method[r["method"]] = {}
        by_method[r["method"]]["mean_pairwise_cohens_d"] = r.get("mean_pairwise_cohens_d")

    rows = []
    for method, vals in by_method.items():
        row = {"method": method, **vals}
        rows.append(row)
    return rows


def run_full_statistics(
    methods: list[dict[str, Any]],
    output_dir: str | Path,
    phenotypic_df: pd.DataFrame | None = None,
    behavior_columns: list[str] | None = None,
    subject_id_col: str = "subject_id",
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Run site disentanglement, stability, and clinical modules on methods;
    write tables and report. methods: list of dicts with name, z_brain (optional), labels, subject_ids, site_idx.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    site_results = run_site_disentangle(methods, random_state=random_state)
    stability_results = run_stability(methods, n_bootstrap=n_bootstrap, random_state=random_state)
    clinical_results = run_clinical(
        methods, phenotypic_df, behavior_columns or [], subject_id_col=subject_id_col
    )

    # Table: site disentanglement
    with open(output_dir / "table_site_disentanglement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "site_classifier_accuracy", "subtype_site_p_value", "reject_independence"], extrasaction="ignore")
        w.writeheader()
        w.writerows(site_results)

    # Table: stability
    stab_rows = []
    for r in stability_results:
        row = {"method": r["method"], "bootstrap_jaccard_mean": r.get("bootstrap_jaccard_mean"), "bootstrap_jaccard_std": r.get("bootstrap_jaccard_std"), "loso_ari_mean": r.get("loso_ari_mean")}
        stab_rows.append(row)
    with open(output_dir / "table_stability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "bootstrap_jaccard_mean", "bootstrap_jaccard_std", "loso_ari_mean"], extrasaction="ignore")
        w.writeheader()
        w.writerows(stab_rows)

    # Table: comparison (all metrics per method)
    comparison_rows = build_comparison_table(site_results, stability_results, clinical_results)
    comp_fieldnames = ["method", "site_classifier_accuracy", "subtype_site_p_value", "bootstrap_jaccard_mean", "loso_ari_mean", "mean_pairwise_cohens_d"]
    with open(output_dir / "table_comparison_methods.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=comp_fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(comparison_rows)

    # Clinical descriptives (first method that has them)
    for r in clinical_results:
        if r.get("descriptives") is not None and not r["descriptives"].empty:
            r["descriptives"].to_csv(output_dir / "table_clinical_by_subtype.csv", index=False)
            break

    def _to_native(obj):
        if obj is None or isinstance(obj, (bool, str, int)):
            return obj
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_native(x) for x in obj]
        return obj

    report = {
        "n_methods": len(methods),
        "site_disentangle": _to_native(site_results),
        "stability": [{"method": r["method"], "bootstrap_jaccard_mean": r.get("bootstrap_jaccard_mean"), "loso_ari_mean": r.get("loso_ari_mean")} for r in stability_results],
        "clinical_mean_cohens_d": [{"method": r["method"], "mean_pairwise_cohens_d": r.get("mean_pairwise_cohens_d")} for r in clinical_results],
    }
    report = _to_native(report)
    with open(output_dir / "report_part1.json", "w") as f:
        json.dump(report, f, indent=2)

    return report


def main():
    p = argparse.ArgumentParser(description="Part 1 full statistics pipeline (ablation-compatible)")
    p.add_argument("--ablations_dir", type=str, default=None,
                   help="Load methods from ablation run (--save_embeddings); each variant = one method")
    p.add_argument("--z_brain", type=str, default=None, help="Path to z_brain.npy (single main method)")
    p.add_argument("--labels", type=str, default=None, help="Path to labels.npy")
    p.add_argument("--subject_site", type=str, default=None, help="Path to subject_site.csv (subject_id, site_idx)")
    p.add_argument("--phenotypic", type=str, default=None, help="Path to phenotypic CSV for clinical")
    p.add_argument("--behavior_columns", type=str, default="FIQ,VIQ,PIQ", help="Comma-separated columns for clinical")
    p.add_argument("--subject_id_col", type=str, default="subject_id")
    p.add_argument("--output_dir", type=str, default="results/part1_statistics")
    p.add_argument("--bootstrap_reps", type=int, default=100)
    p.add_argument("--random_state", type=int, default=42)
    args = p.parse_args()

    methods = []
    if args.ablations_dir:
        methods = load_methods_from_ablations_dir(args.ablations_dir)
        if not methods:
            print("No methods loaded from ablations_dir; check subject_site.csv and variant subdirs with z_brain.npy, labels.npy")
            return
        print(f"Loaded {len(methods)} methods from {args.ablations_dir}")
    elif args.z_brain and args.labels and args.subject_site:
        z_brain = np.load(args.z_brain)
        labels = np.load(args.labels)
        manifest = pd.read_csv(args.subject_site)
        subject_ids = manifest["subject_id"].astype(str).tolist()
        site_idx = manifest["site_idx"].values
        if z_brain.shape[0] != len(subject_ids) or labels.shape[0] != len(subject_ids):
            print("Length mismatch between z_brain, labels, and subject_site")
            return
        methods = [{"name": "SD_BBCE", "z_brain": z_brain, "labels": labels, "subject_ids": subject_ids, "site_idx": site_idx}]
    else:
        print("Provide either --ablations_dir or (--z_brain, --labels, --subject_site)")
        return

    phenotypic_df = pd.read_csv(args.phenotypic) if args.phenotypic and Path(args.phenotypic).exists() else None
    behavior_cols = [c.strip() for c in args.behavior_columns.split(",") if c.strip()]

    run_full_statistics(
        methods,
        args.output_dir,
        phenotypic_df=phenotypic_df,
        behavior_columns=behavior_cols,
        subject_id_col=args.subject_id_col,
        n_bootstrap=args.bootstrap_reps,
        random_state=args.random_state,
    )
    print(f"Wrote tables and report to {args.output_dir}")


if __name__ == "__main__":
    main()
