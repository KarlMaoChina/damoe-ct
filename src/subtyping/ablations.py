"""
Part 1 (SD-BBCE) ablation and sensitivity analysis for thesis.
Runs ablation variants (full, w/o HSIC, brain-only) and sensitivity over
lambda_site, temperature, d, d_prime, k (GMM), num_layers, nhead.
Outputs tables for Methods/Results (04-plan-2026.md §1.5.4, §2.4.4).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from . import clustering
from .dataset import SubtypingDataset
from .losses import sd_bbce_loss
from .model import SD_BBCE


# --- Part 1 ablation variants (thesis §1.5.4, comparison with controls) ---
PART1_ABLATION_CONFIGS = [
    {
        "name": "full",
        "no_hsic": False,
        "brain_only": False,
        "lambda_site": 0.2,
        "temperature": 0.07,
        "d": 64,
        "d_prime": 32,
        "num_layers": 2,
        "nhead": 4,
    },
    {
        "name": "w/o_HSIC",
        "no_hsic": True,
        "brain_only": False,
        "lambda_site": 0.0,
        "temperature": 0.07,
        "d": 64,
        "d_prime": 32,
        "num_layers": 2,
        "nhead": 4,
    },
    {
        "name": "brain_only",
        "no_hsic": False,
        "brain_only": True,
        "lambda_site": 0.2,
        "temperature": 0.07,
        "d": 64,
        "d_prime": 32,
        "num_layers": 2,
        "nhead": 4,
    },
    {
        "name": "brain_only_w/o_HSIC",
        "no_hsic": True,
        "brain_only": True,
        "lambda_site": 0.0,
        "temperature": 0.07,
        "d": 64,
        "d_prime": 32,
        "num_layers": 2,
        "nhead": 4,
    },
]

# --- Part 1 sensitivity grid (thesis: report robustness to hyperparams) ---
PART1_SENSITIVITY_LAMBDA_SITE = [0.0, 0.1, 0.2, 0.5, 1.0]
PART1_SENSITIVITY_TEMPERATURE = [0.05, 0.07, 0.1]
PART1_SENSITIVITY_D = [32, 64, 128]
PART1_SENSITIVITY_D_PRIME = [16, 32, 64]
PART1_SENSITIVITY_K_CANDIDATES = (2, 3, 4)


def site_classifier_accuracy(
    z_brain: np.ndarray,
    site_idx: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
    max_sites: int = 50,
) -> float:
    """
    Train a small MLP to predict site from z_brain; report test accuracy.
    Used for site-disentanglement validation (lower = better disentanglement).
    """
    z_brain = np.asarray(z_brain, dtype=np.float64)
    site_idx = np.asarray(site_idx, dtype=np.int32)
    if z_brain.shape[0] != site_idx.shape[0]:
        raise ValueError("z_brain and site_idx length mismatch")
    n_sites = len(np.unique(site_idx))
    if n_sites < 2:
        return 0.0
    if n_sites > max_sites:
        # Too many sites: use 80% train and report accuracy on 20% (same split logic)
        pass
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            z_brain, site_idx, test_size=test_size, stratify=site_idx, random_state=random_state
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            z_brain, site_idx, test_size=test_size, random_state=random_state
        )
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=random_state)
    clf.fit(X_train, y_train)
    return float(accuracy_score(y_test, clf.predict(X_test)))


def run_one_training(
    config: dict[str, Any],
    dataset: SubtypingDataset,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    max_steps: int | None = None,
) -> tuple[torch.nn.Module, dict[str, float]]:
    """
    Train SD-BBCE with the given ablation/sensitivity config.
    Returns (model, final_loss_dict).
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        drop_last=False,
    )
    num_rois = dataset.num_rois
    num_behav = dataset.num_behav_dims
    model = SD_BBCE(
        num_rois=num_rois,
        behav_dim=num_behav,
        d=config["d"],
        d_prime=config["d_prime"],
        num_layers=config.get("num_layers", 2),
        nhead=config.get("nhead", 4),
        dim_feedforward=256,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    step = 0
    final_loss = {}
    for _ in range(epochs):
        for batch in loader:
            x = batch["x"].to(device)
            x_behav = batch["x_behav"].to(device)
            site_idx = batch["site_idx"].to(device)
            has_behavior = batch["has_behavior"].to(device)
            out = model(x, x_behav)
            lambda_site = 0.0 if config.get("no_hsic") else config.get("lambda_site", 0.2)
            loss_dict = sd_bbce_loss(
                out["z_brain"],
                out["z_behav"],
                out["v_brain"],
                out["v_behav"],
                site_idx,
                has_behavior,
                lambda_site=lambda_site,
                temperature=config.get("temperature", 0.07),
                use_contrastive=not config.get("brain_only", False),
            )
            optimizer.zero_grad()
            loss_dict["total"].backward()
            optimizer.step()
            step += 1
            final_loss = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
            if max_steps is not None and step >= max_steps:
                break
        if max_steps is not None and step >= max_steps:
            break
    return model, final_loss


def get_embeddings(
    model: torch.nn.Module,
    dataset: SubtypingDataset,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return z_brain (n, d), subject_ids, site_idx (n,) for all samples."""
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    z_list, ids_list, site_list = [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            out = model(x, batch["x_behav"].to(device))
            z_list.append(out["z_brain"].cpu().numpy())
            ids_list.extend(batch["subject_id"])
            site_list.append(batch["site_idx"].numpy())
    z_brain = np.concatenate(z_list, axis=0)
    site_idx = np.concatenate(site_list, axis=0)
    return z_brain, ids_list, site_idx


def run_one_config(
    config: dict[str, Any],
    dataset: SubtypingDataset,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 32,
    max_steps: int | None = None,
    k_candidates: tuple[int, ...] = (2, 3, 4),
    compute_site_acc: bool = True,
    save_embeddings_dir: Path | str | None = None,
) -> dict[str, Any]:
    """
    Train with config, compute embeddings, site classifier accuracy, and clustering metrics.
    If save_embeddings_dir is set, saves z_brain.npy, labels.npy per variant and shared subject_site.csv
    for use by the statistics pipeline (run_full_statistics --ablations_dir).
    Returns a flat dict suitable for a single table row.
    """
    model, final_loss = run_one_training(
        config, dataset, device, epochs=epochs, batch_size=batch_size, max_steps=max_steps
    )
    z_brain, subject_ids, site_idx = get_embeddings(model, dataset, device, batch_size=batch_size)
    labels, centers, best_k, metrics = clustering.cluster_gmm(
        z_brain, k=None, k_candidates=k_candidates, select_by="bic"
    )
    if save_embeddings_dir:
        out = Path(save_embeddings_dir)
        variant_name = config.get("name", "custom").replace("/", "_")
        (out / variant_name).mkdir(parents=True, exist_ok=True)
        np.save(out / variant_name / "z_brain.npy", z_brain)
        np.save(out / variant_name / "labels.npy", labels)
        # Shared manifest (same subject order as embeddings)
        import csv as csv_module
        manifest_path = out / "subject_site.csv"
        if not manifest_path.exists():
            with open(manifest_path, "w", newline="") as f:
                w = csv_module.writer(f)
                w.writerow(["subject_id", "site_idx"])
                for sid, s in zip(subject_ids, site_idx):
                    w.writerow([sid, int(s)])
    row = {
        "name": config.get("name", "custom"),
        "lambda_site": config.get("lambda_site", 0.2),
        "temperature": config.get("temperature", 0.07),
        "d": config.get("d", 64),
        "d_prime": config.get("d_prime", 32),
        "num_layers": config.get("num_layers", 2),
        "nhead": config.get("nhead", 4),
        "final_loss_total": final_loss.get("total", float("nan")),
        "final_loss_contrast": final_loss.get("contrast", float("nan")),
        "final_loss_hsic": final_loss.get("hsic", float("nan")),
    }
    if compute_site_acc:
        try:
            row["site_classifier_accuracy"] = site_classifier_accuracy(z_brain, site_idx)
        except Exception:
            row["site_classifier_accuracy"] = float("nan")
    row["best_k"] = best_k
    row["bic"] = float(metrics["bic"])
    row["silhouette"] = float(metrics["silhouette"])
    return row


def run_ablations(
    dataset: SubtypingDataset,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 32,
    max_steps: int | None = None,
    k_candidates: tuple[int, ...] = (2, 3, 4),
    save_embeddings_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run all Part 1 ablation variants and return list of result rows."""
    results = []
    for config in PART1_ABLATION_CONFIGS:
        row = run_one_config(
            config, dataset, device,
            epochs=epochs, batch_size=batch_size, max_steps=max_steps,
            k_candidates=k_candidates, compute_site_acc=True,
            save_embeddings_dir=save_embeddings_dir,
        )
        results.append(row)
    return results


def run_sensitivity(
    dataset: SubtypingDataset,
    device: torch.device,
    which: str = "lambda_site",
    epochs: int = 10,
    batch_size: int = 32,
    max_steps: int | None = None,
    k_candidates: tuple[int, ...] = (2, 3, 4),
) -> list[dict[str, Any]]:
    """
    Run sensitivity over one dimension. which in ('lambda_site', 'temperature', 'd', 'd_prime', 'num_layers', 'nhead').
    """
    base = {
        "name": f"sens_{which}",
        "no_hsic": False,
        "brain_only": False,
        "lambda_site": 0.2,
        "temperature": 0.07,
        "d": 64,
        "d_prime": 32,
        "num_layers": 2,
        "nhead": 4,
    }
    if which == "lambda_site":
        values = PART1_SENSITIVITY_LAMBDA_SITE
        key = "lambda_site"
    elif which == "temperature":
        values = PART1_SENSITIVITY_TEMPERATURE
        key = "temperature"
    elif which == "d":
        values = PART1_SENSITIVITY_D
        key = "d"
    elif which == "d_prime":
        values = PART1_SENSITIVITY_D_PRIME
        key = "d_prime"
    elif which == "num_layers":
        values = [1, 2, 3]
        key = "num_layers"
    elif which == "nhead":
        values = [2, 4, 8]
        key = "nhead"
    else:
        raise ValueError("which must be one of lambda_site, temperature, d, d_prime, num_layers, nhead")
    results = []
    for v in values:
        config = {**base, "name": f"{which}={v}", key: v}
        if key == "lambda_site" and v == 0.0:
            config["no_hsic"] = True
        row = run_one_config(
            config, dataset, device,
            epochs=epochs, batch_size=batch_size, max_steps=max_steps,
            k_candidates=k_candidates, compute_site_acc=True,
        )
        row["sensitivity_param"] = which
        row["sensitivity_value"] = v
        results.append(row)
    return results


def write_results_table(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write list of result dicts to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Part 1 SD-BBCE ablations and sensitivity for thesis")
    p.add_argument("--mode", choices=["ablations", "sensitivity", "both"], default="ablations")
    p.add_argument("--sensitivity_param", type=str, default="lambda_site",
                   help="When mode=sensitivity: lambda_site, temperature, d, d_prime, num_layers, nhead")
    p.add_argument("--mock", action="store_true", help="Use mock data")
    p.add_argument("--num_samples", type=int, default=200)
    p.add_argument("--num_rois", type=int, default=116)
    p.add_argument("--num_behav_dims", type=int, default=5)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--labels_path", type=str, default=None)
    p.add_argument("--behavior_columns", type=str, default="FIQ,VIQ,PIQ")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_steps", type=int, default=None, help="Cap steps per run (quick sanity check)")
    p.add_argument("--output_dir", type=str, default="results/ablations")
    p.add_argument("--save_embeddings", action="store_true",
                   help="Save per-variant z_brain.npy, labels.npy and shared subject_site.csv for statistics pipeline")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    behavior_cols = [c.strip() for c in args.behavior_columns.split(",") if c.strip()]
    dataset = SubtypingDataset(
        mock_data=args.mock or (args.data_path is None),
        num_samples=args.num_samples,
        num_rois=args.num_rois,
        num_behav_dims=args.num_behav_dims,
        data_path=args.data_path,
        labels_path=args.labels_path,
        behavior_columns=behavior_cols if not args.mock else None,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_candidates = PART1_SENSITIVITY_K_CANDIDATES

    save_emb_dir = str(out_dir) if args.save_embeddings else None
    all_rows = []
    if args.mode in ("ablations", "both"):
        all_rows.extend(run_ablations(
            dataset, device,
            epochs=args.epochs, batch_size=args.batch_size, max_steps=args.max_steps,
            k_candidates=k_candidates, save_embeddings_dir=save_emb_dir,
        ))
    if args.mode in ("sensitivity", "both"):
        sens_rows = run_sensitivity(
            dataset, device, which=args.sensitivity_param,
            epochs=args.epochs, batch_size=args.batch_size, max_steps=args.max_steps,
            k_candidates=k_candidates,
        )
        all_rows.extend(sens_rows)

    write_results_table(all_rows, out_dir / "part1_ablations_sensitivity.csv")
    with open(out_dir / "part1_ablations_sensitivity_report.json", "w") as f:
        json.dump({"n_runs": len(all_rows), "mode": args.mode}, f, indent=2)
    print(f"Wrote {len(all_rows)} rows to {out_dir}")


if __name__ == "__main__":
    main()
