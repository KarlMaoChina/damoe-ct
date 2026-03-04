"""
Minimal training script for Part 1 SD-BBCE.
Best-practice defaults from plan §5; supports one-epoch or few-step smoke run.
"""
import argparse
import torch
from torch.utils.data import DataLoader
from .dataset import SubtypingDataset
from .model import SD_BBCE
from .losses import sd_bbce_loss


def get_args():
    p = argparse.ArgumentParser(description="SD-BBCE training (Part 1)")
    p.add_argument("--mock", action="store_true", help="Use mock data")
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--num_rois", type=int, default=10)
    p.add_argument("--num_behav_dims", type=int, default=5)
    p.add_argument("--data_path", type=str, default=None)
    p.add_argument("--labels_path", type=str, default=None)
    p.add_argument("--behavior_columns", type=str, default="FIQ,VIQ,PIQ", help="Comma-separated phenotypic columns")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=1, help="1 for smoke test")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=64, help="Embedding dim")
    p.add_argument("--d_prime", type=int, default=32, help="Projection dim for contrastive")
    p.add_argument("--num_layers", type=int, default=2, help="Transformer layers (sensitivity)")
    p.add_argument("--nhead", type=int, default=4, help="Attention heads (sensitivity)")
    p.add_argument("--lambda_site", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--no_hsic", action="store_true", help="Ablation: set lambda_site=0 (no site disentanglement)")
    p.add_argument("--brain_only", action="store_true", help="Ablation: no contrastive loss (brain-only encoder)")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--max_steps", type=int, default=None, help="If set, run at most this many steps per epoch (smoke)")
    return p.parse_args()


def main():
    args = get_args()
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
    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        drop_last=False,
    )

    num_rois = dataset.num_rois
    num_behav = dataset.num_behav_dims
    model = SD_BBCE(
        num_rois=num_rois,
        behav_dim=num_behav,
        d=args.d,
        d_prime=args.d_prime,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=256,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            x = batch["x"].to(device)
            x_behav = batch["x_behav"].to(device)
            site_idx = batch["site_idx"].to(device)
            has_behavior = batch["has_behavior"].to(device)

            out = model(x, x_behav)
            lambda_site = 0.0 if args.no_hsic else args.lambda_site
            loss_dict = sd_bbce_loss(
                out["z_brain"],
                out["z_behav"],
                out["v_brain"],
                out["v_behav"],
                site_idx,
                has_behavior,
                lambda_site=lambda_site,
                temperature=args.temperature,
                use_contrastive=not args.brain_only,
            )
            optimizer.zero_grad()
            loss_dict["total"].backward()
            optimizer.step()
            step += 1
            if args.max_steps is not None and step >= args.max_steps:
                break
        if args.max_steps is not None and step >= args.max_steps:
            break

    print(f"Done: {step} steps, final loss = {loss_dict['total'].item():.4f}")
    return model, dataset


if __name__ == "__main__":
    main()
