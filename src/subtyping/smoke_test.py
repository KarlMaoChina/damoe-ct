"""
Smoke test for Part 1 SD-BBCE: mock data -> forward/backward -> clustering.
No real data or full training. Run: python -m src.subtyping.smoke_test
"""
import torch
from .dataset import SubtypingDataset
from .model import SD_BBCE
from .losses import sd_bbce_loss
from .clustering import cluster_gmm, cluster_and_export
import numpy as np


def test_smoke():
    device = torch.device("cpu")
    B, N, m = 20, 10, 5
    num_sites = 3

    # 1. Mock dataset
    dataset = SubtypingDataset(
        mock_data=True,
        num_samples=B,
        num_rois=N,
        num_behav_dims=m,
        sites=["S1", "S2", "S3"],
    )
    assert len(dataset) == B
    sample = dataset[0]
    assert sample["x"].shape == (N, N)
    assert sample["x_behav"].shape == (m,)
    assert sample["has_behavior"] is True

    # 2. Model
    model = SD_BBCE(
        num_rois=N,
        behav_dim=m,
        d=32,
        d_prime=16,
        num_layers=2,
        dim_feedforward=128,
    ).to(device)

    # 3. One batch forward
    x = torch.stack([dataset[i]["x"] for i in range(B)])
    x_behav = torch.stack([dataset[i]["x_behav"] for i in range(B)])
    site_idx = torch.stack([dataset[i]["site_idx"] for i in range(B)])
    has_behavior = torch.tensor([dataset[i]["has_behavior"] for i in range(B)], dtype=torch.bool)

    out = model(x, x_behav)
    assert out["z_brain"].shape == (B, 32)
    assert out["z_behav"].shape == (B, 32)
    assert out["v_brain"].shape == (B, 16)
    assert out["v_behav"].shape == (B, 16)

    # 4. Loss and backward
    loss_dict = sd_bbce_loss(
        out["z_brain"], out["z_behav"], out["v_brain"], out["v_behav"],
        site_idx, has_behavior, lambda_site=0.2, temperature=0.07,
    )
    loss_dict["total"].backward()

    # 5. Clustering on embeddings (use z_brain after one forward)
    z = out["z_brain"].detach().cpu().numpy()
    labels, centers, best_k, metrics = cluster_gmm(z, k=None, k_candidates=(2, 3, 4), select_by="bic")
    assert labels.shape == (B,)
    assert centers.shape[0] == best_k
    assert centers.shape[1] == 32
    assert "bic" in metrics and "silhouette" in metrics

    # Also test on random embeddings (no model)
    z_rand = np.random.randn(20, 32).astype(np.float32)
    labels2, centers2, k2, _ = cluster_gmm(z_rand, k=2)
    assert labels2.shape == (20,)
    assert centers2.shape == (2, 32)

    # 6. Control A style: PCA + k-means on random behavior (optional)
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    X_behav = np.random.randn(20, 5).astype(np.float32)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_behav)
    km = KMeans(n_clusters=2, random_state=42)
    lab_a = km.fit_predict(X_pca)
    assert lab_a.shape == (20,)

    # cluster_and_export (no export dir)
    result = cluster_and_export(z, [f"sub-{i}" for i in range(B)], output_dir=None)
    assert "labels" in result and "centers" in result and result["k"] in (2, 3, 4)

    print("Smoke test passed.")
    return True


if __name__ == "__main__":
    test_smoke()
