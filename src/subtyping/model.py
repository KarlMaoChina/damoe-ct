"""
SD-BBCE: Site-Disentangled Brain-Behavior Contrastive Embedding.
Brain encoder (no-MoE backbone) + behavior MLP + projection heads for InfoNCE.
"""
import torch
import torch.nn as nn
from src.models.layers import ConnectomeTransformerBackboneNoMoE


class BehaviorEncoder(nn.Module):
    """Small MLP: x_behav (B, m) -> z_p_behav (B, d)."""

    def __init__(self, m: int, d: int, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 64]
        dims = [m] + list(hidden_dims) + [d]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
                layers.append(nn.LayerNorm(dims[i + 1]))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class ProjectionHead(nn.Module):
    """MLP projection: z (B, d) -> v (B, d_prime) for contrastive space."""

    def __init__(self, d: int, d_prime: int, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or min(d, d_prime * 2)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_prime),
        )

    def forward(self, z):
        return self.mlp(z)


class SD_BBCE(nn.Module):
    """
    Site-Disentangled Brain-Behavior Contrastive Embedding.
    - Brain encoder: ConnectomeTransformerBackboneNoMoE -> CLS token -> z_p_brain (B, d).
    - Behavior encoder: MLP -> z_p_behav (B, d).
    - Projection heads -> v_brain, v_behav (B, d') for InfoNCE.
    """

    def __init__(
        self,
        num_rois: int,
        behav_dim: int,
        d: int = 64,
        d_prime: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d = d
        self.num_rois = num_rois
        self.behav_dim = behav_dim

        self.brain_encoder = ConnectomeTransformerBackboneNoMoE(
            input_dim=num_rois,
            d_model=d,
            nhead=nhead,
            num_layers=num_layers,
            use_cls=True,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.behav_encoder = BehaviorEncoder(behav_dim, d, hidden_dims=[64, 64])
        self.proj_brain = ProjectionHead(d, d_prime)
        self.proj_behav = ProjectionHead(d, d_prime)

    def forward(self, x_conn, x_behav):
        """
        x_conn: (B, N, N) connectivity matrices.
        x_behav: (B, m) behavior vectors.
        Returns: z_brain (B, d), z_behav (B, d), v_brain (B, d'), v_behav (B, d').
        """
        h, _ = self.brain_encoder(x_conn, q=None)
        z_brain = h[:, 0, :]
        z_behav = self.behav_encoder(x_behav)
        v_brain = self.proj_brain(z_brain)
        v_behav = self.proj_behav(z_behav)
        return {
            "z_brain": z_brain,
            "z_behav": z_behav,
            "v_brain": v_brain,
            "v_behav": v_behav,
        }
