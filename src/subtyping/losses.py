"""
SD-BBCE losses: InfoNCE (brain-behavior contrastive) + HSIC (site disentanglement).
Reuses hsic_loss from src.utils.losses.
"""
import torch
import torch.nn.functional as F
from src.utils.losses import hsic_loss as _hsic_loss


def info_nce_loss(v_brain, v_behav, has_behavior, temperature: float = 0.07):
    """
    Symmetric InfoNCE on (v_brain, v_behav). Only samples with has_behavior=True
    contribute to the contrastive loss (in-batch negatives).
    v_brain, v_behav: (B, d'), L2-normalize before use for stability.
    has_behavior: (B,) boolean tensor.
    """
    B = v_brain.shape[0]
    if has_behavior.sum() == 0:
        return torch.tensor(0.0, device=v_brain.device)

    v_brain = F.normalize(v_brain, p=2, dim=1)
    v_behav = F.normalize(v_behav, p=2, dim=1)
    logits_bb = (v_brain @ v_behav.T) / temperature  # (B, B)

    # For each row i with has_behavior: loss_i = -log(exp(logits_bb[i,i]) / sum_j exp(logits_bb[i,j]))
    log_probs = F.log_softmax(logits_bb, dim=1)
    labels = torch.arange(B, device=v_brain.device)
    nll = F.nll_loss(log_probs, labels, reduction="none")

    valid = has_behavior.float()
    if valid.sum() < 1:
        return torch.tensor(0.0, device=v_brain.device)
    loss_b2b = (nll * valid).sum() / (valid.sum() + 1e-8)

    # Symmetric: from behavior to brain
    log_probs_behav = F.log_softmax(logits_bb.T, dim=1)  # (B, B)
    nll_behav = F.nll_loss(log_probs_behav, labels, reduction="none")
    loss_b2b_sym = (nll_behav * valid).sum() / (valid.sum() + 1e-8)

    return (loss_b2b + loss_b2b_sym) / 2.0


def sd_bbce_loss(
    z_brain,
    z_behav,
    v_brain,
    v_behav,
    site_idx,
    has_behavior,
    lambda_site: float = 0.2,
    temperature: float = 0.07,
    use_contrastive: bool = True,
):
    """
    L = L_contrast + lambda_site * L_HSIC(z_brain, site_idx).
    Optional recon terms not included by default.
    For ablations: set use_contrastive=False for brain-only (no behavior anchor);
    set lambda_site=0 for w/o HSIC (no site disentanglement).
    """
    L_contrast = (
        info_nce_loss(v_brain, v_behav, has_behavior, temperature=temperature)
        if use_contrastive
        else torch.tensor(0.0, device=z_brain.device)
    )
    L_hsic = _hsic_loss(z_brain, site_idx)
    total = L_contrast + lambda_site * L_hsic
    return {
        "total": total,
        "contrast": L_contrast,
        "hsic": L_hsic,
    }
