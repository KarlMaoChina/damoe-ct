import torch
import torch.nn.functional as F
import numpy as np

def edl_loss(alpha, target, epoch_num, num_classes, annealing_step):
    """
    Evidential Deep Learning loss for classification.
    """
    # Sum of alphas
    S = torch.sum(alpha, dim=1, keepdim=True)
    
    # Expected probability p = alpha / S
    # target should be one-hot
    target_onehot = F.one_hot(target, num_classes).float()
    
    # Error loss: sum((y_ij - p_ij)^2) + Var(p_ij)
    # Simplified as the sum of variances of Dirichlet distribution
    A = torch.sum((target_onehot - (alpha / S)) ** 2, dim=1, keepdim=True)
    B = torch.sum(alpha * (S - alpha) / (S * S * (S + 1)), dim=1, keepdim=True)
    annealing_coef = min(1.0, epoch_num / annealing_step)
    
    # KL Divergence for regularization (towards uniform distribution)
    # alpha_tilde = target_onehot + (1 - target_onehot) * alpha
    # Standard EDL KL term
    alpha_hat = target_onehot + (1 - target_onehot) * alpha
    kl_loss = annealing_coef * kl_divergence(alpha_hat, num_classes)
    
    return torch.mean(A + B + kl_loss)

def kl_divergence(alpha, num_classes):
    ones = torch.ones([1, num_classes], dtype=torch.float32, device=alpha.device)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    sum_ones = torch.sum(ones, dim=1, keepdim=True)
    
    term1 = torch.lgamma(sum_alpha) - torch.lgamma(sum_ones) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True) + torch.sum(torch.lgamma(ones), dim=1, keepdim=True)
    term2 = torch.sum((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha)), dim=1, keepdim=True)
    
    return term1 + term2

def nig_loss(gamma, v, alpha, beta, target):
    """
    Normal-Inverse-Gamma (NIG) loss for evidential regression.
    gamma, v, alpha, beta: parameters of the NIG distribution.
    target: ground truth continuous values.
    """
    # Ensure stability
    v = v + 1e-6
    alpha = alpha + 1e-6
    beta = beta + 1e-6
    
    twoB_lambda = 2 * beta * (1 + v)
    
    # Negative Log Likelihood of Student-t distribution
    nll = 0.5 * torch.log(np.pi / v) \
        - alpha * torch.log(twoB_lambda) \
        + torch.lgamma(alpha) \
        - torch.lgamma(alpha + 0.5) \
        + (alpha + 0.5) * torch.log(twoB_lambda + v * (target - gamma) ** 2)
        
    return torch.mean(nll)

def nig_regularization(gamma, v, alpha, target):
    """
    Regularization for NIG regression to minimize evidence on incorrect predictions.
    """
    error = torch.abs(target - gamma)
    evidence = 2 * v + alpha
    return torch.mean(error * evidence)

def moe_balancing_loss(gate_logits):
    """
    Load balancing loss to prevent expert collapse.
    """
    if isinstance(gate_logits, list):
        # sum across layers
        loss = 0
        for gl in gate_logits:
            loss += moe_balancing_loss(gl)
        return loss / len(gate_logits)
        
    # gate_logits: (batch, n_tokens, num_experts)
    probs = F.softmax(gate_logits, dim=-1)
    
    # Mean probability per expert across tokens and batch
    # (num_experts,)
    avg_probs = torch.mean(probs.view(-1, probs.size(-1)), dim=0)
    
    # CV (Coefficient of Variation) loss or simply entropy
    # Here we use the variance of expert usage
    # loss = torch.var(avg_probs) / (torch.mean(avg_probs)**2 + 1e-6)
    
    # Or simplified load balance: dot product of avg usage and avg importance
    # Here we just use variance to keep it simple
    return torch.var(avg_probs)

def reconstruction_loss(x_recon, x_target, mask):
    """
    MSE loss only on masked positions.
    """
    # mask: 1 for kept, 0 for masked. We want to reconstruct where mask == 0.
    re_mask = 1 - mask
    diff = (x_recon - x_target) * re_mask
    loss = torch.sum(diff**2) / (torch.sum(re_mask) + 1e-6)
    return loss

def hsic_loss(features, labels):
    """
    Simplified HSIC (Hilbert-Schmidt Independence Criterion) loss 
    to penalize dependence between features and categorical labels (sites).
    """
    if features.shape[0] < 2:
        return torch.tensor(0.0, device=features.device, requires_grad=True)
        
    # Kernel for labels (site similarity)
    # labels are site indices. K_y[i,j] = 1 if site[i] == site[j] else 0
    # labels: (batch,)
    y_onehot = F.one_hot(labels).float()
    K_y = torch.mm(y_onehot, y_onehot.t())
    
    # Kernel for features (RBF)
    dist = torch.cdist(features, features)**2
    # Heuristic for sigma: median distance
    with torch.no_grad():
        sigma = torch.median(dist[dist > 0]) if (dist > 0).any() else 1.0
    K_x = torch.exp(-dist / (2 * sigma + 1e-6))
    
    # Centering matrix H = I - 1/n
    n = features.shape[0]
    H = torch.eye(n, device=features.device) - (1.0/n) * torch.ones((n, n), device=features.device)
    
    # HKxH = H @ K_x @ H
    HKxH = torch.mm(torch.mm(H, K_x), H)
    
    # HSIC ~ Tr(HKxH @ K_y)
    hsic = torch.trace(torch.mm(HKxH, K_y)) / ((n - 1)**2 + 1e-6)
    
    return hsic

class DaMoETotalLoss(torch.nn.Module):
    def __init__(self, num_classes=2, annealing_step=10, lambda_rec=1.0, lambda_moe=0.1, lambda_inv=0.1, lambda_reg=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.annealing_step = annealing_step
        self.lambda_rec = lambda_rec
        self.lambda_moe = lambda_moe
        self.lambda_inv = lambda_inv
        self.lambda_reg = lambda_reg

    def forward(self, outputs, targets, original_x, mask, site_labels, epoch, reg_targets=None):
        # EDL Classification Task Loss
        l_task = edl_loss(outputs['alpha'], targets, epoch, self.num_classes, self.annealing_step)
        
        # NIG Regression Task Loss (if labels available)
        l_reg = torch.tensor(0.0, device=targets.device)
        if reg_targets is not None:
            l_nig = nig_loss(outputs['gamma'], outputs['v'], outputs['alpha_reg'], outputs['beta'], reg_targets)
            l_reg_reg = nig_regularization(outputs['gamma'], outputs['v'], outputs['alpha_reg'], reg_targets)
            # Annealing for regression regularization
            annealing_coef = min(1.0, epoch / self.annealing_step)
            l_reg = l_nig + annealing_coef * l_reg_reg
        
        # Reconstruction Loss
        l_rec = reconstruction_loss(outputs['x_recon'], original_x, mask)
        
        # MoE Balance Loss
        l_moe = moe_balancing_loss(outputs['gate_logits'])
        
        # Invariance Loss (HSIC) on global representation
        l_inv = hsic_loss(outputs['h_global'], site_labels)
        
        total_loss = l_task + self.lambda_reg * l_reg + self.lambda_rec * l_rec + self.lambda_moe * l_moe + self.lambda_inv * l_inv
        
        return {
            'total': total_loss,
            'task': l_task,
            'reg': l_reg,
            'rec': l_rec,
            'moe': l_moe,
            'inv': l_inv
        }
