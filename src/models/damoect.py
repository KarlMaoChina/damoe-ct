import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import ConnectomeTransformerBackbone, GATMoEBackbone

class MaskedReconstructionHead(nn.Module):
    def __init__(self, d_model, output_dim, q_dim):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(d_model + q_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, output_dim)
        )

    def forward(self, h, q):
        # h: (batch, n_tokens, d_model)
        # q: (batch, q_dim)
        n_tokens = h.shape[1]
        q_expanded = q.unsqueeze(1).expand(-1, n_tokens, -1)
        
        feat = torch.cat([h, q_expanded], dim=-1)
        return self.decoder(feat)

class EDLHead(nn.Module):
    """
    Evidential Deep Learning Head for classification.
    Outputs evidence (e >= 0).
    """
    def __init__(self, d_model, num_classes):
        super().__init__()
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, h_cls):
        # h_cls: (batch, d_model)
        logits = self.classifier(h_cls)
        # Evidence e = relu(logits). 
        evidence = F.relu(logits)
        return evidence

class NIGRegressionHead(nn.Module):
    """
    Normal-Inverse-Gamma Head for evidential regression.
    Outputs (gamma, v, alpha, beta).
    """
    def __init__(self, d_model, out_dim=1):
        super().__init__()
        # 4 parameters for NIG: gamma (mean), v (obs count), alpha (shape), beta (scale)
        self.linear = nn.Linear(d_model, out_dim * 4)
        self.out_dim = out_dim

    def forward(self, h_cls):
        # h_cls: (batch, d_model)
        outputs = self.linear(h_cls)
        outputs = outputs.view(-1, self.out_dim, 4)
        
        gamma = outputs[:, :, 0] # Mean
        v = F.softplus(outputs[:, :, 1]) # v > 0
        alpha = F.softplus(outputs[:, :, 2]) + 1.0 # alpha > 1
        beta = F.softplus(outputs[:, :, 3]) # beta > 0
        
        return gamma, v, alpha, beta

class DaMoECT(nn.Module):
    def __init__(self, num_rois, d_model=128, nhead=4, num_layers=3, q_dim=3, num_experts=4, num_classes=2, reg_dim=1, gamma=1.0, backbone_type='transformer'):
        super().__init__()
        self.num_rois = num_rois
        self.gamma = gamma # Evidence scaling factor
        
        # Backbone Selection
        if backbone_type == 'transformer':
            self.backbone = ConnectomeTransformerBackbone(
                input_dim=num_rois, 
                d_model=d_model, 
                nhead=nhead, 
                num_layers=num_layers, 
                q_dim=q_dim, 
                num_experts=num_experts,
                use_cls=True
            )
        elif backbone_type == 'gat':
            self.backbone = GATMoEBackbone(
                input_dim=num_rois,
                d_model=d_model,
                num_layers=num_layers,
                q_dim=q_dim,
                num_experts=num_experts,
                use_cls=True
            )
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}")
        
        # EDL Classification Head
        self.edl_head = EDLHead(d_model, num_classes)
        
        # NIG Regression Head
        self.reg_head = NIGRegressionHead(d_model, reg_dim)
        
        # Reconstruction Head
        self.recon_head = MaskedReconstructionHead(d_model, num_rois, q_dim)

    def forward(self, x, q, mask=None):
        # x: (batch, n_rois, n_rois)
        # q: (batch, q_dim)
        # mask: (batch, n_rois, 1) or (batch, n_rois, n_rois)
        
        batch_size = x.shape[0]
        
        # Apply mask for reconstruction task if training
        if mask is not None:
            x_masked = x * mask
        else:
            x_masked = x
            
        # Backbone processing
        h, gate_logits = self.backbone(x_masked, q)
        
        # h[:, 0, :] is [CLS] token, h[:, 1:, :] are ROI tokens
        h_global = h[:, 0, :]
        h_rois = h[:, 1:, :]
        
        # Reconstruction Output
        x_recon = self.recon_head(h_rois, q)
        
        # Evidence from classification head
        evidence_clf = self.edl_head(h_global)
        
        # Parameters from regression head
        gamma_reg, v_reg, alpha_reg, beta_reg = self.reg_head(h_global)
        
        # Evidence Scaling Factor w(x) based on reconstruction error r(x)
        if mask is not None:
            # mask: 1 for kept, 0 for masked. r(x) computed on masked positions.
            re_mask = 1 - mask
            # MSE on masked part
            r_x = torch.sum(((x_recon - x) * re_mask)**2, dim=(1,2)) / (torch.sum(re_mask, dim=(1,2)) + 1e-6)

            # Paper-style stabilization: normalize r(x) before applying exp scaling.
            # stop_gradient on r(x) as per paper.
            r_det = r_x.detach()
            mu = torch.mean(r_det)
            sigma = torch.std(r_det) + 1e-6
            r_norm = (r_det - mu) / sigma
            
            # Clamp r_norm to avoid extreme scaling
            r_norm = torch.clamp(r_norm, -5.0, 5.0)

            # w(x) = exp(-gamma * r_norm)
            w_x = torch.exp(-self.gamma * r_norm).unsqueeze(-1)
        else:
            w_x = torch.ones(batch_size, 1, device=x.device)
            
        # Scale Evidence for Classification
        alpha_clf = 1 + w_x * evidence_clf
        
        # Scale Evidence for Regression (v and alpha are scaled)
        v_reg = v_reg * w_x
        alpha_reg = 1 + (alpha_reg - 1) * w_x
        
        return {
            'alpha': alpha_clf,
            'gamma': gamma_reg,
            'v': v_reg,
            'alpha_reg': alpha_reg,
            'beta': beta_reg,
            'x_recon': x_recon,
            'gate_logits': gate_logits,
            'h_global': h_global,
            'w_x': w_x
        }

    def get_uncertainty(self, results, task='clf'):
        if task == 'clf':
            # Uncertainty u = K / S, where S = sum(alpha)
            alpha = results['alpha']
            S = torch.sum(alpha, dim=1, keepdim=True)
            return alpha.shape[1] / S
        else:
            # For NIG regression, epistemic uncertainty is beta / (v * (alpha - 1))
            alpha = results['alpha_reg']
            beta = results['beta']
            v = results['v']
            epistemic = beta / (v * (alpha - 1) + 1e-6)
            return epistemic
