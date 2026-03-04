import torch
import torch.nn as nn
import torch.nn.functional as F

class MoEAdapter(nn.Module):
    """
    Mixture-of-Experts Adapter for Transformer layers.
    Gating is conditioned on token features and quality covariates q.
    """
    def __init__(self, d_model, q_dim, num_experts=4, hidden_dim=None):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        
        if hidden_dim is None:
            hidden_dim = d_model // 2
            
        # Experts: simple MLPs
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, d_model)
            ) for _ in range(num_experts)
        ])
        
        # Gating network: takes (h, q)
        # h: (batch, num_tokens, d_model)
        # q: (batch, q_dim) -> expanded to (batch, num_tokens, q_dim)
        self.gate = nn.Linear(d_model + q_dim, num_experts)

    def forward(self, x, q):
        # x: (batch, n_tokens, d_model)
        # q: (batch, q_dim)
        batch_size, n_tokens, _ = x.shape
        
        # Expand q to match tokens
        q_expanded = q.unsqueeze(1).expand(-1, n_tokens, -1) # (batch, n_tokens, q_dim)
        
        # Gate input: concatenate token features and quality covariates
        gate_input = torch.cat([x, q_expanded], dim=-1) # (batch, n_tokens, d_model + q_dim)
        
        # Gating weights
        gate_logits = self.gate(gate_input) # (batch, n_tokens, num_experts)
        gate_weights = F.softmax(gate_logits, dim=-1) # (batch, n_tokens, num_experts)
        
        # Expert outputs
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-2) 
        # expert_outputs: (batch, n_tokens, num_experts, d_model)
        
        # Weighted sum of experts
        # (batch, n_tokens, 1, num_experts) * (batch, n_tokens, num_experts, d_model)
        output = torch.matmul(gate_weights.unsqueeze(-2), expert_outputs).squeeze(-2)
        
        return output, gate_logits

class TransformerEncoderLayerWithMoE(nn.Module):
    def __init__(self, d_model, nhead, q_dim, num_experts=4, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # MoE Adapter
        self.moe_adapter = MoEAdapter(d_model, q_dim, num_experts=num_experts)
        
        # Standard FeedForward (optional, can be replaced by MoE entirely if desired)
        # In this implementation, we follow the paper: h' = h + sum(pi * Adapter(h))
        # This is additive.
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, q):
        # Self attention
        attn_output, _ = self.self_attn(x, x, x)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        
        # MoE Adapter
        moe_output, gate_logits = self.moe_adapter(x, q)
        x = x + self.dropout(moe_output)
        x = self.norm2(x)
        
        return x, gate_logits

class TransformerEncoderLayerNoMoE(nn.Module):
    """Transformer encoder layer without MoE (single FFN). For Part 1 SD-BBCE backbone."""
    def __init__(self, d_model, nhead, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.self_attn(x, x, x)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        x = x + self.dropout(self.ffn(x))
        x = self.norm2(x)
        return x


class ConnectomeTransformerBackbone(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, q_dim, num_experts=4, use_cls=True):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.use_cls = use_cls
        if use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_token, std=0.02)
        
        self.layers = nn.ModuleList([
            TransformerEncoderLayerWithMoE(d_model, nhead, q_dim, num_experts)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, q):
        # x: (batch, n_rois, n_rois) -> connectivity profiles
        h = self.input_proj(x)
        
        if self.use_cls:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
            h = torch.cat((cls_tokens, h), dim=1)
            
        all_gate_logits = []
        for layer in self.layers:
            h, gate_logits = layer(h, q)
            all_gate_logits.append(gate_logits)
            
        h = self.norm(h)
        return h, all_gate_logits


class ConnectomeTransformerBackboneNoMoE(nn.Module):
    """Same architecture as ConnectomeTransformerBackbone but without MoE (for Part 1 SD-BBCE)."""
    def __init__(self, input_dim, d_model, nhead, num_layers, use_cls=True, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.use_cls = use_cls
        if use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_token, std=0.02)

        self.layers = nn.ModuleList([
            TransformerEncoderLayerNoMoE(d_model, nhead, dim_feedforward=dim_feedforward, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, q=None):
        # x: (batch, n_rois, n_rois). q ignored for API compatibility with Part 2 backbone.
        h = self.input_proj(x)
        if self.use_cls:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
            h = torch.cat((cls_tokens, h), dim=1)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return h, []

class GATLayerWithMoE(nn.Module):
    """
    A lightweight Graph Attention layer with MoE.
    Uses the connectivity matrix directly as attention weights (inductive bias).
    """
    def __init__(self, d_model, q_dim, num_experts=4, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)
        self.moe_adapter = MoEAdapter(d_model, q_dim, num_experts=num_experts)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj, q):
        # x: (batch, n_rois, d_model)
        # adj: (batch, n_rois, n_rois) -> functional connectivity
        
        # Message passing: weight ROIs by their connectivity
        # Normalize adjacency (simple row normalization)
        adj_norm = F.softmax(adj, dim=-1)
        
        # Aggregation
        h = torch.matmul(adj_norm, self.linear(x))
        x = x + self.dropout(h)
        x = self.norm1(x)
        
        # MoE Adapter
        moe_output, gate_logits = self.moe_adapter(x, q)
        x = x + self.dropout(moe_output)
        x = self.norm2(x)
        
        return x, gate_logits

class GATMoEBackbone(nn.Module):
    """
    Lightweight alternative to Connectome Transformer.
    """
    def __init__(self, input_dim, d_model, num_layers, q_dim, num_experts=4, use_cls=True):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.use_cls = use_cls
        if use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.cls_token, std=0.02)
            
        self.layers = nn.ModuleList([
            GATLayerWithMoE(d_model, q_dim, num_experts)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, q):
        # x: (batch, n_rois, n_rois)
        # q: (batch, q_dim)
        
        # Save connectivity for GAT layers
        adj = x.clone()
        
        h = self.input_proj(x)
        
        if self.use_cls:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
            h = torch.cat((cls_tokens, h), dim=1)
            # Expand adj for CLS token (identity or mean)
            batch_size, n_rois, _ = adj.shape
            adj_with_cls = torch.zeros(batch_size, n_rois + 1, n_rois + 1, device=x.device)
            adj_with_cls[:, 1:, 1:] = adj
            adj_with_cls[:, 0, 0] = 1.0 # CLS self-loop
            adj_with_cls[:, 0, 1:] = 1.0 / n_rois # CLS attends to all
            adj_with_cls[:, 1:, 0] = 1.0 / n_rois # All attend to CLS
            adj = adj_with_cls

        all_gate_logits = []
        for layer in self.layers:
            h, gate_logits = layer(h, adj, q)
            all_gate_logits.append(gate_logits)
            
        h = self.norm(h)
        return h, all_gate_logits