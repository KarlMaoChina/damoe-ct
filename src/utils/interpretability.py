import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_moe_routing(all_gate_logits, site_labels, quality_covariates):
    """
    Analyze correlation between MoE expert usage and site/quality factors.
    all_gate_logits: list of (batch, n_tokens, num_experts) tensors.
    site_labels: array of site indices.
    quality_covariates: (batch, q_dim) array.
    """
    # Use logits from the first layer for analysis (often captures site style early)
    # (batch, n_tokens, num_experts)
    gate_logits = all_gate_logits[0]
    
    # Softmax to get usage probabilities, then average across tokens
    # (batch, num_experts)
    expert_probs = torch.softmax(gate_logits, dim=-1).mean(dim=1).detach().cpu().numpy()
    num_experts = expert_probs.shape[1]
    
    data = []
    for i in range(len(expert_probs)):
        row = {f'Expert_{k}': expert_probs[i, k] for k in range(num_experts)}
        row['Site'] = site_labels[i]
        row['Quality_FD'] = quality_covariates[i, 0]
        row['Quality_SNR'] = quality_covariates[i, 1]
        data.append(row)
        
    df = pd.DataFrame(data)
    
    # Calculate average usage per site
    site_usage = df.groupby('Site')[[f'Expert_{k}' for k in range(num_experts)]].mean()
    
    return df, site_usage

def save_routing_analysis(site_usage, output_path='routing_analysis.csv'):
    site_usage.to_csv(output_path)
    print(f"MoE routing analysis saved to {output_path}")

def plot_routing_heatmap(site_usage, output_path='routing_heatmap.png'):
    """
    Visualizes how different sites prefer different experts.
    """
    plt.figure(figsize=(10, 6))
    sns.heatmap(site_usage, annot=True, cmap='YlGnBu')
    plt.title('MoE Expert Specialization by Site')
    plt.ylabel('Site Index')
    plt.xlabel('Expert Index')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
