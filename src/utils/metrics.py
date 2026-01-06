import torch
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

def compute_metrics(alphas, targets):
    """
    Compute Accuracy, AUC, and ECE for EDL outputs.
    """
    # Alphas to probabilities: p = alpha / sum(alpha)
    S = torch.sum(alphas, dim=1, keepdim=True)
    probs = (alphas / S).detach().cpu().numpy()
    
    preds = np.argmax(probs, axis=1)
    targets_np = targets.detach().cpu().numpy()
    
    acc = accuracy_score(targets_np, preds)
    
    # AUC for binary classification
    if alphas.shape[1] == 2:
        try:
            auc = roc_auc_score(targets_np, probs[:, 1])
        except ValueError:
            auc = 0.5
    else:
        auc = 0.0 # Multiclass AUC placeholder
        
    return {
        'acc': acc,
        'auc': auc,
        'ece': compute_ece(probs, targets_np)
    }

def compute_risk_coverage(uncertainties, errors, n_points=100):
    """
    Compute Risk-Coverage curve.
    Risk is the average error (or 1-acc) of the samples with uncertainty below a threshold.
    Coverage is the fraction of samples with uncertainty below a threshold.
    """
    # Sort samples by uncertainty (low to high)
    idx = np.argsort(uncertainties)
    sorted_errors = errors[idx]
    
    coverages = np.linspace(0.01, 1.0, n_points)
    risks = []
    
    for c in coverages:
        # Take the most certain c% samples
        n_samples = max(1, int(c * len(uncertainties)))
        avg_risk = np.mean(sorted_errors[:n_samples])
        risks.append(avg_risk)
        
    return coverages, np.array(risks)

def compute_ece(probs, targets, n_bins=10):
    """
    Compute Expected Calibration Error.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets)
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Calculated |conf - acc| in each bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece
