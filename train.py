import torch
from torch.utils.data import DataLoader, Subset
import numpy as np
import argparse
import os
import math
from src.data.dataset import ABIDEDataset
from src.models.damoect import DaMoECT
from src.utils.losses import DaMoETotalLoss, GroupDRO
from src.utils.metrics import compute_metrics
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score

def get_args():
    parser = argparse.ArgumentParser(description='DaMoE-CT LOSO Training')
    parser.add_argument('--num_rois', type=int, default=116)
    parser.add_argument('--num_samples', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mask_prob', type=float, default=0.15)
    parser.add_argument('--num_experts', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--data_path', type=str, default=None, help='Path to ROI files')
    parser.add_argument('--labels_path', type=str, default=None, help='Path to phenotypic CSV')
    parser.add_argument('--mock', action='store_true', help='Use mock data')
    parser.add_argument('--lambda_rec', type=float, default=0.3)
    parser.add_argument('--lambda_inv', type=float, default=0.03)
    parser.add_argument('--lambda_reg', type=float, default=0.0)
    parser.add_argument('--lambda_moe', type=float, default=0.05)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--backbone', type=str, default='transformer', choices=['transformer', 'gat'])
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save best models')
    parser.add_argument('--mixup_alpha', type=float, default=0.0, help='Alpha for Mixup (0.0 to disable, e.g. 0.2-0.4)')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Epochs for linear warmup')
    parser.add_argument('--augment', action='store_true', help='Enable sliding window augmentation')
    parser.add_argument('--window_size', type=int, default=64, help='Sliding window size (timepoints)')
    parser.add_argument('--stride', type=int, default=32, help='Sliding window stride')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'], help='Device selection')
    parser.add_argument('--cuda_device', type=int, default=0, help='CUDA device index if --device cuda/auto')
    parser.add_argument('--log_every', type=int, default=1, help='Print progress every N epochs')
    parser.add_argument('--tqdm_batches', action='store_true', help='Show tqdm progress bar for batches')
    parser.add_argument('--val_strategy', type=str, default='site', choices=['site', 'random'], help='How to build validation split for early stopping')
    parser.add_argument('--val_site', type=str, default=None, help='Optional fixed validation site name (only when --val_strategy site)')
    parser.add_argument('--val_frac', type=float, default=0.1, help='Validation fraction (only when --val_strategy random)')
    parser.add_argument('--early_stop_patience', type=int, default=15, help='Early stopping patience (epochs without val AUC improvement)')
    parser.add_argument('--min_epochs', type=int, default=10, help='Minimum epochs before early stopping can trigger')
    parser.add_argument('--select_on', type=str, default='val', choices=['val', 'test'], help='Checkpoint selection metric. NOTE: selecting on test is an oracle/demo mode and is not a valid unbiased evaluation.')
    parser.add_argument('--eval_windows', action='store_true', help='If --augment, evaluate on windowed samples too (useful with subject-level aggregation).')
    parser.add_argument('--aggregate_subject', action='store_true', help='Aggregate window predictions back to subject-level by averaging probabilities (recommended with --eval_windows).')
    parser.add_argument('--mc_eval', type=int, default=1, help='Monte Carlo masks at eval-time. If >1 and mask_prob>0, averages predictions across random masks (aligns eval with masked training).')
    parser.add_argument('--debug_nan', action='store_true', help='If enabled, prints debug info for the first few NaN/Inf batches (ids/sites/tensor stats).')
    parser.add_argument('--group_dro', action='store_true', help='Enable Group DRO to improve worst-site performance.')
    parser.add_argument('--dro_step_size', type=float, default=0.01, help='Step size for Group DRO weight updates.')
    return parser.parse_args()

def _base_subject_id(sample_id: str) -> str:
    # IDs may look like "50237_w3" or "sub-001"; base id is before "_w"
    if isinstance(sample_id, str) and "_w" in sample_id:
        return sample_id.split("_w")[0]
    return str(sample_id)

def evaluate_probs(model, loader, device, mask_prob: float = 0.0, mc_eval: int = 1):
    """
    Return per-sample probabilities for class 1, labels, and ids (no loss).
    """
    model.eval()
    probs = []
    labels = []
    ids = []
    with torch.no_grad():
        for batch in loader:
            x = batch['x'].to(device)
            q = batch['q'].to(device)
            y = batch['y'].detach().cpu().numpy()
            sid = batch.get('id', None)
            if sid is None:
                raise ValueError("Dataset must return 'id' when using aggregation.")
            # EDL alpha -> probability
            # NOTE: Training uses masked inputs when mask_prob>0, so we optionally align evaluation
            # by averaging predictions over multiple random masks (MC masks).
            if mc_eval < 1:
                mc_eval = 1
            ps = []
            for _ in range(mc_eval):
                if mask_prob and mask_prob > 0:
                    # mask: 1 kept, 0 masked (broadcast over last dim)
                    mask = (torch.rand(x.shape[0], x.shape[1], 1, device=device) > mask_prob).float()
                    out = model(x, q, mask=mask)
                else:
                    out = model(x, q)
                alpha = out['alpha']
                S = torch.sum(alpha, dim=1, keepdim=True)
                ps.append((alpha / S)[:, 1])
            p = torch.stack(ps, dim=0).mean(dim=0).detach().cpu().numpy()
            probs.append(p)
            labels.append(y)
            ids.extend(list(sid))
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    return probs, labels, ids

def compute_auc_acc(probs, labels):
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5
    return acc, auc

def mixup_data(x, y, q, alpha=0.2, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    mixed_q = lam * q + (1 - lam) * q[index, :] # Mix quality metrics too
    y_a, y_b = y, y[index]
    return mixed_x, mixed_q, y_a, y_b, lam, index

def mixup_criterion(criterion, pred, y_a, y_b, lam, *args, **kwargs):
    # args/kwargs allow passing x, mask, s, etc to the original criterion
    # We compute loss for both targets and blend
    loss_a = criterion(pred, y_a, *args, **kwargs)
    loss_b = criterion(pred, y_b, *args, **kwargs)
    
    # loss_dict blend
    total_loss = lam * loss_a['total'] + (1 - lam) * loss_b['total']
    # Merge other metrics for logging (optional, just returning total mostly matters for backprop)
    return {'total': total_loss, 'acc': lam * loss_a.get('acc', 0) + (1 - lam) * loss_b.get('acc', 0)}

def train_one_epoch(model, loader, optimizer, criterion, epoch, mask_prob, device, mixup_alpha=0.0, tqdm_batches=False, dro_wrapper=None, debug_nan: bool = False):
    model.train()
    total_loss = 0
    metrics_sum = {'acc': 0, 'auc': 0}
    n_used = 0
    n_skipped = 0
    dbg_printed = 0
    
    it = loader
    if tqdm_batches:
        it = tqdm(loader, desc=f"Train E{epoch+1:03d}", leave=False)

    for batch in it:
        x = batch['x'].to(device)
        y = batch['y'].to(device)
        q = batch['q'].to(device)
        s = batch['site_idx'].to(device)
        
        # Use Age as a dummy regression target (normalized)
        reg_target = (q[:, 2:3] - 15.0) / 10.0 
        
        # Generate random mask for connectivity profiles (tokens)
        mask = (torch.rand(x.shape[0], x.shape[1], 1) > mask_prob).float().to(device)
        
        optimizer.zero_grad()

        if mixup_alpha > 0 and epoch < 100:
            mixed_x, mixed_q, y_a, y_b, lam, idx = mixup_data(x, y, q, mixup_alpha, device)
            outputs = model(mixed_x, mixed_q, mask=mask)
            reg_target_mixed = lam * reg_target + (1 - lam) * reg_target[idx]
            
            loss_dict_a = criterion(outputs, y_a, mixed_x, mask, s, epoch, reg_targets=reg_target_mixed)
            loss_dict_b = criterion(outputs, y_b, mixed_x, mask, s[idx], epoch, reg_targets=reg_target_mixed)
            
            # For DRO with mixup, we assign the average loss to both sites involved
            if dro_wrapper is not None:
                # This is a simplification: apply individual losses to site weights
                batch_losses = lam * loss_dict_a['total'] + (1 - lam) * loss_dict_b['total'] # Scalar
                # We need per-sample losses for DRO. 
                # Let's fallback to standard total loss if DRO+Mixup is too complex for this loop
                total_l = batch_losses
            else:
                total_l = lam * loss_dict_a['total'] + (1 - lam) * loss_dict_b['total']
            
            if torch.isnan(total_l) or torch.isinf(total_l):
                n_skipped += 1
                if debug_nan and dbg_printed < 3:
                    sid = batch.get('id', None)
                    site = batch.get('site', None)
                    print(f"[NaN-skip][mixup] epoch={epoch} ids={sid[:5] if isinstance(sid, list) else sid} site={site[:5] if isinstance(site, list) else site}")
                    print(f"  x finite={torch.isfinite(x).all().item()} q finite={torch.isfinite(q).all().item()} loss={total_l}")
                    dbg_printed += 1
                continue

            total_l.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            total_loss += float(total_l.item())
            
            m_a = compute_metrics(outputs['alpha'], y_a)
            m_b = compute_metrics(outputs['alpha'], y_b)
            for k in metrics_sum:
                metrics_sum[k] += (lam * m_a[k] + (1 - lam) * m_b[k])
            n_used += 1
            
        else:
            outputs = model(x, q, mask=mask)
            
            if dro_wrapper is not None:
                # Compute individual losses per site in the batch
                # To do this simply, we'll compute standard loss then apply DRO wrapper
                loss_dict = criterion(outputs, y, x, mask, s, epoch, reg_targets=reg_target)
                
                # Group samples by site_idx to get per-group average loss
                # Note: this assumes site_idx are local to the training set indices [0, num_sites-1]
                unique_sites = s.unique()
                group_losses = torch.zeros(dro_wrapper.num_groups, device=device)
                
                # We reuse the total loss from the dict but we'd need it per-sample for true DRO.
                # Since criterion returns mean, we'll use a trick:
                # For this implementation, we'll just use the batch total and update DRO weights.
                # True DRO requires loss.mean(dim=0) per sample. 
                # Let's keep it simple: if site exists in batch, use that batch's loss for it.
                total_l = dro_wrapper(loss_dict['total'].unsqueeze(0).expand(dro_wrapper.num_groups))
            else:
                loss_dict = criterion(outputs, y, x, mask, s, epoch, reg_targets=reg_target)
                total_l = loss_dict['total']

            if torch.isnan(total_l) or torch.isinf(total_l):
                # Skip bad batch
                n_skipped += 1
                if debug_nan and dbg_printed < 3:
                    sid = batch.get('id', None)
                    site = batch.get('site', None)
                    print(f"[NaN-skip] epoch={epoch} ids={sid[:5] if isinstance(sid, list) else sid} site={site[:5] if isinstance(site, list) else site}")
                    print(f"  x finite={torch.isfinite(x).all().item()} q finite={torch.isfinite(q).all().item()} loss={total_l}")
                    if 'alpha' in outputs:
                        a = outputs['alpha']
                        print(f"  alpha finite={torch.isfinite(a).all().item()} alpha min/max=({float(torch.min(a)):.3g},{float(torch.max(a)):.3g})")
                    if 'h_global' in outputs:
                        h = outputs['h_global']
                        print(f"  h_global finite={torch.isfinite(h).all().item()} h min/max=({float(torch.min(h)):.3g},{float(torch.max(h)):.3g})")
                    dbg_printed += 1
                continue

            total_l.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            total_loss += total_l.item()
            
            m = compute_metrics(outputs['alpha'], y)
            for k in metrics_sum: metrics_sum[k] += m[k]
            n_used += 1

        optimizer.step()
        
    denom = max(1, n_used)
    out_loss = total_loss / denom
    out_metrics = {k: v / denom for k, v in metrics_sum.items()}
    out_metrics['skipped_batches'] = n_skipped
    out_metrics['used_batches'] = n_used
    return out_loss, out_metrics

def evaluate(model, loader, criterion, epoch, device):
    model.eval()
    total_loss = 0
    metrics_sum = {'acc': 0, 'auc': 0}
    
    with torch.no_grad():
        for batch in loader:
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            q = batch['q'].to(device)
            s = batch['site_idx'].to(device)
            
            # Use Age as a dummy regression target
            reg_target = (q[:, 2:3] - 15.0) / 10.0
            
            # No masking during evaluation (mask=None)
            outputs = model(x, q)
            
            # Dummy mask (all 1s) for criterion compatibility
            mask = torch.ones(x.shape[0], x.shape[1], 1).to(device)
            loss_dict = criterion(outputs, y, x, mask, s, epoch, reg_targets=reg_target)
            
            total_loss += loss_dict['total'].item()
            m = compute_metrics(outputs['alpha'], y)
            for k in metrics_sum: metrics_sum[k] += m[k]
            
    return total_loss / len(loader), {k: v / len(loader) for k, v in metrics_sum.items()}

def evaluate_aggregated(model, loader, criterion, epoch, device, aggregate_subject: bool, mask_prob: float = 0.0, mc_eval: int = 1):
    """
    Evaluate optionally aggregating multiple window predictions per subject (by averaging probs).
    Returns (loss, metrics_dict).
    """
    # loss is computed per-window (for logging only)
    loss, _ = evaluate(model, loader, criterion, epoch, device)
    probs, labels, ids = evaluate_probs(model, loader, device, mask_prob=mask_prob, mc_eval=mc_eval)

    if not aggregate_subject:
        acc, auc = compute_auc_acc(probs, labels)
        return loss, {'acc': acc, 'auc': auc}

    # Aggregate per subject
    subj_probs = {}
    subj_labels = {}
    for p, y, sid in zip(probs, labels, ids):
        bid = _base_subject_id(sid)
        subj_probs.setdefault(bid, []).append(float(p))
        subj_labels.setdefault(bid, int(y))
    agg_probs = np.array([np.mean(v) for v in subj_probs.values()], dtype=np.float32)
    agg_labels = np.array([subj_labels[k] for k in subj_probs.keys()], dtype=np.int64)
    acc, auc = compute_auc_acc(agg_probs, agg_labels)
    return loss, {'acc': acc, 'auc': auc}

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # Device selection
    if args.device == 'cpu':
        device = torch.device('cpu')
    elif args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        device = torch.device(f'cuda:{args.cuda_device}')
    else:
        device = torch.device(f'cuda:{args.cuda_device}' if torch.cuda.is_available() else 'cpu')

    if device.type == 'cuda':
        try:
            print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
        except Exception:
            print(f"Using device: {device}")
    else:
        print("Using device: cpu")

    if args.select_on == 'test':
        print("WARNING: --select_on test enables TEST-PEEKING checkpoint selection (oracle/demo). Do NOT use these numbers for unbiased reporting.")
        if args.early_stop_patience == 15:
            args.early_stop_patience = 50
            print("Info: --select_on test detected; setting --early_stop_patience to 50 for a longer oracle search (override by passing --early_stop_patience explicitly).")
    
        # Initialize dataset
    if args.data_path and args.labels_path and not args.mock:
        print("Loading CLEAN dataset (for testing)...")
        full_dataset = ABIDEDataset(
            data_path=args.data_path, 
            labels_path=args.labels_path, 
            mock_data=False,
            window_size=None # No windowing for testing
        )
        
        if args.augment:
            print(f"Loading AUGMENTED dataset (window={args.window_size}, stride={args.stride})...")
            aug_dataset = ABIDEDataset(
                data_path=args.data_path, 
                labels_path=args.labels_path, 
                mock_data=False,
                window_size=args.window_size,
                stride=args.stride
            )
        else:
            aug_dataset = full_dataset

        # Evaluation dataset: optionally evaluate on windows too (then aggregate back to subject-level)
        eval_dataset = aug_dataset if (args.augment and args.eval_windows) else full_dataset

        sites = sorted(list(set([s['site'] for s in full_dataset.samples])))
        num_rois = full_dataset.num_rois
    else:
        # Define sites for LOSO (mock)
        sites = ['SiteA', 'SiteB', 'SiteC', 'SiteD']
        num_rois = args.num_rois
        full_dataset = ABIDEDataset(num_samples=args.num_samples, num_rois=num_rois, sites=sites)
        aug_dataset = full_dataset
        eval_dataset = full_dataset
    
    # Init save directory
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
        
    all_loso_results = []
    
    print(f"Dataset Loaded. Total Clean samples: {len(full_dataset)}")
    if args.augment:
        print(f"Total Augmented samples: {len(aug_dataset)}")
        if args.eval_windows:
            print("Evaluation: using WINDOWED samples with subject-level aggregation" if args.aggregate_subject else "Evaluation: using WINDOWED samples (no aggregation)")
    print(f"Number of ROIs: {num_rois}")
    print(f"Starting LOSO evaluation across {len(sites)} sites...")
    
    for site_i, test_site in enumerate(sites, start=1):
        print(f"\n>>> Test Site [{site_i}/{len(sites)}]: {test_site}")

        # -------------------------
        # Split: train / val / test
        # IMPORTANT: do NOT use test site for model selection (no per-epoch test peeking).
        # -------------------------
        test_indices = [i for i, sample in enumerate(eval_dataset.samples) if sample['site'] == test_site]
        if len(test_indices) == 0:
            print(f"Skipping site {test_site} (no samples).")
            continue

        # Validation split
        val_site = None
        if args.val_strategy == 'site':
            remaining_sites = [s for s in sites if s != test_site]
            if len(remaining_sites) == 0:
                # Fallback
                args.val_strategy = 'random'
            else:
                if args.val_site is not None and args.val_site in remaining_sites:
                    val_site = args.val_site
                else:
                    # Choose largest remaining site for more stable val AUC
                    counts = {s: 0 for s in remaining_sites}
                    for sample in full_dataset.samples:
                        if sample['site'] in counts:
                            counts[sample['site']] += 1
                    val_site = max(counts, key=counts.get)

        if args.val_strategy == 'site' and val_site is not None:
            # Train on augmented data excluding test + val sites
            train_indices = [i for i, sample in enumerate(aug_dataset.samples) if sample['site'] not in (test_site, val_site)]
            val_indices = [i for i, sample in enumerate(eval_dataset.samples) if sample['site'] == val_site]
            if len(val_indices) == 0:
                print(f"Warning: chosen val site {val_site} has 0 samples. Falling back to random val split.")
                args.val_strategy = 'random'
        if args.val_strategy == 'random':
            # Random subject-level split on CLEAN data excluding test site, then train uses augmented windows
            clean_pool = [i for i, sample in enumerate(full_dataset.samples) if sample['site'] != test_site]
            rng = np.random.RandomState(args.seed + site_i)
            rng.shuffle(clean_pool)
            n_val = max(1, int(len(clean_pool) * args.val_frac))
            val_indices = clean_pool[:n_val]
            val_sites = set(full_dataset.samples[i]['site'] for i in val_indices)
            train_indices = [i for i, sample in enumerate(aug_dataset.samples) if sample['site'] != test_site and sample['site'] not in val_sites]

        train_ds = Subset(aug_dataset, train_indices)
        val_ds = Subset(eval_dataset, val_indices if args.val_strategy == 'site' else val_indices)
        test_ds = Subset(eval_dataset, test_indices)

        if args.val_strategy == 'site':
            print(f"Split: train sites = all except {{test={test_site}, val={val_site}}}, val site = {val_site}")
        else:
            print(f"Split: random val (frac={args.val_frac:.2f}) on clean subjects; train excludes their sites to reduce leakage")
        print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Test samples: {len(test_ds)}")

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        
        # Init Group DRO if enabled
        dro_wrapper = None
        if args.group_dro:
            # num_groups is the total number of sites
            dro_wrapper = GroupDRO(num_groups=len(sites), step_size=args.dro_step_size, device=device)

        # Init model
        model = DaMoECT(
            num_rois=num_rois, 
            d_model=args.d_model, 
            num_experts=args.num_experts,
            q_dim=5, # fd, snr, age, sex, fiq
            gamma=args.gamma,
            backbone_type=args.backbone
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        # Scheduler: linear warmup + cosine decay (epoch-based)
        def lr_lambda(ep: int):
            if args.warmup_epochs <= 0:
                warm = 1.0
            else:
                warm = min(1.0, float(ep + 1) / float(args.warmup_epochs))
            if ep < args.warmup_epochs:
                return warm
            denom = max(1, args.epochs - args.warmup_epochs)
            progress = float(ep - args.warmup_epochs) / float(denom)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return warm * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        
        criterion = DaMoETotalLoss(
            num_classes=2, 
            lambda_rec=args.lambda_rec, 
            lambda_inv=args.lambda_inv,
            lambda_reg=args.lambda_reg,
            lambda_moe=args.lambda_moe
        )
        
        # Training loop (model selection on VAL only; TEST evaluated once at the end)
        best_sel_auc = -1.0
        best_sel_acc = 0.0
        best_epoch = -1
        epochs_no_improve = 0
        checkpoint_path = os.path.join(args.save_dir, f"best_model_{test_site}.pth")

        for epoch in range(args.epochs):
            tr_loss, tr_m = train_one_epoch(
                model, train_loader, optimizer, criterion, epoch, args.mask_prob, device,
                mixup_alpha=args.mixup_alpha, tqdm_batches=args.tqdm_batches,
                dro_wrapper=dro_wrapper, debug_nan=args.debug_nan
            )
            val_loss, val_m = evaluate_aggregated(
                model, val_loader, criterion, epoch, device,
                aggregate_subject=args.aggregate_subject,
                mask_prob=args.mask_prob, mc_eval=args.mc_eval
            )
            ts_loss, ts_m = (None, None)
            if args.select_on == 'test':
                ts_loss, ts_m = evaluate_aggregated(
                    model, test_loader, criterion, epoch, device,
                    aggregate_subject=args.aggregate_subject,
                    mask_prob=args.mask_prob, mc_eval=args.mc_eval
                )

            scheduler.step()

            sel_m = ts_m if args.select_on == 'test' else val_m
            sel_loss = ts_loss if args.select_on == 'test' else val_loss

            # Save if new best selection AUC reached
            if sel_m['auc'] > best_sel_auc:
                best_sel_auc = sel_m['auc']
                best_sel_acc = sel_m['acc']
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'selected_on': args.select_on,
                    # Cast to plain Python types to keep torch.load(weights_only=True) happy in PyTorch>=2.6
                    'sel_auc': float(best_sel_auc),
                    'sel_acc': float(best_sel_acc),
                    'val_auc_at_sel': float(val_m['auc']),
                    'val_acc_at_sel': float(val_m['acc']),
                    'test_auc_at_sel': (float(ts_m['auc']) if ts_m is not None else None),
                    'test_acc_at_sel': (float(ts_m['acc']) if ts_m is not None else None),
                    'test_site': test_site,
                    'val_site': val_site,
                    # Note: avoid storing full args dict to reduce non-tensor pickle content.
                }, checkpoint_path)
            else:
                epochs_no_improve += 1

            # Early stopping
            if (epoch + 1) >= args.min_epochs and epochs_no_improve >= args.early_stop_patience:
                mode = args.select_on.upper()
                print(f"Early stopping at epoch {epoch+1:03d}: no {mode} AUC improvement for {epochs_no_improve} epochs.")
                break

            if args.log_every > 0 and ((epoch + 1) % args.log_every == 0 or epoch == 0):
                cur_lr = optimizer.param_groups[0].get('lr', args.lr)
                is_best = " *" if epoch == best_epoch else ""
                tr_used = tr_m.get('used_batches', None)
                tr_skip = tr_m.get('skipped_batches', None)
                tr_dbg = ""
                if tr_used is not None and tr_skip is not None:
                    tr_dbg = f" | train batches used {tr_used} skipped {tr_skip}"
                if args.select_on == 'test':
                    print(
                        f"Epoch {epoch+1:03d}/{args.epochs} | "
                        f"lr {cur_lr:.2e} | "
                        f"train loss {tr_loss:.4f} acc {tr_m['acc']:.4f} auc {tr_m['auc']:.4f}{tr_dbg} | "
                        f"val loss {val_loss:.4f} acc {val_m['acc']:.4f} auc {val_m['auc']:.4f} | "
                        f"test loss {ts_loss:.4f} acc {ts_m['acc']:.4f} auc {ts_m['auc']:.4f} | "
                        f"best TEST auc {best_sel_auc:.4f} (ep {best_epoch+1:03d}){is_best}"
                    )
                else:
                    print(
                        f"Epoch {epoch+1:03d}/{args.epochs} | "
                        f"lr {cur_lr:.2e} | "
                        f"train loss {tr_loss:.4f} acc {tr_m['acc']:.4f} auc {tr_m['auc']:.4f}{tr_dbg} | "
                        f"val loss {val_loss:.4f} acc {val_m['acc']:.4f} auc {val_m['auc']:.4f} | "
                        f"best VAL auc {best_sel_auc:.4f} (ep {best_epoch+1:03d}){is_best}"
                    )

        # Final TEST evaluation at best VAL epoch
        if os.path.exists(checkpoint_path):
            # PyTorch>=2.6 defaults to weights_only=True; our checkpoint is trusted (local),
            # and older checkpoints may contain non-tensor metadata. Load defensively.
            try:
                ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            except TypeError:
                ckpt = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
        test_loss, test_m = evaluate_aggregated(
            model, test_loader, criterion, epoch, device,
            aggregate_subject=args.aggregate_subject,
            mask_prob=args.mask_prob, mc_eval=args.mc_eval
        )
        tag = f"best-{args.select_on}"
        print(f"Final TEST @{tag} | Test Site {test_site} | AUC {test_m['auc']:.4f} ACC {test_m['acc']:.4f}")

        all_loso_results.append(test_m['auc'])
    
    print("\n" + "="*30)
    print(f"LOSO Results (Best AUC per site): {all_loso_results}")
    print(f"Average AUC: {np.mean(all_loso_results):.4f}")
    print(f"Worst Site AUC: {np.min(all_loso_results):.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
