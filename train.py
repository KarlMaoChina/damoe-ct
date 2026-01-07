import torch
from torch.utils.data import DataLoader, Subset
import numpy as np
import argparse
from src.data.dataset import ABIDEDataset
from src.models.damoect import DaMoECT
from src.utils.losses import DaMoETotalLoss
from src.utils.metrics import compute_metrics
from tqdm import tqdm

def get_args():
    parser = argparse.ArgumentParser(description='DaMoE-CT LOSO Training')
    parser.add_argument('--num_rois', type=int, default=100)
    parser.add_argument('--num_samples', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--mask_prob', type=float, default=0.2)
    parser.add_argument('--num_experts', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--data_path', type=str, default=None, help='Path to ROI files')
    parser.add_argument('--labels_path', type=str, default=None, help='Path to phenotypic CSV')
    parser.add_argument('--mock', action='store_true', help='Use mock data')
    parser.add_argument('--lambda_rec', type=float, default=1.0)
    parser.add_argument('--lambda_inv', type=float, default=0.1)
    parser.add_argument('--lambda_reg', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--backbone', type=str, default='transformer', choices=['transformer', 'gat'])
    return parser.parse_args()

def train_one_epoch(model, loader, optimizer, criterion, epoch, mask_prob, device):
    model.train()
    total_loss = 0
    metrics_sum = {'acc': 0, 'auc': 0}
    
    for batch in loader:
        x = batch['x'].to(device)
        y = batch['y'].to(device)
        q = batch['q'].to(device)
        s = batch['site_idx'].to(device)
        
        # Use Age as a dummy regression target (normalized)
        # q[:, 2] is age. Let's normalize it: (age - 15) / 10
        reg_target = (q[:, 2:3] - 15.0) / 10.0 
        
        # Generate random mask for connectivity profiles (tokens)
        mask = (torch.rand(x.shape[0], x.shape[1], 1) > mask_prob).float().to(device)
        
        optimizer.zero_grad()
        outputs = model(x, q, mask=mask)
        
        loss_dict = criterion(outputs, y, x, mask, s, epoch, reg_targets=reg_target)
        loss_dict['total'].backward()
        optimizer.step()
        
        total_loss += loss_dict['total'].item()
        m = compute_metrics(outputs['alpha'], y)
        for k in metrics_sum: metrics_sum[k] += m[k]
        
    return total_loss / len(loader), {k: v / len(loader) for k, v in metrics_sum.items()}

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

def main():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize dataset
    if args.data_path and args.labels_path and not args.mock:
        full_dataset = ABIDEDataset(
            data_path=args.data_path, 
            labels_path=args.labels_path, 
            mock_data=False
        )
        sites = sorted(list(set([s['site'] for s in full_dataset.samples])))
        num_rois = full_dataset.num_rois
    else:
        # Define sites for LOSO (mock)
        sites = ['SiteA', 'SiteB', 'SiteC', 'SiteD']
        num_rois = args.num_rois
        full_dataset = ABIDEDataset(num_samples=args.num_samples, num_rois=num_rois, sites=sites)
    
    all_loso_results = []
    
    print(f"Dataset Loaded. Total samples: {len(full_dataset)}")
    print(f"Number of ROIs: {num_rois}")
    print(f"Starting LOSO evaluation across {len(sites)} sites...")
    
    for test_site in sites:
        print(f"\n>>> Test Site: {test_site}")
        
        # Split indices
        train_indices = [i for i, sample in enumerate(full_dataset.samples) if sample['site'] != test_site]
        test_indices = [i for i, sample in enumerate(full_dataset.samples) if sample['site'] == test_site]
        
        if len(test_indices) == 0:
            print(f"Skipping site {test_site} (no samples).")
            continue

        train_ds = Subset(full_dataset, train_indices)
        test_ds = Subset(full_dataset, test_indices)
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        
        # Init model
        model = DaMoECT(
            num_rois=num_rois, 
            d_model=args.d_model, 
            num_experts=args.num_experts,
            q_dim=5, # fd, snr, age, sex, fiq
            gamma=args.gamma,
            backbone_type=args.backbone
        ).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = DaMoETotalLoss(
            num_classes=2, 
            lambda_rec=args.lambda_rec, 
            lambda_inv=args.lambda_inv,
            lambda_reg=args.lambda_reg
        )
        
        # Simple training loop
        best_acc = 0
        for epoch in range(args.epochs):
            tr_loss, tr_m = train_one_epoch(model, train_loader, optimizer, criterion, epoch, args.mask_prob, device)
            ts_loss, ts_m = evaluate(model, test_loader, criterion, epoch, device)
            
            if (epoch+1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:02d} | Train Loss: {tr_loss:.4f} Acc: {tr_m['acc']:.4f} | Test Acc: {ts_m['acc']:.4f}")
            
            best_acc = max(best_acc, ts_m['acc'])
            
        all_loso_results.append(best_acc)
    
    print("\n" + "="*30)
    print(f"LOSO Results: {all_loso_results}")
    print(f"Average Accuracy: {np.mean(all_loso_results):.4f}")
    print(f"Worst Site Accuracy: {np.min(all_loso_results):.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
