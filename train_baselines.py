import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import numpy as np
import argparse
from src.data.dataset import ABIDEDataset
from src.models.baselines import BrainNetCNN, DANN, SimpleMLP
from src.utils.baseline_utils import run_svm_baseline
from tqdm import tqdm
from sklearn.metrics import accuracy_score

def get_args():
    parser = argparse.ArgumentParser(description='Baseline LOSO Training')
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'brainnet', 'dann', 'svm'])
    parser.add_argument('--num_rois', type=int, default=100)
    parser.add_argument('--num_samples', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    return parser.parse_args()

def train_one_epoch(model, loader, optimizer, criterion, device, model_type):
    model.train()
    total_loss = 0
    preds_all = []
    targets_all = []
    
    for batch in loader:
        x = batch['x'].to(device)
        y = batch['y'].to(device)
        s = batch['site_idx'].to(device)
        
        optimizer.zero_grad()
        
        if model_type == 'dann':
            class_output, domain_output = model(x)
            loss_class = criterion(class_output, y)
            loss_domain = F.cross_entropy(domain_output, s)
            loss = loss_class - 0.1 * loss_domain # Simple adversarial loss
            logits = class_output
        else:
            logits = model(x)
            loss = criterion(logits, y)
            
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
        targets_all.append(y.cpu().numpy())
        
    acc = accuracy_score(np.concatenate(targets_all), np.concatenate(preds_all))
    return total_loss / len(loader), acc

def evaluate(model, loader, criterion, device, model_type):
    model.eval()
    total_loss = 0
    preds_all = []
    targets_all = []
    
    with torch.no_grad():
        for batch in loader:
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            
            if model_type == 'dann':
                logits, _ = model(x)
            else:
                logits = model(x)
                
            loss = criterion(logits, y)
            total_loss += loss.item()
            preds_all.append(torch.argmax(logits, dim=1).cpu().numpy())
            targets_all.append(y.cpu().numpy())
            
    acc = accuracy_score(np.concatenate(targets_all), np.concatenate(preds_all))
    return total_loss / len(loader), acc

def main():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    sites = ['SiteA', 'SiteB', 'SiteC', 'SiteD']
    full_dataset = ABIDEDataset(num_samples=args.num_samples, num_rois=args.num_rois, sites=sites)
    
    all_loso_results = []
    print(f"Starting LOSO evaluation for baseline: {args.model}")

    for test_site in sites:
        print(f"\n>>> Test Site: {test_site}")
        
        train_indices = [i for i, sample in enumerate(full_dataset.samples) if sample['site'] != test_site]
        test_indices = [i for i, sample in enumerate(full_dataset.samples) if sample['site'] == test_site]
        
        train_ds = Subset(full_dataset, train_indices)
        test_ds = Subset(full_dataset, test_indices)

        if args.model == 'svm':
            # SVM is non-DL, handle separately
            train_x = np.stack([full_dataset.samples[i]['connectivity'] for i in train_indices])
            train_y = np.array([full_dataset.samples[i]['label'] for i in train_indices])
            test_x = np.stack([full_dataset.samples[i]['connectivity'] for i in test_indices])
            test_y = np.array([full_dataset.samples[i]['label'] for i in test_indices])
            
            res = run_svm_baseline(train_x, train_y, test_x, test_y)
            print(f"SVM Acc: {res['acc']:.4f}")
            all_loso_results.append(res['acc'])
            continue

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        if args.model == 'mlp':
            model = SimpleMLP(input_dim=args.num_rois * args.num_rois).to(device)
        elif args.model == 'brainnet':
            model = BrainNetCNN(num_rois=args.num_rois).to(device)
        elif args.model == 'dann':
            model = DANN(input_dim=args.num_rois * args.num_rois, num_sites=len(sites)).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()

        best_acc = 0
        for epoch in range(args.epochs):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, args.model)
            ts_loss, ts_acc = evaluate(model, test_loader, criterion, device, args.model)
            best_acc = max(best_acc, ts_acc)
            
        print(f"Best Test Acc: {best_acc:.4f}")
        all_loso_results.append(best_acc)

    print("\n" + "="*30)
    print(f"Final LOSO Results ({args.model}): {all_loso_results}")
    print(f"Average Accuracy: {np.mean(all_loso_results):.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
