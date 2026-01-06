import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd

class ABIDEDataset(Dataset):
    """
    ABIDE Dataset for Connectome analysis.
    Supports real data loading (placeholder) and mock data generation.
    """
    def __init__(self, data_path=None, labels_path=None, mock_data=True, num_samples=100, num_rois=200, sites=None):
        self.mock_data = mock_data
        self.num_rois = num_rois
        
        if mock_data:
            self.samples = self._generate_mock_data(num_samples, num_rois, sites)
        else:
            # Placeholder for real data loading logic
            # self.samples = self._load_real_data(data_path, labels_path)
            raise NotImplementedError("Real data loading is not implemented yet.")

    def _generate_mock_data(self, num_samples, num_rois, sites):
        if sites is None:
            sites = ['SiteA', 'SiteB', 'SiteC']
        
        samples = []
        for i in range(num_samples):
            # Generate random symmetric connectivity matrix
            adj = np.random.randn(num_rois, num_rois)
            adj = (adj + adj.T) / 2
            np.fill_diagonal(adj, 1.0)
            
            # Label: 1 for ASD, 0 for HC
            label = np.random.randint(0, 2)
            
            # Site index
            site_idx = i % len(sites)
            site_name = sites[site_idx]
            
            # Quality covariates q (FD, SNR, age, etc.)
            q = {
                'fd': np.random.uniform(0.1, 0.5),
                'snr': np.random.uniform(2.0, 5.0),
                'age': np.random.uniform(10, 30)
            }
            
            samples.append({
                'id': f'sub-{i:03d}',
                'connectivity': adj.astype(np.float32),
                'label': label,
                'site': site_name,
                'site_idx': site_idx,
                'covariates': q
            })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Connectivity matrix as input
        x = torch.from_numpy(sample['connectivity'])
        y = torch.tensor(sample['label'], dtype=torch.long)
        
        # Site information
        site_idx = torch.tensor(sample['site_idx'], dtype=torch.long)
        
        # Covariates vector
        q_vec = torch.tensor([
            sample['covariates']['fd'],
            sample['covariates']['snr'],
            sample['covariates']['age']
        ], dtype=torch.float32)
        
        return {
            'x': x,
            'y': y,
            'site': sample['site'],
            'site_idx': site_idx,
            'q': q_vec
        }

if __name__ == "__main__":
    # Quick test
    ds = ABIDEDataset(num_samples=10, num_rois=50)
    print(f"Dataset size: {len(ds)}")
    sample = ds[0]
    print(f"Connectivity shape: {sample['x'].shape}")
    print(f"Label: {sample['y']}")
    print(f"Site: {sample['site']}")
    print(f"Covariates: {sample['q']}")
