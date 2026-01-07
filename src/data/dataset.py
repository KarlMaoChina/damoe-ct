import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import os
import glob
from tqdm import tqdm

class ABIDEDataset(Dataset):
    """
    ABIDE Dataset for Connectome analysis.
    Supports real data loading (rois_aal + phenotypic csv) and mock data generation.
    """
    def __init__(self, data_path=None, labels_path=None, mock_data=True, num_samples=100, num_rois=116, sites=None):
        self.mock_data = mock_data
        self.num_rois = num_rois
        
        if mock_data:
            self.samples = self._generate_mock_data(num_samples, num_rois, sites)
        else:
            if data_path is None or labels_path is None:
                raise ValueError("data_path and labels_path must be provided for real data.")
            self.samples = self._load_real_data(data_path, labels_path)
            # Update num_rois based on actual data if needed
            if len(self.samples) > 0:
                self.num_rois = self.samples[0]['connectivity'].shape[0]

    def _load_real_data(self, data_path, labels_path):
        print(f"Loading real ABIDE data from {data_path}...")
        pheno_df = pd.read_csv(labels_path)
        
        # Ensure SUB_ID is integer for matching
        pheno_df['SUB_ID'] = pheno_df['SUB_ID'].astype(int)
        
        # Site name to index mapping
        unique_sites = sorted(pheno_df['SITE_ID'].unique().tolist())
        site_to_idx = {site: i for i, site in enumerate(unique_sites)}
        
        file_list = glob.glob(os.path.join(data_path, "*.1D"))
        samples = []
        
        for fpath in tqdm(file_list, desc="Processing ROI files"):
            fname = os.path.basename(fpath)
            try:
                # Filename format: SITE_SUBID_rois_aal.1D
                sub_id = int(fname.split('_')[1])
            except (IndexError, ValueError):
                continue
                
            # Get phenotypic info
            subj_info = pheno_df[pheno_df['SUB_ID'] == sub_id]
            if subj_info.empty:
                continue
            
            subj_info = subj_info.iloc[0]
            
            # Label: 1 for ASD, 2 for HC in ABIDE -> Map to 1 and 0
            label = 1 if subj_info['DX_GROUP'] == 1 else 0
            
            site_name = subj_info['SITE_ID']
            site_idx = site_to_idx[site_name]
            
            # Load ROI time series (skip header)
            # Using numpy to load .1D file (space/tab separated)
            try:
                timeseries = np.loadtxt(fpath)
                if timeseries.shape[1] != self.num_rois:
                    # In case some subjects have different ROI counts, though AAL should be 116
                    if timeseries.shape[1] < self.num_rois:
                        continue # Or pad? Usually better to skip if inconsistent
                    else:
                        timeseries = timeseries[:, :self.num_rois]
                
                # Compute Pearson Correlation
                # np.corrcoef expects (N_features, N_observations)
                connectivity = np.corrcoef(timeseries.T)
                
                # Check for NaNs (can happen if a region has constant signal)
                if np.isnan(connectivity).any():
                    connectivity = np.nan_to_num(connectivity)
                
                # Covariates: Age, Sex (1=Male, 2=Female), and a dummy SNR/FD for now
                # In a real scenario, we'd extract actual FD/SNR if available
                q = {
                    'age': float(subj_info['AGE_AT_SCAN']),
                    'sex': float(subj_info['SEX']),
                    'fiq': float(subj_info['FIQ']) if subj_info['FIQ'] != -9999 else 100.0,
                    'fd': 0.0,  # Placeholder
                    'snr': 0.0  # Placeholder
                }
                
                samples.append({
                    'id': str(sub_id),
                    'connectivity': connectivity.astype(np.float32),
                    'label': label,
                    'site': site_name,
                    'site_idx': site_idx,
                    'covariates': q
                })
            except Exception as e:
                print(f"Error loading {fname}: {e}")
                continue
                
        print(f"Loaded {len(samples)} valid samples.")
        return samples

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
        
        # Covariates vector (ensure consistent order: fd, snr, age, sex, fiq)
        q_dict = sample['covariates']
        q_vec = torch.tensor([
            q_dict.get('fd', 0.0),
            q_dict.get('snr', 0.0),
            q_dict.get('age', 0.0),
            q_dict.get('sex', 0.0),
            q_dict.get('fiq', 0.0)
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
