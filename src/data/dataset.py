import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import os
import glob
import re
from tqdm import tqdm

class ABIDEDataset(Dataset):
    """
    ABIDE Dataset for Connectome analysis.
    Supports real data loading (rois_aal + phenotypic csv) and mock data generation.
    """
    def __init__(self, data_path=None, labels_path=None, mock_data=True, num_samples=100, num_rois=116, sites=None, window_size=None, stride=None):
        self.mock_data = mock_data
        self.num_rois = num_rois
        self.window_size = window_size
        self.stride = stride
        
        if mock_data:
            self.samples = self._generate_mock_data(num_samples, num_rois, sites)
        else:
            if data_path is None or labels_path is None:
                raise ValueError("data_path and labels_path must be provided for real data.")
            self.samples = self._load_real_data(data_path, labels_path)
            # Update num_rois based on actual data if needed
            if len(self.samples) > 0:
                self.num_rois = self.samples[0]['connectivity'].shape[0]

    def _get_windows(self, timeseries):
        """
        Generate sliding windows from timeseries.
        timeseries: (T, N_ROIs)
        Returns list of connectivity matrices.
        """
        T = timeseries.shape[0]
        if self.window_size is None or T <= self.window_size:
            return [np.corrcoef(timeseries.T)]
            
        step = self.stride if self.stride else self.window_size // 2
        windows = []
        
        # Sliding window
        for start in range(0, T - self.window_size + 1, step):
            end = start + self.window_size
            window_ts = timeseries[start:end, :]
            # Check if window is valid (not constant)
            if np.std(window_ts) < 1e-6:
                continue
            windows.append(np.corrcoef(window_ts.T))
            
        # Ensure at least one window (full) if all failed or empty
        if not windows:
             windows.append(np.corrcoef(timeseries.T))
             
        return windows

    def _compute_quality_proxies(self, timeseries: np.ndarray):
        """
        Compute lightweight quality proxies directly from ROI time series.

        Returns:
          fd_proxy: mean absolute temporal derivative (motion-like; higher = worse)
          snr_proxy: mean temporal SNR proxy (higher = better)
        """
        ts = np.asarray(timeseries)
        eps = 1e-6

        # Motion-like proxy: average absolute frame-to-frame change (normalized by ROI std).
        dts = np.diff(ts, axis=0)
        roi_std = np.std(ts, axis=0, ddof=0)
        # Avoid div by zero if ROI is constant
        roi_std[roi_std < eps] = eps
        
        fd_proxy = float(np.mean(np.abs(dts) / roi_std))

        # tSNR-like proxy: mean(|mean|/std) across ROIs (robust-ish, scale invariant per ROI).
        roi_mean = np.mean(ts, axis=0)
        snr_proxy = float(np.mean(np.abs(roi_mean) / roi_std))

        # Check for NaNs
        if np.isnan(fd_proxy): fd_proxy = 0.0
        if np.isnan(snr_proxy): snr_proxy = 0.0

        # Keep them in reasonable numeric ranges for gating stability.
        fd_proxy = float(np.clip(fd_proxy, 0.0, 10.0))
        snr_proxy = float(np.clip(snr_proxy, 0.0, 10.0))

        return fd_proxy, snr_proxy

    def _safe_corrcoef(self, timeseries: np.ndarray) -> np.ndarray:
        """
        Compute correlation matrix robustly:
        - Ignores numpy RuntimeWarnings from zero-variance signals
        - Replaces NaNs/Infs with 0
        - Applies Fisher z-transform: z = arctanh(r)
        """
        with np.errstate(invalid='ignore', divide='ignore'):
            conn = np.corrcoef(timeseries.T)
        
        # Clip to avoid arctanh(1.0) = inf
        conn = np.clip(conn, -0.999, 0.999)
        
        # Fisher z-transform
        conn = np.arctanh(conn)
        
        if np.isnan(conn).any() or np.isinf(conn).any():
            conn = np.nan_to_num(conn, nan=0.0, posinf=0.0, neginf=0.0)

        # IMPORTANT:
        # The diagonal is a constant self-correlation. After Fisher z it becomes a large constant
        # (~arctanh(0.999) ≈ 3.8). This can dominate models (especially GAT-style softmax on adj).
        # Standard practice is to remove self-connections for connectome learning.
        np.fill_diagonal(conn, 0.0)
        return conn

    def _load_timeseries_robust(self, fpath: str, expected_cols: int) -> np.ndarray:
        """
        Load a .1D timeseries file robustly even if some rows have wrong column counts.

        Strategy:
        - Parse line-by-line, keep rows with >= expected_cols numeric entries
        - Truncate to expected_cols
        - Skip malformed/short rows
        """
        rows = []
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Some AFNI-style files may include comments
                if line.startswith('#') or line.startswith('//'):
                    continue
                parts = line.split()
                if len(parts) < expected_cols:
                    continue
                try:
                    vals = [float(x) for x in parts[:expected_cols]]
                except ValueError:
                    continue
                rows.append(vals)

        if len(rows) < 2:
            raise ValueError(f"Too few valid rows after robust parsing: {len(rows)}")

        return np.asarray(rows, dtype=np.float32)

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
                # Robust SUB_ID parsing:
                # Filenames can look like:
                # - Caltech_0051456_rois_aal.1D
                # - UCLA_2_0051317_rois_aal.1D
                # - MaxMun_a_0051607_rois_aal.1D
                # So we must NOT assume SUB_ID is token 1 after split('_').
                # ABIDE subject ids are typically 5-7 digits (often with leading zeros).
                matches = re.findall(r'(\d{5,7})', fname)
                if not matches:
                    raise ValueError("No 5-7 digit SUB_ID found in filename")
                sub_id = int(matches[-1])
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
                try:
                    timeseries = np.loadtxt(fpath)
                    # Ensure 2D
                    if timeseries.ndim == 1:
                        timeseries = timeseries.reshape(-1, 1)
                except Exception:
                    # Fallback for files with inconsistent row widths
                    timeseries = self._load_timeseries_robust(fpath, expected_cols=self.num_rois)

                # Normalize column count (truncate extras; skip if too few)
                if timeseries.shape[1] < self.num_rois:
                    continue
                if timeseries.shape[1] > self.num_rois:
                    timeseries = timeseries[:, :self.num_rois]
                
                fd_proxy, snr_proxy = self._compute_quality_proxies(timeseries)

                # Covariates: fd, snr are proxies unless your phenotypic CSV includes real QC fields.
                # Handle ABIDE missing values (-9999)
                def clean_val(val, default):
                    try:
                        v = float(val)
                        return v if v != -9999 and not np.isnan(v) else default
                    except:
                        return default

                q = {
                    'age': clean_val(subj_info['AGE_AT_SCAN'], 15.0),
                    'sex': clean_val(subj_info['SEX'], 1.0),
                    'fiq': clean_val(subj_info['FIQ'], 100.0),
                    'fd': fd_proxy,
                    'snr': snr_proxy
                }
                
                # Generate Windows or Single Matrix
                if self.window_size is None or timeseries.shape[0] <= (self.window_size or 0):
                    connectivity_list = [self._safe_corrcoef(timeseries)]
                else:
                    step = self.stride if self.stride else self.window_size // 2
                    connectivity_list = []
                    T = timeseries.shape[0]
                    for start in range(0, T - self.window_size + 1, step):
                        end = start + self.window_size
                        window_ts = timeseries[start:end, :]
                        if np.std(window_ts) < 1e-6:
                            continue
                        connectivity_list.append(self._safe_corrcoef(window_ts))
                    if not connectivity_list:
                        connectivity_list = [self._safe_corrcoef(timeseries)]
                
                for i, conn_mat in enumerate(connectivity_list):
                    samples.append({
                        'id': str(sub_id) if len(connectivity_list) == 1 else f"{sub_id}_w{i}",
                        'connectivity': conn_mat.astype(np.float32),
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
            'id': sample['id'],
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
