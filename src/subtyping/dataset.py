"""
SubtypingDataset: connectivity + behavior vector + site for Part 1 SD-BBCE.
Supports mock mode and real data with configurable behavior_columns.
One sample per subject (no sliding windows) for subtyping.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def _safe_corrcoef(timeseries: np.ndarray) -> np.ndarray:
    """Robust correlation matrix with Fisher z-transform; diagonal set to 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        conn = np.corrcoef(timeseries.T)
    conn = np.clip(conn, -0.999, 0.999)
    conn = np.arctanh(conn)
    conn = np.nan_to_num(conn, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(conn, 0.0)
    return conn.astype(np.float32)


def _load_timeseries_robust(fpath: str, expected_cols: int) -> np.ndarray:
    """Load .1D file line-by-line, keeping rows with >= expected_cols numeric values."""
    rows = []
    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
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
        raise ValueError(f"Too few valid rows in {fpath}")
    return np.asarray(rows, dtype=np.float32)


def _clean_val(val, default: float):
    """ABIDE-style missing: -9999 or NaN -> default."""
    try:
        v = float(val)
        return v if v != -9999 and not np.isnan(v) else default
    except (TypeError, ValueError):
        return default


class SubtypingDataset(Dataset):
    """
    Dataset for Part 1 SD-BBCE: one sample per subject with connectivity,
    behavior vector, site, and has_behavior mask.
    """

    def __init__(
        self,
        mock_data: bool = True,
        num_samples: int = 20,
        num_rois: int = 10,
        num_behav_dims: int = 5,
        sites: list = None,
        data_path: str = None,
        labels_path: str = None,
        behavior_columns: list = None,
        missing_threshold: float = 0.5,
        asd_only_clustering: bool = False,
    ):
        """
        mock_data: if True, generate random data (no disk I/O).
        num_samples, num_rois, num_behav_dims, sites: used only when mock_data=True.
        data_path, labels_path: paths to rois_aal dir and phenotypic CSV (real mode).
        behavior_columns: list of phenotypic column names for behavior vector (e.g. ['FIQ','VIQ','PIQ']).
        missing_threshold: subject has_behavior if proportion of non-missing behavior cols >= this (0.5 = 50%).
        asd_only_clustering: if True (real mode), filter to DX_GROUP==1 only for clustering; dataset still returns all for training.
        """
        self.mock_data = mock_data
        self.num_rois = num_rois
        self.num_behav_dims = num_behav_dims
        self.behavior_columns = behavior_columns or []
        self.missing_threshold = missing_threshold
        self.asd_only_clustering = asd_only_clustering

        if mock_data:
            self.samples = self._generate_mock(
                num_samples, num_rois, num_behav_dims, sites or ["SiteA", "SiteB", "SiteC"]
            )
            self._behav_mean = None
            self._behav_std = None
        else:
            if not data_path or not labels_path:
                raise ValueError("data_path and labels_path required when mock_data=False.")
            self.samples, self._behav_mean, self._behav_std = self._load_real(
                data_path, labels_path
            )
            if self.samples:
                self.num_rois = self.samples[0]["connectivity"].shape[0]
                self.num_behav_dims = self.samples[0]["x_behav"].shape[0]

    def _generate_mock(
        self,
        num_samples: int,
        num_rois: int,
        num_behav_dims: int,
        sites: list,
    ) -> list:
        out = []
        for i in range(num_samples):
            adj = np.random.randn(num_rois, num_rois)
            adj = (adj + adj.T) / 2
            np.fill_diagonal(adj, 0.0)
            site_idx = i % len(sites)
            x_behav = np.random.randn(num_behav_dims).astype(np.float32)
            out.append({
                "subject_id": f"sub-{i:03d}",
                "connectivity": adj.astype(np.float32),
                "x_behav": x_behav,
                "has_behavior": True,
                "site": sites[site_idx],
                "site_idx": site_idx,
                "label": 1,
            })
        return out

    def _load_real(self, data_path: str, labels_path: str):
        pheno_df = pd.read_csv(labels_path)
        pheno_df["SUB_ID"] = pheno_df["SUB_ID"].astype(int)
        unique_sites = sorted(pheno_df["SITE_ID"].unique().tolist())
        site_to_idx = {s: i for i, s in enumerate(unique_sites)}

        # Build behavior matrix and normalization from available columns
        avail_cols = [c for c in (self.behavior_columns or []) if c in pheno_df.columns]
        if not avail_cols:
            avail_cols = []
            # Fallback: use FIQ if present
            if "FIQ" in pheno_df.columns:
                avail_cols = ["FIQ"]

        # Collect valid rows for mean/std (all subjects with at least one non-missing)
        behav_rows = []
        sub_ids_with_behav = []
        for _, row in pheno_df.iterrows():
            sid = row["SUB_ID"]
            vals = []
            for c in avail_cols:
                v = _clean_val(row.get(c, np.nan), np.nan)
                vals.append(v if not np.isnan(v) else np.nan)
            n_valid = sum(1 for v in vals if not np.isnan(v))
            if n_valid > 0:
                behav_rows.append(vals)
                sub_ids_with_behav.append(sid)

        behav_arr = np.array(behav_rows, dtype=np.float32)
        if behav_arr.size > 0:
            mean = np.nanmean(behav_arr, axis=0)
            std = np.nanstd(behav_arr, axis=0)
            std[std < 1e-8] = 1.0
        else:
            mean = np.zeros(len(avail_cols), dtype=np.float32)
            std = np.ones(len(avail_cols), dtype=np.float32)

        file_list = glob.glob(os.path.join(data_path, "*.1D"))
        samples = []
        pheno_by_id = pheno_df.set_index("SUB_ID")

        for fpath in tqdm(file_list, desc="Loading subtyping data"):
            fname = os.path.basename(fpath)
            try:
                matches = re.findall(r"(\d{5,7})", fname)
                if not matches:
                    continue
                sub_id = int(matches[-1])
            except (IndexError, ValueError):
                continue

            if sub_id not in pheno_df["SUB_ID"].values:
                continue
            subj_info = pheno_by_id.loc[sub_id]
            if isinstance(subj_info, pd.DataFrame):
                subj_info = subj_info.iloc[0]

            label = 1 if subj_info["DX_GROUP"] == 1 else 0
            site_name = subj_info["SITE_ID"]
            site_idx = site_to_idx[site_name]

            try:
                ts = np.loadtxt(fpath)
                if ts.ndim == 1:
                    ts = ts.reshape(-1, 1)
            except Exception:
                try:
                    ts = _load_timeseries_robust(fpath, self.num_rois)
                except Exception:
                    continue
            if ts.shape[1] < self.num_rois:
                continue
            ts = ts[:, : self.num_rois]
            conn = _safe_corrcoef(ts)

            x_behav = np.zeros(len(avail_cols), dtype=np.float32)
            n_miss = 0
            for j, c in enumerate(avail_cols):
                v = _clean_val(subj_info.get(c, np.nan), np.nan)
                if np.isnan(v):
                    x_behav[j] = mean[j]
                    n_miss += 1
                else:
                    x_behav[j] = (v - mean[j]) / std[j]
            has_behavior = (len(avail_cols) - n_miss) / max(1, len(avail_cols)) >= self.missing_threshold

            samples.append({
                "subject_id": str(sub_id),
                "connectivity": conn,
                "x_behav": x_behav,
                "has_behavior": has_behavior,
                "site": site_name,
                "site_idx": site_idx,
                "label": label,
            })

        print(f"SubtypingDataset: loaded {len(samples)} subjects, behavior cols={avail_cols}")
        mean_export = np.zeros(len(avail_cols), dtype=np.float32) if not avail_cols else mean
        std_export = np.ones(len(avail_cols), dtype=np.float32) if not avail_cols else std
        return samples, mean_export, std_export

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = torch.from_numpy(s["connectivity"])
        x_behav = torch.from_numpy(s["x_behav"])
        return {
            "subject_id": s["subject_id"],
            "x": x,
            "x_behav": x_behav,
            "has_behavior": s["has_behavior"],
            "site": s["site"],
            "site_idx": torch.tensor(s["site_idx"], dtype=torch.long),
            "label": torch.tensor(s["label"], dtype=torch.long),
        }
