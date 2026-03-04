# DaMoE-CT: Denoising-aware Mixture-of-Experts Connectome Transformer

Implementation of the DaMoE-CT framework for cross-site generalization in ASD diagnosis.

## Features
- **Connectome Transformer**: ROI-based tokenization of connectivity profiles.
- **MoE Adapters**: Conditioned on site-specific "style" cues and quality covariates.
- **Masked Reconstruction**: Generative auxiliary task for structural fidelity.
- **Evidential Deep Learning (EDL)**: Quantifiable uncertainty for clinical reliability.

## Project Structure
- `src/data/dataset.py`: ABIDE dataset handling and mock data generation.
- `src/models/layers.py`: MoE and Transformer building blocks.
- `src/models/damoect.py`: Main DaMoE-CT architecture.
- `src/utils/losses.py`: EDL, Reconstruction, and MoE Balancing losses.
- `src/utils/metrics.py`: Accuracy, AUC, and ECE calculation.
- `train.py`: Main script for Leave-One-Site-Out (LOSO) evaluation.

## Docs (Private)
- `docs/thesis/`: thesis planning drafts (proposal/review/storyline/plan).
- `docs/papers/ieee-tmi-damoe-ct/`: paper drafts (`manuscript.tex`, etc.).

These are **not** included in the public `release` branch publishing workflow.

## Versioning
- **Source of truth**: root `VERSION`
- **Python**: `import src; src.__version__`

## Usage
### Mock Data (Development)
To run the training with mock data using the recommended environment:
```bash
D:/Anaconda/envs/torchenv/python.exe train.py --num_samples 100 --num_rois 50 --epochs 2 --batch_size 8 --mock
```

### Real ABIDE Data (Research)
To run the full LOSO training on the ABIDE AAL data (defaults are tuned for a strong baseline):
```bash
D:/Anaconda/envs/torchenv/python.exe train.py --data_path rois_aal --labels_path Phenotypic_V1_0b.csv
```

Recommended “best bet” run (sliding-window augmentation + mixup):
```bash
D:/Anaconda/envs/torchenv/python.exe train.py --data_path rois_aal --labels_path Phenotypic_V1_0b.csv --augment --window_size 64 --stride 32 --mixup_alpha 0.2
```

Force GPU / CPU:
```bash
# Force CUDA (GPU 0)
D:/Anaconda/envs/torchenv/python.exe train.py --device cuda --cuda_device 0 --data_path rois_aal --labels_path Phenotypic_V1_0b.csv

# Force CPU
D:/Anaconda/envs/torchenv/python.exe train.py --device cpu --data_path rois_aal --labels_path Phenotypic_V1_0b.csv
```

More verbose training updates:
```bash
# Print every epoch (default)
D:/Anaconda/envs/torchenv/python.exe train.py --log_every 1 --data_path rois_aal --labels_path Phenotypic_V1_0b.csv

# Optionally show a per-batch tqdm bar (useful to see GPU throughput)
D:/Anaconda/envs/torchenv/python.exe train.py --tqdm_batches --data_path rois_aal --labels_path Phenotypic_V1_0b.csv
```

To use the lightweight GAT backbone:
```bash
D:/Anaconda/envs/torchenv/python.exe train.py --backbone gat --data_path rois_aal --labels_path Phenotypic_V1_0b.csv
```

## Baselines
To run comparative baselines:
```bash
D:/Anaconda/envs/torchenv/python.exe train_baselines.py --model mlp --num_samples 100 --num_rois 50
```
Available models: `mlp`, `brainnet`, `dann`, `svm`.

## Requirements
- PyTorch
- NumPy
- scikit-learn
- tqdm
