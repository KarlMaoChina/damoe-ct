# Git & GitHub Usage Rules for DaMoE-CT

To protect the privacy of your PhD thesis and unpublished drafts, this project uses a two-branch system.

## 1. Branching Strategy

### `master` Branch (PRIVATE)
- **Purpose**: Your daily workspace.
- **Content**: Contains **everything** (code, `.tex` paper files, research drafts, notes, and raw data).
- **Data Exclusion**: Even though it's the `master` branch, raw data (`rois_aal/`) and phenotypic files (`Phenotypic_V1_0b.csv`) should **NEVER** be committed to Git to keep the repository size manageable and avoid accidental leaks. These are listed in `.gitignore`.
- **Security**: This branch is **NEVER** pushed to GitHub. It exists only on your local machine.

### `internal-private-exp` Branch (PRIVATE)
- **Purpose**: Experimental branch for hyperparameter tuning and model refinement.
- **Content**: Experimental code, checkpoint saving logic, and performance logs.
- **Security**: Like `master`, this branch is **NEVER** pushed to GitHub.

### `release` Branch (PUBLIC)
- **Purpose**: The public-facing version of your project.
- **Content**: Contains **only** the code, `README.md`, `requirements.txt`, and a small `VERSION` file.
- **Location**: Synced with [GitHub (KarlMaoChina/damoe-ct)](https://github.com/KarlMaoChina/damoe-ct).

---

## 2. Standard Workflow

### Daily Work (Local Only)
1. Stay on the `master` branch.
2. Commit your progress frequently to keep a local history:
   ```powershell
   git add .
   git commit -m "Your progress message"
   ```

### Releasing to GitHub (Public)
When you are ready to share a new version of the code:
1. Run the `.\publish.ps1` script (recommended).
2. Or manually follow the "Safe Sync" steps:
   - Switch to `release`: `git checkout release`
   - Pull code from master: `git checkout master -- src/ train.py train_baselines.py requirements.txt README.md .gitignore`
   - Update `VERSION` (optional): `.\update_version.ps1`
   - Commit: `git commit -m "Release version X.Y"`
   - Push: `git push origin release`
   - Return to work: `git checkout master`

---

## 3. Safety Protections

- **Pre-push Hook**: A safety script is installed in `.git/hooks/pre-push` that will automatically block any attempt to run `git push origin master`.
- **.gitignore**: Configured to exclude build artifacts and temporary files.
- **Cursor rules**: Project-wide AI guidance lives in `.cursor/rules/` and is safe to include in `release` (it contains workflow rules, not private drafts).

## 4. Instructions for AI Agents
- **NEVER** push the `master` branch to a remote.
- **NEVER** add the paper (`.tex` files), thesis drafts (`.md` files), or raw data (`rois_aal/`, `Phenotypic_V1_0b.csv`) to the `release` branch.
- **NEVER** push the `internal-private-exp` branch to a remote.
- When asked to "push" or "upload to GitHub", always use the `release` branch.
