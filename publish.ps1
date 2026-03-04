# publish.ps1 - Securely sync code from master to release and push to GitHub

$CurrentBranch = git rev-parse --abbrev-ref HEAD

if ($CurrentBranch -ne "master" -and $CurrentBranch -ne "internal-private-exp") {
    Write-Host "Error: You must be on the 'master' or 'internal-private-exp' branch to run this script." -ForegroundColor Red
    exit
}

Write-Host "--- Starting Secure Release Process from $CurrentBranch ---" -ForegroundColor Cyan

# 1. Switch to release branch
Write-Host "[1/5] Switching to release branch..."
git checkout release

# 2. Update code from current branch (excluding private files like .tex, .md, and raw data)
Write-Host "[2/5] Pulling latest code from $CurrentBranch..."
git checkout $CurrentBranch -- src/ train.py train_baselines.py requirements.txt README.md .gitignore .cursor/rules/

# Keep VERSION synced to the source branch being released (no need to commit VERSION on private branches)
$CommitCount = (git rev-list --count $CurrentBranch).Trim()
$ShortSha = (git rev-parse --short $CurrentBranch).Trim()
$Version = "0.0.$CommitCount+$ShortSha"
Set-Content -Path "VERSION" -Value $Version -NoNewline -Encoding UTF8
Write-Host "Synced VERSION -> $Version" -ForegroundColor Cyan

# 3. Check for changes
$Status = git status --porcelain
if (-not $Status) {
    Write-Host "No new code changes to release." -ForegroundColor Yellow
    git checkout $CurrentBranch
    exit
}

# 4. Commit changes
$CommitMsg = Read-Host "Enter a release message (e.g., 'Update transformer logic')"
if (-not $CommitMsg) { $CommitMsg = "Update public release: $(Get-Date -Format 'yyyy-MM-dd HH:mm')" }
git add -A
git commit -m $CommitMsg

# 5. Push to GitHub
Write-Host "[5/5] Pushing to GitHub (origin release)..." -ForegroundColor Green
git push origin release

# Return to original branch
Write-Host "--- Release Complete! Returning to $CurrentBranch branch ---" -ForegroundColor Cyan
git checkout $CurrentBranch
