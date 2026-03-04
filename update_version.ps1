$ErrorActionPreference = "Stop"

# Update VERSION based on current git history.
# Produces a simple SemVer-like string: 0.0.<commitCount>+<shortSha>

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$CommitCount = (git rev-list --count HEAD).Trim()
$ShortSha = (git rev-parse --short HEAD).Trim()

if (-not $CommitCount -or -not $ShortSha) {
    Write-Host "Error: failed to compute git version." -ForegroundColor Red
    exit 1
}

$Version = "0.0.$CommitCount+$ShortSha"

Set-Content -Path (Join-Path $RepoRoot "VERSION") -Value $Version -NoNewline -Encoding UTF8
Write-Host "Updated VERSION -> $Version" -ForegroundColor Green

