# tennisense ai - push to github
# requires: git installed + gh cli installed (https://cli.github.com)

Set-Location -Path $PSScriptRoot

Write-Host ""
Write-Host "========================================"
Write-Host "  TenniSense AI - GitHub Push Script"
Write-Host "========================================"
Write-Host ""

# check git is available
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] git not found. Install from https://git-scm.com"
    Read-Host "Press Enter to exit"
    exit 1
}

# check gh cli is available
$hasGh = Get-Command gh -ErrorAction SilentlyContinue

# remove any existing .git folder (may be corrupt from previous attempts)
if (Test-Path ".git") {
    Write-Host "[1/4] Removing old .git folder and reinitialising..."
    Remove-Item -Recurse -Force ".git"
} else {
    Write-Host "[1/4] Initialising git repository..."
}
git init -b main

# configure git user if not already set
$gitUser = git config user.name 2>$null
if (-not $gitUser) {
    git config user.email "bassem.alaa.2000@gmail.com"
    git config user.name "miniicey"
}

# stage all files
Write-Host "[2/4] Staging files..."
git add .

# commit
Write-Host "[3/4] Creating initial commit..."
git commit -m "feat: TenniSense AI initial commit"

Write-Host "[4/4] Pushing to GitHub..."

if ($hasGh) {
    gh repo create miniicey/tennisense --public --source=. --remote=origin --push
    Write-Host ""
    Write-Host "Done! Repo live at: https://github.com/miniicey/tennisense"
} else {
    Write-Host ""
    Write-Host "[INFO] gh CLI not found. Using manual git push instead."
    Write-Host "[INFO] Make sure you have already created the repo at:"
    Write-Host "       https://github.com/new  (name it tennisense, set to Public)"
    Write-Host ""
    git remote add origin https://github.com/miniicey/tennisense.git
    git push -u origin main
    Write-Host ""
    Write-Host "Done! Repo live at: https://github.com/miniicey/tennisense"
}

Write-Host ""
Read-Host "Press Enter to exit"
