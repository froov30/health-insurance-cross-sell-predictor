# Create GitHub repo and push (run after: gh auth login)
param(
    [string]$Owner = "froov30",
    [string]$Repo = "health-insurance-cross-sell-predictor"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

Write-Host "Checking GitHub authentication..." -ForegroundColor Cyan
gh auth status | Out-Null

Write-Host "Creating repository $Owner/$Repo and pushing..." -ForegroundColor Cyan
gh repo create $Repo `
    --public `
    --source . `
    --remote origin `
    --push `
    --description "Health insurance cross-sell conversion predictor: XGBoost + SMOTE, Streamlit, Flask API, SQLite"

Write-Host ""
Write-Host "Done! Repository URL:" -ForegroundColor Green
gh repo view --web 2>$null
Write-Host "https://github.com/$Owner/$Repo" -ForegroundColor Green
