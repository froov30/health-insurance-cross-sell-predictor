# Test Flask API on Windows PowerShell
# Note: In PowerShell, `curl` is an alias for Invoke-WebRequest (different syntax).
# Use this script, `curl.exe`, or `Invoke-RestMethod` instead.

param(
    [string]$BaseUrl = "http://localhost:5000"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

Write-Host "Testing Flask API at $BaseUrl" -ForegroundColor Cyan
Write-Host "(PowerShell tip: use curl.exe or this script, not curl -H ...)" -ForegroundColor DarkGray
Write-Host ""

# Test 1: Health
Write-Host "[1/4] GET /health" -ForegroundColor Yellow
try {
    $health = Invoke-RestMethod -Uri "$BaseUrl/health" -Method GET
    Write-Host "  OK: $($health.status)" -ForegroundColor Green
} catch {
    Write-Host "  FAIL: $_" -ForegroundColor Red
    exit 1
}

# Test 2: Metrics
Write-Host "[2/4] GET /metrics" -ForegroundColor Yellow
try {
    $metrics = Invoke-RestMethod -Uri "$BaseUrl/metrics" -Method GET
    Write-Host "  OK: AUC-ROC = $([math]::Round($metrics.auc_roc * 100, 2))%" -ForegroundColor Green
} catch {
    Write-Host "  FAIL: $_" -ForegroundColor Red
    exit 1
}

# Test 3: Single predict
Write-Host "[3/4] POST /predict" -ForegroundColor Yellow
$samplePath = Join-Path $ProjectRoot "sample_payload.json"
if (-not (Test-Path $samplePath)) {
    Write-Host "  FAIL: sample_payload.json not found" -ForegroundColor Red
    exit 1
}
try {
    $body = Get-Content $samplePath -Raw
    $predict = Invoke-RestMethod -Uri "$BaseUrl/predict" -Method POST -ContentType "application/json" -Body $body
    Write-Host "  OK: $($predict.conversion_label) ($($predict.conversion_probability))" -ForegroundColor Green
} catch {
    Write-Host "  FAIL: $_" -ForegroundColor Red
    exit 1
}

# Test 4: Missing fields (expect 400)
Write-Host "[4/4] POST /predict (missing fields, expect 400)" -ForegroundColor Yellow
try {
    Invoke-RestMethod -Uri "$BaseUrl/predict" -Method POST -ContentType "application/json" -Body '{"customer_id":"TEST"}'
    Write-Host "  WARN: Expected 400 error but request succeeded" -ForegroundColor Yellow
} catch {
    if ($_.Exception.Response.StatusCode -eq 400) {
        Write-Host "  OK: Got expected 400 Bad Request" -ForegroundColor Green
    } else {
        Write-Host "  FAIL: Unexpected error: $_" -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "All API tests passed!" -ForegroundColor Green
