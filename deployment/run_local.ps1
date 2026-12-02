# SGP-5: Windows local deployment launcher

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"

# Check Python environment.
if (-not (Test-Path $python)) {
    Write-Error "Python environment not found. Run deployment\setup_and_run.ps1 first."
    exit 1
}

# Download the models pinned in deployment/model.lock.json (quick when cached).
& $python -m scripts.fetch_models_from_clearml

if ($LASTEXITCODE -ne 0) {
    Write-Error "Model download failed. Check your ClearML credentials (clearml.conf)."
    exit 1
}

# Download the example images pinned in deployment/class_examples.lock.json.
& $python -m scripts.fetch_class_examples_from_clearml

if ($LASTEXITCODE -ne 0) {
    Write-Error "Example image download failed. Check your ClearML credentials (clearml.conf)."
    exit 1
}

Write-Host "Starting local deployment..."

& $python -m app.app

exit $LASTEXITCODE
