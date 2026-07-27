param(
    [string]$ApiBase = "http://127.0.0.1:8000/v1"
)

$ErrorActionPreference = "Stop"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONPATH = (Resolve-Path (Join-Path $Here "..")).Path

uv run python -c "import yaml, litellm, datasets, openai_harmony, tenacity; print('Python deps: OK')"
uv run python -c "from text_classification.data.api import load_dataset_splits_3way; tr, va, te, ev = load_dataset_splits_3way('Symptom2Disease', 1, 1, 1); print('Data split: OK', len(tr), len(va), len(te), tr[0]['target'])"

if ($env:ANTHROPIC_API_KEY) {
    Write-Host "ANTHROPIC_API_KEY: set"
}
else {
    Write-Warning "ANTHROPIC_API_KEY is not set. Claude proposer will not work until you set it."
}

Write-Host "Checking Qwen endpoint: $ApiBase/models"
try {
    $models = Invoke-RestMethod -Uri "$ApiBase/models" -Method Get -TimeoutSec 20
    Write-Host "Qwen endpoint: OK"
    $models | ConvertTo-Json -Depth 5
}
catch {
    Write-Warning "Qwen endpoint check failed: $($_.Exception.Message)"
    Write-Warning "If you use an SSH tunnel, start start_autodl_tunnel.ps1 first."
}
