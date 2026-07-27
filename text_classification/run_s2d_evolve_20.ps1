param(
    [int]$Iterations = 20,
    [string]$RunName = "symptom_qwen8b_2x20",
    [int]$ProposeTimeout = 2400
)

$ErrorActionPreference = "Stop"

if (-not $env:ANTHROPIC_API_KEY) {
    throw "ANTHROPIC_API_KEY is not set. Set it in this shell before running."
}

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$PackageParent = Resolve-Path (Join-Path $Here "..")
$env:PYTHONPATH = $PackageParent.Path
$env:CLAUDE_BIN = "claude.cmd"

Push-Location $Here
try {
    uv run python meta_harness.py `
        --iterations $Iterations `
        --model Qwen/Qwen3-8B `
        --run-name $RunName `
        --propose-timeout $ProposeTimeout `
        --fresh
}
finally {
    Pop-Location
}
