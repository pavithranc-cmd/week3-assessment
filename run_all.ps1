# Demo script: runs every task in order.
#   .\run_all.ps1                                   # all tasks, Task 3 fully (3-5 min on CPU)
#   .\run_all.ps1 -Quick                            # Task 3 parts 1-2 only (seconds)
#   .\run_all.ps1 -PriceIn 0.15 -PriceOut 0.60      # use the trainer's prices (USD per 1M tokens)
param(
    [switch]$Quick,
    [double]$PriceIn = -1,
    [double]$PriceOut = -1,
    [string]$Python = "C:\New folder\venv\Scripts\python.exe"
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$env:HF_HUB_OFFLINE = "1"          # models are already cached; no network needed
$env:HF_HUB_VERBOSITY = "error"    # hide the harmless "Could not reach the Hub" notice
$env:TRANSFORMERS_VERBOSITY = "error"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

function Invoke-Task($folder, $script, $extra) {
    Write-Host "`n==================== $folder ====================" -ForegroundColor Cyan
    Push-Location (Join-Path $root $folder)
    try {
        & $Python $script @extra
        if ($LASTEXITCODE -ne 0) { throw "$script failed (exit $LASTEXITCODE)" }
    } finally { Pop-Location }
}

Invoke-Task "task1" "task1_audit_and_model.py" @()
Invoke-Task "task2" "task2_semantic_search.py" @()

$t3 = @()
if ($PriceIn -ge 0 -and $PriceOut -ge 0) { $t3 += @("--price-in", $PriceIn, "--price-out", $PriceOut) }
if ($Quick) { $t3 += "--skip-llm" }
Invoke-Task "task3" "task3_tokens_cost_temperature.py" $t3

Write-Host "`nTask 4 is written work: task4\decision_table.md, task4\proposal.md, task4\presentation_script.md" -ForegroundColor Cyan
Write-Host "All tasks ran OK." -ForegroundColor Green
