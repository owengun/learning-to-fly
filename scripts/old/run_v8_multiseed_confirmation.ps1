param(
    [Parameter(Mandatory = $true)]
    [int]$Seed1ProcessId,

    [Parameter(Mandatory = $true)]
    [string]$Seed1CheckpointDirectory,

    [int64]$Steps = 1500001,
    [string]$Executable = "build-combined-full\src\training_combined.exe"
)

$ErrorActionPreference = "Stop"
$scripts = Split-Path -Parent $PSScriptRoot
$workspace = (Resolve-Path -LiteralPath (Join-Path $scripts "..")).Path
Set-Location -LiteralPath $workspace
$executablePath = (Resolve-Path -LiteralPath $Executable).Path
$evaluationScript = Join-Path $scripts "evaluate_combined_checkpoints.ps1"
$statusDirectory = Join-Path $workspace "training_runs\v8_multiseed_confirmation"
[System.IO.Directory]::CreateDirectory($statusDirectory) | Out-Null
$statusLog = Join-Path $statusDirectory "pipeline.log"

function Write-Status([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $statusLog -Append
}

Write-Status "Waiting for the already-running seed 1 process (PID $Seed1ProcessId)."
Wait-Process -Id $Seed1ProcessId -ErrorAction SilentlyContinue

Write-Status "Seed 1 training finished; evaluating every checkpoint."
& $evaluationScript `
    -CheckpointDirectory $Seed1CheckpointDirectory `
    -OutputCsv "training_runs\combined_v8_seed1_full\checkpoint_evaluation.csv" `
    -Variant v8 `
    -Seed 1
if ($LASTEXITCODE -ne 0) {
    throw "Seed 1 checkpoint evaluation failed with exit code $LASTEXITCODE"
}

$seed2Start = Get-Date
Write-Status "Starting seed 2 training for $Steps steps."
& $executablePath --variant v8 --seed 2 --steps $Steps
if ($LASTEXITCODE -ne 0) {
    throw "Seed 2 training failed with exit code $LASTEXITCODE"
}

$seed2Directory = Get-ChildItem -LiteralPath (Join-Path $workspace "checkpoints") -Directory |
    Where-Object {
        $_.Name -like "*_002_combined_v8" -and $_.CreationTime -ge $seed2Start.AddMinutes(-1)
    } |
    Sort-Object CreationTime -Descending |
    Select-Object -First 1
if (-not $seed2Directory) {
    throw "Could not locate the seed 2 v8 checkpoint directory."
}

Write-Status "Seed 2 training finished; evaluating every checkpoint in $($seed2Directory.FullName)."
& $evaluationScript `
    -CheckpointDirectory $seed2Directory.FullName `
    -OutputCsv "training_runs\combined_v8_seed2_full\checkpoint_evaluation.csv" `
    -Variant v8 `
    -Seed 2
if ($LASTEXITCODE -ne 0) {
    throw "Seed 2 checkpoint evaluation failed with exit code $LASTEXITCODE"
}

Write-Status "Seed 1 and seed 2 training and checkpoint sweeps completed."
