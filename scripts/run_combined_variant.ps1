param(
    [Parameter(Mandatory = $true)]
    [string]$Variant,

    [int]$Seed = 0,
    [int64]$Steps = 1500001,
    [string]$Executable = "build-combined-full\src\training_combined.exe",
    [int]$EvaluationSeed = $Seed,
    [string]$RunTag = ''
)

$ErrorActionPreference = "Stop"
$workspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $workspace
$executablePath = (Resolve-Path -LiteralPath $Executable).Path
$evaluationScript = Join-Path $PSScriptRoot "evaluate_combined_checkpoints.ps1"
$outputDirectory = Join-Path $workspace ("training_runs\combined_{0}{1}_seed{2}_full" -f $Variant, $RunTag, $Seed)
[System.IO.Directory]::CreateDirectory($outputDirectory) | Out-Null
$logPath = Join-Path $outputDirectory "pipeline.log"

function Write-Status([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $logPath -Append
}

$start = Get-Date
Write-Status "Starting $Variant seed $Seed for $Steps steps."
& $executablePath --variant $Variant --seed $Seed --steps $Steps
if ($LASTEXITCODE -ne 0) {
    throw "$Variant seed $Seed failed with exit code $LASTEXITCODE"
}

$variantSuffix = if ($Variant -eq 'v5') { 'adaptive_v5' } else { "combined_$Variant" }
$seedToken = "_{0:D3}_{1}{2}" -f $Seed, $variantSuffix, $RunTag
$checkpointDirectory = Get-ChildItem -LiteralPath (Join-Path $workspace "checkpoints") -Directory |
    Where-Object {
        $_.Name.EndsWith($seedToken) -and $_.CreationTime -ge $start.AddMinutes(-1)
    } |
    Sort-Object CreationTime -Descending |
    Select-Object -First 1
if (-not $checkpointDirectory) {
    throw "Could not locate the $Variant seed $Seed checkpoint directory."
}

Write-Status "Training finished; evaluating every checkpoint in $($checkpointDirectory.FullName)."
& $evaluationScript `
    -CheckpointDirectory $checkpointDirectory.FullName `
    -OutputCsv (Join-Path $outputDirectory "checkpoint_evaluation.csv") `
    -Executable $executablePath `
    -Variant $Variant `
    -Seed $EvaluationSeed
if ($LASTEXITCODE -ne 0) {
    throw "$Variant seed $Seed checkpoint evaluation failed with exit code $LASTEXITCODE"
}

Write-Status "Training and checkpoint sweep completed."
