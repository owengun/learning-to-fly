param(
    [Parameter(Mandatory = $true)]
    [string]$CheckpointDirectory,

    [Parameter(Mandatory = $true)]
    [string]$OutputCsv,

    [string]$Variant = "v4",
    [string]$Executable = "build-combined-full\src\training_combined.exe",
    [int]$Seed = 0,
    [long[]]$CheckpointSteps
)

$ErrorActionPreference = "Stop"
$checkpointRoot = (Resolve-Path -LiteralPath $CheckpointDirectory).Path
$executablePath = (Resolve-Path -LiteralPath $Executable).Path
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputCsv)
$outputDirectory = [System.IO.Path]::GetDirectoryName($outputPath)
if (-not [string]::IsNullOrEmpty($outputDirectory)) {
    [System.IO.Directory]::CreateDirectory($outputDirectory) | Out-Null
}

$checkpoints = Get-ChildItem -LiteralPath $checkpointRoot -Filter "*actor_step_*.txt" |
    ForEach-Object {
        if ($_.BaseName -notmatch '^(?:gru_)?actor_step_(\d+)$') {
            return
        }
        [PSCustomObject]@{
            Step = [int64]$Matches[1]
            Path = $_.FullName
        }
    } |
    Sort-Object Step

if ($CheckpointSteps) {
    $checkpoints = @($checkpoints | Where-Object { $_.Step -in $CheckpointSteps })
    if ($checkpoints.Count -ne @($CheckpointSteps | Sort-Object -Unique).Count) {
        throw 'One or more requested checkpoint steps were not found.'
    }
}

if (-not $checkpoints) {
    throw "No GRU actor checkpoints found in $checkpointRoot"
}

$evaluationIndex = 0
$results = foreach ($checkpoint in $checkpoints) {
    $evaluationIndex++
    $output = & $executablePath --variant $Variant --seed $Seed --evaluate $checkpoint.Path 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed for $($checkpoint.Path):`n$($output -join [Environment]::NewLine)"
    }
    $text = $output -join "`n"
    $nominal = [regex]::Match($text, 'nominal:\s+length=([^,]+),\s+tracking_error=([^,]+),\s+return=([^\r\n]+)')
    $stress = [regex]::Match($text, 'stress:\s+length=([^,]+),\s+tracking_error=([^,]+),\s+return=([^\r\n]+)')
    if (-not $nominal.Success -or -not $stress.Success) {
        throw "Could not parse evaluation output for $($checkpoint.Path)"
    }

    $row = [PSCustomObject]@{
        step = $checkpoint.Step
        nominal_length = [double]$nominal.Groups[1].Value
        nominal_error = [double]$nominal.Groups[2].Value
        nominal_return = [double]$nominal.Groups[3].Value
        stress_length = [double]$stress.Groups[1].Value
        stress_error = [double]$stress.Groups[2].Value
        stress_return = [double]$stress.Groups[3].Value
        checkpoint = $checkpoint.Path
    }
    Write-Host ("[{0}/{1}] step {2}: nominal={3:F1}, stress={4:F1}" -f
        $evaluationIndex, $checkpoints.Count, $row.step, $row.nominal_length, $row.stress_length)
    $row
}

$results | Export-Csv -LiteralPath $outputPath -NoTypeInformation
Write-Host "Saved $($results.Count) evaluations to $outputPath"
