param(
    [Parameter(Mandatory = $true)]
    [string]$BaselineCheckpoint,

    [Parameter(Mandatory = $true)]
    [string]$CandidateCheckpoint,

    [Parameter(Mandatory = $true)]
    [string]$OutputCsv,

    [ValidateRange(1, 1000000)]
    [int]$SeedCount = 10,
    [string]$BaselineName = "v1_baseline",
    [string]$CandidateName = "candidate",
    [string]$BaselineVariant = "v5",
    [string]$CandidateVariant = "v4",
    [string]$Executable = "build-combined-full\src\training_combined.exe",
    [ValidateRange(0, 2146483647)]
    [int]$SeedStart = 0,
    [string]$BaselineExecutable = $Executable
)

$ErrorActionPreference = "Stop"
$executablePath = (Resolve-Path -LiteralPath $Executable).Path
$models = @(
    [PSCustomObject]@{
        name = $BaselineName
        variant = $BaselineVariant
        executable = (Resolve-Path -LiteralPath $BaselineExecutable).Path
        checkpoint = (Resolve-Path -LiteralPath $BaselineCheckpoint).Path
    },
    [PSCustomObject]@{
        name = $CandidateName
        variant = $CandidateVariant
        executable = $executablePath
        checkpoint = (Resolve-Path -LiteralPath $CandidateCheckpoint).Path
    }
)

function Invoke-CheckpointEvaluation {
    param($Model, [int]$Seed)
    $output = & $Model.executable --variant $Model.variant --seed $Seed --evaluate $Model.checkpoint 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed for $($Model.name), seed ${Seed}:`n$($output -join [Environment]::NewLine)"
    }
    $text = $output -join "`n"
    $nominal = [regex]::Match($text, 'nominal:\s+length=([^,]+),\s+tracking_error=([^,]+),\s+return=([^\r\n]+)')
    $stress = [regex]::Match($text, 'stress:\s+length=([^,]+),\s+tracking_error=([^,]+),\s+return=([^\r\n]+)')
    $nominalRecovery = [regex]::Match($text, 'nominal recovery: successes=(\d+), failures=(\d+)')
    $stressRecovery = [regex]::Match($text, 'stress recovery: successes=(\d+), failures=(\d+)')
    if (-not $nominal.Success -or -not $stress.Success) {
        throw "Could not parse evaluation output for $($Model.name), seed $Seed"
    }
    [PSCustomObject]@{
        model = $Model.name
        seed = $Seed
        nominal_length = [double]$nominal.Groups[1].Value
        nominal_error = [double]$nominal.Groups[2].Value
        nominal_return = [double]$nominal.Groups[3].Value
        stress_length = [double]$stress.Groups[1].Value
        stress_error = [double]$stress.Groups[2].Value
        stress_return = [double]$stress.Groups[3].Value
        nominal_recovery_successes = $(if ($nominalRecovery.Success) { [int]$nominalRecovery.Groups[1].Value })
        nominal_recovery_failures = $(if ($nominalRecovery.Success) { [int]$nominalRecovery.Groups[2].Value })
        stress_recovery_successes = $(if ($stressRecovery.Success) { [int]$stressRecovery.Groups[1].Value })
        stress_recovery_failures = $(if ($stressRecovery.Success) { [int]$stressRecovery.Groups[2].Value })
        checkpoint = $Model.checkpoint
    }
}

$rows = foreach ($seed in $SeedStart..($SeedStart + $SeedCount - 1)) {
    foreach ($model in $models) {
        $row = Invoke-CheckpointEvaluation -Model $model -Seed $seed
        Write-Host ("seed {0}, {1}: nominal={2:F1}, stress={3:F1}" -f
            $seed, $model.name, $row.nominal_length, $row.stress_length)
        $row
    }
}

$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputCsv)
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($outputPath)) | Out-Null
$rows | Export-Csv -LiteralPath $outputPath -NoTypeInformation

foreach ($model in $models) {
    $selected = @($rows | Where-Object model -eq $model.name)
    $nominalMean = ($selected | Measure-Object nominal_length -Average).Average
    $stressMean = ($selected | Measure-Object stress_length -Average).Average
    $nominalErrorMean = ($selected | Measure-Object nominal_error -Average).Average
    $stressErrorMean = ($selected | Measure-Object stress_error -Average).Average
    Write-Host ("{0} mean over {1} seeds ({2} episodes/condition): nominal={3:F3}, stress={4:F3}, errors={5:F5}/{6:F5}" -f
        $model.name, $SeedCount, (30 * $SeedCount), $nominalMean, $stressMean, $nominalErrorMean, $stressErrorMean)
}
Write-Host "Saved repeated evaluation to $outputPath"
