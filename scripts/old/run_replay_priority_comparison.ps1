$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath (Join-Path $scripts '..')
$output = 'training_runs\replay_priority_comparison'
$summary = @()

foreach ($seed in 4, 0, 5) {
    foreach ($variant in 'v10', 'v10-td', 'v10-recovery') {
        $directory = Join-Path $output $variant
        $settings = @{
            Variant = $variant
            Architecture = 'rnn'
            CompareActors = $true
            TrainingSeeds = @($seed)
            OutputDirectory = $directory
            HeldoutSeedStart = 160
        }
        & (Join-Path $scripts 'run_v11_extended_confirmation.ps1') @settings
        $candidate = Import-Csv -LiteralPath (Join-Path $directory "seed$($seed)_selection.csv")
        $test = @(Import-Csv -LiteralPath (Join-Path $directory "seed$($seed)_test_160_179.csv") |
            Where-Object model -eq "$($variant)_seed$seed")
        if ($test.Count -ne 20 -or @($test | Where-Object {
            $_.nominal_recovery_successes -eq '' -or $_.nominal_recovery_failures -eq '' -or
            $_.stress_recovery_successes -eq '' -or $_.stress_recovery_failures -eq ''
        }).Count) {
            throw "Incomplete priority experiment evaluation for $variant seed $seed."
        }
        $record = [ordered]@{
            variant = $variant
            training_seed = $seed
            step = $candidate.step
            nominal_floor_met = [double]$candidate.validation_nominal -ge 480
        }
        foreach ($condition in 'nominal', 'stress') {
            $record["$($condition)_length"] = ($test | Measure-Object "$($condition)_length" -Average).Average
            $record["$($condition)_error"] = ($test | Measure-Object "$($condition)_error" -Average).Average
            $successes = ($test | Measure-Object "$($condition)_recovery_successes" -Sum).Sum
            $failures = ($test | Measure-Object "$($condition)_recovery_failures" -Sum).Sum
            $record["$($condition)_recovery_events"] = $successes + $failures
            $record["$($condition)_recovery_rate"] = if ($successes + $failures -gt 0) {
                $successes / ($successes + $failures)
            }
        }
        $summary += [pscustomobject]$record
        $summary | Export-Csv -LiteralPath (Join-Path $output 'summary.csv') -NoTypeInformation
    }
}
Write-Host 'Replay priority comparison completed.'
