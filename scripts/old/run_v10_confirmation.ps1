$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath (Join-Path $scripts '..')

$baseline = Get-ChildItem checkpoints -Directory -Filter '2026_11_21_14_36_54*_000_adaptive_v5'
$baselineCheckpoint = (Resolve-Path -LiteralPath (Join-Path $baseline.FullName 'gru_actor_step_1480000.txt')).Path

foreach ($seed in 1, 2) {
    $output = "training_runs\combined_v10_seed${seed}_full"
    $sweep = Join-Path $output 'checkpoint_evaluation.csv'
    $heldout = Join-Path $output 'heldout_seeds20_39.csv'

    & (Join-Path $scripts 'run_combined_variant.ps1') -Variant v10 -Seed $seed -EvaluationSeed 0
    $rows = @(Import-Csv -LiteralPath $sweep)
    if ($rows.Count -ne 151) {
        throw "Expected 151 checkpoints for v10 seed $seed."
    }
    $candidate = $rows | Sort-Object -Property @(
        @{ Expression = { [double]$_.nominal_length + [double]$_.stress_length }; Descending = $true }
        @{ Expression = { [int64]$_.step }; Descending = $false }
    ) | Select-Object -First 1

    & (Join-Path $scripts 'compare_combined_checkpoints.ps1') `
        -BaselineCheckpoint $baselineCheckpoint -BaselineVariant v5 `
        -CandidateCheckpoint $candidate.checkpoint -CandidateVariant v10 `
        -CandidateName "v10_seed$seed" -OutputCsv $heldout -SeedStart 20 -SeedCount 20
    if (@(Import-Csv -LiteralPath $heldout).Count -ne 40) {
        throw "Expected 40 held-out results for v10 seed $seed."
    }
}
