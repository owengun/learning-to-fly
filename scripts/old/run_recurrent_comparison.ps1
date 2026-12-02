$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath (Join-Path $scripts '..')
$seeds = @(0, 2, 4)
$actors = @('rnn', 'lstm', 'gru')
$output = 'training_runs\recurrent_comparison'
$rows = @()

foreach ($seed in $seeds) {
    foreach ($actor in $actors) {
        & (Join-Path $scripts 'run_v11_extended_confirmation.ps1') -Variant v10 -Architecture $actor -CompareActors -TrainingSeeds $seed
        $score = Import-Csv -LiteralPath (Join-Path $output "$actor\seed$($seed)_summary.csv")
        $rows += [pscustomobject]@{
            actor = $actor
            training_seed = $seed
            step = $score.step
            nominal_floor_met = $score.nominal_floor_met
            nominal = $score.v10_nominal
            stress = $score.v10_stress
            v1_nominal = $score.v1_nominal
            v1_stress = $score.v1_stress
        }
        $rows | Export-Csv -LiteralPath (Join-Path $output 'summary.csv') -NoTypeInformation
    }
}
Write-Host 'Recurrent architecture comparison completed.'
