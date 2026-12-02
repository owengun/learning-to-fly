$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath (Join-Path $scripts '..')

$settings = @{
    Variant = 'v10'
    Architecture = 'rnn'
    CompareActors = $true
    TrainingSeeds = @(1, 3, 5)
    OutputDirectory = 'training_runs\rnn_confirmation'
    HeldoutSeedStart = 140
}
& (Join-Path $scripts 'run_v11_extended_confirmation.ps1') @settings

$rows = @(Import-Csv -LiteralPath 'training_runs\rnn_confirmation\summary.csv')
if ($rows.Count -ne 3) { throw 'Expected results for three RNN training seeds.' }
$nominal = ($rows | Measure-Object v10_nominal -Average).Average
$stress = ($rows | Measure-Object v10_stress -Average).Average
$reference = $rows[0]
$stressWins = @($rows | Where-Object { [double]$_.v10_stress -gt [double]$_.v1_stress }).Count
Write-Host ('RNN confirmation completed. Nominal={0:F3} (v1={1}), Stress={2:F3} (v1={3}), Stress wins={4}/3.' -f
    $nominal, $reference.v1_nominal, $stress, $reference.v1_stress, $stressWins)
