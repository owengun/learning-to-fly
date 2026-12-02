param([switch]$ComparisonOnly)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$report = 'reports\final_integration'
$weights = Join-Path $report 'policies'
$seeds = @(0, 4, 5)
$rnnExe = 'build-combined-full\src\training_combined_rnn.exe'
$gruExe = 'build-combined-full\src\training_combined.exe'
$baseline = Join-Path $weights 'v1_gru_seed0_step1480000.txt'
$compare = Join-Path $PSScriptRoot 'compare_combined_checkpoints.ps1'
$null = New-Item -ItemType Directory -Force -Path (Join-Path $report 'results')

$summary = foreach ($seed in $seeds) {
    $checkpoints = @(Get-ChildItem -LiteralPath $weights -Filter "v10_rnn_seed$($seed)_step*.txt")
    if ($checkpoints.Count -ne 1) { throw "Expected one frozen RNN policy for seed $seed." }
    $path = Join-Path $report "results\baseline_comparison_seed$seed.csv"
    $settings = @{
        BaselineCheckpoint = $baseline; BaselineVariant = 'v5'; BaselineExecutable = $gruExe
        CandidateCheckpoint = $checkpoints[0].FullName; CandidateVariant = 'v10'; CandidateName = "rnn_seed$seed"
        Executable = $rnnExe; OutputCsv = $path; SeedStart = 180; SeedCount = 20
    }
    & $compare @settings
    $rows = @(Import-Csv -LiteralPath $path)
    foreach ($group in ($rows | Group-Object model)) {
        if ($group.Count -ne 20) { throw "Expected 20 evaluations per model in $path." }
        [pscustomobject]@{
            training_seed = $seed
            model = $group.Name
            nominal_steps = ($group.Group | Measure-Object nominal_length -Average).Average
            stress_steps = ($group.Group | Measure-Object stress_length -Average).Average
            nominal_error_m = ($group.Group | Measure-Object nominal_error -Average).Average
            stress_error_m = ($group.Group | Measure-Object stress_error -Average).Average
        }
    }
}
$summary | Export-Csv -LiteralPath (Join-Path $report 'results\baseline_comparison.csv') -NoTypeInformation
if ($ComparisonOnly) { return }

$controls = @(
    @{Name='fixed_difficulty'; Variant='v10-fixed'; Architecture='rnn'}
    @{Name='masked_preview'; Variant='v10'; Architecture='rnn_no_preview'}
    @{Name='feedforward'; Variant='v10'; Architecture='mlp'}
)
$ablationRows = @()
foreach ($control in $controls) {
    $directory = Join-Path $report "results\$($control.Name)"
    $options = @{
        Variant = $control.Variant; Architecture = $control.Architecture; CompareActors = $true
        OutputDirectory = $directory; HeldoutSeedStart = 180; BaselineCheckpoint = $baseline
    }
    foreach ($seed in $seeds) {
        & (Join-Path $PSScriptRoot 'run_v11_extended_confirmation.ps1') @options -TrainingSeeds $seed
        $test = Import-Csv -LiteralPath (Join-Path $directory "seed$($seed)_test_180_199.csv") |
            Where-Object model -ne 'v1_baseline'
        if (@($test).Count -ne 20) { throw "Incomplete ablation test for $($control.Name), seed $seed." }
        $selection = Import-Csv -LiteralPath (Join-Path $directory "seed$($seed)_selection.csv")
        $ablationRows += [pscustomobject]@{
            control = $control.Name
            training_seed = $seed
            step = $selection.step
            nominal_floor_met = [double]$selection.validation_nominal -ge 480
            nominal_steps = ($test | Measure-Object nominal_length -Average).Average
            stress_steps = ($test | Measure-Object stress_length -Average).Average
            nominal_error_m = ($test | Measure-Object nominal_error -Average).Average
            stress_error_m = ($test | Measure-Object stress_error -Average).Average
        }
        $ablationRows | Export-Csv -LiteralPath (Join-Path $report 'results\ablation.csv') -NoTypeInformation
    }
}
Write-Host 'Final integration comparison and ablations completed.'
