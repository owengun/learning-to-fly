param(
    [int[]]$TrainingSeeds = @(3, 4, 5, 0, 1, 2),
    [ValidateSet('v5', 'v10', 'v11', 'v10-td', 'v10-recovery', 'v10-fixed')]
    [string]$Variant = 'v11',
    [ValidateSet('gru', 'rnn', 'lstm', 'rnn_no_preview', 'mlp')]
    [string]$Architecture = 'gru',
    [switch]$CompareActors,
    [string]$OutputDirectory,
    [string]$BaselineCheckpoint,
    [ValidateRange(0, 2147483628)]
    [int]$HeldoutSeedStart
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$output = "training_runs\$($Variant)_extended_confirmation"
$runTag = if ($Architecture -eq 'gru') { '' } else { "_$Architecture" }
$executable = "build-combined-full\src\training_combined$runTag.exe"
$checkpointPrefix = if ($Architecture -eq 'gru') { 'gru_actor_step_' } else { 'actor_step_' }
$testSeedStart = 100
if ($CompareActors) {
    $output = "training_runs\recurrent_comparison\$Architecture"
    $testSeedStart = 120
}
if ($OutputDirectory) { $output = $OutputDirectory }
if ($PSBoundParameters.ContainsKey('HeldoutSeedStart')) { $testSeedStart = $HeldoutSeedStart }
$null = New-Item -ItemType Directory -Force -Path $output
$baseline = 'checkpoints\2026_11_21_14_36_54_d+o+a+r+h+c-f+w+e+_t2_i50_rew2_000_adaptive_v5\gru_actor_step_1480000.txt'
if ($BaselineCheckpoint) { $baseline = $BaselineCheckpoint }
$sweep = Join-Path $PSScriptRoot 'evaluate_combined_checkpoints.ps1'
$compare = Join-Path $PSScriptRoot 'compare_combined_checkpoints.ps1'
$existing = if (!$CompareActors -and ($TrainingSeeds | Where-Object { $_ -lt 3 })) {
    Import-Csv 'training_runs\v11_checkpoint_reselection\selection.csv' | Where-Object variant -eq $Variant
}
$variantSuffix = if ($Variant -eq 'v5') { "adaptive_v5$runTag" } else { "combined_$Variant$runTag" }

function Get-FinishedRun([int]$seed) {
    Get-ChildItem checkpoints -Directory -Filter ('*_{0:D3}_{1}' -f $seed, $variantSuffix) |
        Sort-Object Name -Descending | Where-Object {
            (Test-Path -LiteralPath (Join-Path $_.FullName ($checkpointPrefix + '1500000.txt'))) -and
            (Test-Path -LiteralPath "run_summary_$($_.Name).csv")
        } | Select-Object -First 1
}

function Get-Sweep($run, $path, [int]$evalSeed, [long[]]$steps = @()) {
    $expected = if ($steps.Count) { $steps.Count } else { 151 }
    if (Test-Path -LiteralPath $path) {
        $rows = @(Import-Csv -LiteralPath $path)
        $expectedSteps = if ($steps.Count) { $steps } else { 0..150 | ForEach-Object { $_ * 10000 } }
        if ($rows.Count -eq $expected -and $rows[0].checkpoint -eq
            (Join-Path $run.FullName "$checkpointPrefix$($rows[0].step).txt") -and
            !(Compare-Object @($expectedSteps | ForEach-Object { [long]$_ }) @($rows.step | ForEach-Object { [long]$_ }))) {
            return $rows
        }
    }
    & $sweep -CheckpointDirectory $run.FullName -OutputCsv $path -Variant $Variant -Seed $evalSeed -CheckpointSteps $steps -Executable $executable
    $rows = @(Import-Csv -LiteralPath $path)
    if ($rows.Count -ne $expected) { throw "Expected $expected rows in $path." }
    $rows
}

function Get-CheckpointMeans($rows, [int]$expected) {
    $rows | Group-Object step | ForEach-Object {
        if ($_.Count -ne $expected) { throw "Incomplete evaluation for step $($_.Name)." }
        [pscustomobject]@{
            step = [long]$_.Name
            checkpoint = $_.Group[0].checkpoint
            validation_nominal = ($_.Group | Measure-Object nominal_length -Average).Average
            validation_stress = ($_.Group | Measure-Object stress_length -Average).Average
        }
    }
}

foreach ($seed in $TrainingSeeds) {
    $run = Get-FinishedRun $seed
    if (!$run -and ($seed -ge 3 -or $CompareActors)) {
        $training = @{Variant=$Variant; Seed=$seed; EvaluationSeed=0; Executable=$executable; RunTag=$runTag}
        & (Join-Path $PSScriptRoot 'run_combined_variant.ps1') @training
        $run = Get-FinishedRun $seed
    }
    if (!$run) { throw "Missing completed $Variant run for training seed $seed." }
    Write-Host "Selecting and testing $Variant training seed $seed."

    if ($seed -lt 3 -and !$CompareActors) {
        $candidate = $existing | Where-Object { [int]$_.training_seed -eq $seed }
        if (!$candidate) { throw "Missing frozen selection for $Variant seed $seed." }
    } else {
        $screening = foreach ($evalSeed in 0..2) {
            $path = if ($evalSeed -eq 0) { "training_runs\combined_$Variant$($runTag)_seed$($seed)_full\checkpoint_evaluation.csv" } else {
                Join-Path $output "seed$($seed)_screening_$evalSeed.csv"
            }
            Get-Sweep $run $path $evalSeed
        }
        $ranked = Get-CheckpointMeans $screening 3
        $topStress = $ranked | Where-Object validation_nominal -GE 465 |
            Sort-Object -Property @{Expression='validation_stress'; Descending=$true}, step | Select-Object -First 8
        $topNominal = $ranked | Sort-Object -Property @{Expression='validation_nominal'; Descending=$true},
            @{Expression='validation_stress'; Descending=$true}, step | Select-Object -First 1
        $steps = @(@($topStress) + @($topNominal) | Select-Object -ExpandProperty step | Sort-Object -Unique)
        $validation = foreach ($evalSeed in 60..69) {
            Get-Sweep $run (Join-Path $output "seed$($seed)_validation_$evalSeed.csv") $evalSeed $steps
        }
        $scores = Get-CheckpointMeans $validation 10
        $candidate = $scores | Where-Object validation_nominal -GE 480 |
            Sort-Object -Property @{Expression='validation_stress'; Descending=$true}, step | Select-Object -First 1
        if (!$candidate) {
            Write-Warning "No checkpoint met the 480-step validation floor for seed $seed. Testing the highest nominal candidate."
            $candidate = $scores | Sort-Object -Property @{Expression='validation_nominal'; Descending=$true},
                @{Expression='validation_stress'; Descending=$true}, step | Select-Object -First 1
        }
    }
    $candidate | Export-Csv -LiteralPath (Join-Path $output "seed$($seed)_selection.csv") -NoTypeInformation
    $label = "$($Variant)_seed$seed"
    $testPath = Join-Path $output ("seed{0}_test_{1}_{2}.csv" -f $seed, $testSeedStart, ($testSeedStart + 19))
    $comparison = @{
        BaselineCheckpoint = $baseline
        BaselineVariant = 'v5'
        CandidateCheckpoint = $candidate.checkpoint
        CandidateVariant = $Variant
        CandidateName = $label
        OutputCsv = $testPath
        SeedStart = $testSeedStart
        SeedCount = 20
        Executable = $executable
        BaselineExecutable = 'build-combined-full\src\training_combined.exe'
    }
    & $compare @comparison
    $test = @(Import-Csv -LiteralPath $testPath)
    $model = @($test | Where-Object model -eq $label)
    $control = @($test | Where-Object model -eq 'v1_baseline')
    if ($model.Count -ne 20 -or $control.Count -ne 20) { throw "Incomplete test panel for seed $seed." }
    $record = [ordered]@{
        training_seed = $seed
        step = $candidate.step
        nominal_floor_met = [double]$candidate.validation_nominal -ge 480
    }
    $record["$($Variant)_nominal"] = ($model | Measure-Object nominal_length -Average).Average
    $record["$($Variant)_stress"] = ($model | Measure-Object stress_length -Average).Average
    $record['v1_nominal'] = ($control | Measure-Object nominal_length -Average).Average
    $record['v1_stress'] = ($control | Measure-Object stress_length -Average).Average
    [pscustomobject]$record | Export-Csv -LiteralPath (Join-Path $output "seed$($seed)_summary.csv") -NoTypeInformation
}

$summary = foreach ($seed in $TrainingSeeds) {
    Import-Csv -LiteralPath (Join-Path $output "seed$($seed)_summary.csv")
}
$summary | Sort-Object { [int]$_.training_seed } |
    Export-Csv -LiteralPath (Join-Path $output 'summary.csv') -NoTypeInformation
if (!$CompareActors -and $Variant -eq 'v5' -and 4 -in $TrainingSeeds) {
    $v1 = Import-Csv -LiteralPath (Join-Path $output 'seed4_summary.csv')
    $v10 = Import-Csv -LiteralPath 'training_runs\v10_extended_confirmation\seed4_summary.csv'
    $v11 = Import-Csv -LiteralPath 'training_runs\v11_extended_confirmation\seed4_summary.csv'
    foreach ($other in $v10, $v11) {
        if ($other.v1_nominal -ne $v1.v1_nominal -or $other.v1_stress -ne $v1.v1_stress) {
            throw 'Reference scores differ across seed-4 evaluations. Check the evaluation panel.'
        }
    }
    $matched = @(
        [pscustomobject]@{ model='v1_seed0'; step=1480000; nominal=$v1.v1_nominal; stress=$v1.v1_stress }
        [pscustomobject]@{ model='v1_seed4'; step=$v1.step; nominal=$v1.v5_nominal; stress=$v1.v5_stress }
        [pscustomobject]@{ model='v10_seed4'; step=$v10.step; nominal=$v10.v10_nominal; stress=$v10.v10_stress }
        [pscustomobject]@{ model='v11_seed4'; step=$v11.step; nominal=$v11.v11_nominal; stress=$v11.v11_stress }
    )
    $matched | Export-Csv -LiteralPath (Join-Path $output 'matched_seed4_comparison.csv') -NoTypeInformation
    $matched | Format-Table -AutoSize
}
Write-Host "Extended $Variant confirmation completed."
