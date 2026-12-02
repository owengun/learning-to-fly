$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath (Join-Path $scripts '..')

$source = 'training_runs\v11_confirmation'
$output = 'training_runs\v11_checkpoint_reselection'
$null = New-Item -ItemType Directory -Path $output -Force
$exe = (Resolve-Path 'build-combined-full\src\training_combined.exe').Path
$baseline = (Resolve-Path 'checkpoints\2026_11_21_14_36_54_d+o+a+r+h+c-f+w+e+_t2_i50_rew2_000_adaptive_v5\gru_actor_step_1480000.txt').Path
$nominalFloor = 480

function Read-Metrics($variant, $checkpoint, $seed) {
    $nativeOutput = & $exe --variant $variant --seed $seed --evaluate $checkpoint 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $checkpoint at seed $seed." }
    $log = $nativeOutput -join [Environment]::NewLine
    $nominal = [regex]::Match($log, 'nominal:\s+length=([\d.]+)')
    $stress = [regex]::Match($log, 'stress:\s+length=([\d.]+)')
    if (!$nominal.Success -or !$stress.Success) { throw "Missing metrics for $checkpoint at seed $seed." }
    [pscustomobject]@{
        eval_seed = $seed
        nominal = [double]$nominal.Groups[1].Value
        stress = [double]$stress.Groups[1].Value
    }
}

$shortlist = foreach ($variant in 'v10', 'v11') {
    foreach ($trainSeed in 0..2) {
        $label = "$($variant)_seed$trainSeed"
        $previous = Import-Csv (Join-Path $source "$($label)_selection.csv")
        $historical = foreach ($evalSeed in 0..2) {
            $file = Join-Path $source "$($label)_validation_seed$evalSeed.csv"
            if (!(Test-Path -LiteralPath $file) -and $evalSeed -eq 0) {
                $file = "training_runs\combined_$($label)_full\checkpoint_evaluation.csv"
            }
            $rows = @(Import-Csv -LiteralPath $file)
            if ($rows.Count -ne 151) { throw "Expected 151 rows in $file." }
            $rows
        }
        $ranked = $historical | Group-Object step | ForEach-Object {
            if ($_.Count -ne 3) { throw "Missing or duplicate validation rows for $label, step $($_.Name)." }
            [pscustomobject]@{
                variant = $variant
                training_seed = $trainSeed
                step = [int]$_.Name
                nominal = ($_.Group | Measure-Object nominal_length -Average).Average
                stress = ($_.Group | Measure-Object stress_length -Average).Average
                checkpoint = $_.Group[0].checkpoint
                previous = [int]$_.Name -eq [int]$previous.step
            }
        }
        $top = $ranked | Where-Object nominal -GE 465 |
            Sort-Object -Property @{Expression='stress'; Descending=$true}, step | Select-Object -First 8
        $nominalLeader = $ranked |
            Sort-Object -Property @{Expression='nominal'; Descending=$true}, @{Expression='stress'; Descending=$true}, step |
            Select-Object -First 1
        @($top) + @($nominalLeader) + @($ranked | Where-Object previous) |
            Sort-Object -Property step -Unique
    }
}

$shortlist | Export-Csv -LiteralPath (Join-Path $output 'shortlist.csv') -NoTypeInformation
$validation = foreach ($candidate in $shortlist) {
    Write-Host "Validating $($candidate.variant) seed $($candidate.training_seed), step $($candidate.step)"
    foreach ($seed in 60..69) {
        Read-Metrics $candidate.variant $candidate.checkpoint $seed |
            Select-Object *, @{Name='variant'; Expression={$candidate.variant}},
                @{Name='training_seed'; Expression={$candidate.training_seed}},
                @{Name='step'; Expression={$candidate.step}}
    }
}
$validation | Export-Csv -LiteralPath (Join-Path $output 'validation_seeds60_69.csv') -NoTypeInformation

$selected = foreach ($group in ($shortlist | Group-Object variant,training_seed)) {
    $scores = foreach ($candidate in $group.Group) {
        $rows = @($validation | Where-Object {
            $_.variant -eq $candidate.variant -and $_.training_seed -eq $candidate.training_seed -and $_.step -eq $candidate.step
        })
        if ($rows.Count -ne 10) { throw "Expected ten validation results for $($group.Name), step $($candidate.step)." }
        [pscustomobject]@{
            variant = $candidate.variant
            training_seed = $candidate.training_seed
            step = $candidate.step
            checkpoint = $candidate.checkpoint
            validation_nominal = ($rows | Measure-Object nominal -Average).Average
            validation_stress = ($rows | Measure-Object stress -Average).Average
        }
    }
    $winner = $scores | Where-Object validation_nominal -GE $nominalFloor |
        Sort-Object -Property @{Expression='validation_stress'; Descending=$true}, step | Select-Object -First 1
    if (!$winner) { Write-Warning "$($group.Name) has no checkpoint meeting the nominal floor." }
    $winner
}
$selected | Export-Csv -LiteralPath (Join-Path $output 'selection.csv') -NoTypeInformation

$tests = foreach ($seed in 80..99) {
    Read-Metrics v5 $baseline $seed | Select-Object *, @{Name='variant'; Expression={'v1'}},
        @{Name='training_seed'; Expression={0}}, @{Name='step'; Expression={1480000}},
        @{Name='selection'; Expression={'baseline'}}
}
foreach ($group in ($shortlist | Group-Object variant,training_seed)) {
    $previous = $group.Group | Where-Object previous
    $winner = $selected | Where-Object { $_.variant -eq $previous.variant -and $_.training_seed -eq $previous.training_seed }
    Write-Host "Testing $($group.Name)"
    foreach ($seed in 80..99) {
        $original = Read-Metrics $previous.variant $previous.checkpoint $seed
        $tests += $original | Select-Object *, @{Name='variant'; Expression={$previous.variant}},
            @{Name='training_seed'; Expression={$previous.training_seed}}, @{Name='step'; Expression={$previous.step}},
            @{Name='selection'; Expression={'previous'}}
        if ($winner) {
            $current = if ($winner.step -eq $previous.step) { $original } else {
                Read-Metrics $winner.variant $winner.checkpoint $seed
            }
            $tests += $current | Select-Object *, @{Name='variant'; Expression={$winner.variant}},
                @{Name='training_seed'; Expression={$winner.training_seed}}, @{Name='step'; Expression={$winner.step}},
                @{Name='selection'; Expression={'reselected'}}
        }
    }
}
$tests | Export-Csv -LiteralPath (Join-Path $output 'test_seeds80_99.csv') -NoTypeInformation
$summary = $tests | Group-Object variant,training_seed,selection | ForEach-Object {
    if ($_.Count -ne 20) { throw "Expected twenty test evaluations for $($_.Name)." }
    $first = $_.Group[0]
    [pscustomobject]@{
        variant = $first.variant
        training_seed = $first.training_seed
        selection = $first.selection
        step = $first.step
        nominal = ($_.Group | Measure-Object nominal -Average).Average
        stress = ($_.Group | Measure-Object stress -Average).Average
    }
}
$summary | Export-Csv -LiteralPath (Join-Path $output 'summary.csv') -NoTypeInformation
$summary | Format-Table -AutoSize
