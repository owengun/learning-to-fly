$ErrorActionPreference = 'Stop'
$scripts = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath (Join-Path $scripts '..')

$output = 'training_runs\v11_confirmation'
$null = New-Item -ItemType Directory -Force -Path $output
$baseline = Get-Item -LiteralPath 'checkpoints\2026_11_21_14_36_54_d+o+a+r+h+c-f+w+e+_t2_i50_rew2_000_adaptive_v5\gru_actor_step_1480000.txt'
$nominalFloor = 480
$sweepScript = Join-Path $scripts 'evaluate_combined_checkpoints.ps1'
$compareScript = Join-Path $scripts 'compare_combined_checkpoints.ps1'

$results = @()
# Train v11 sequentially, then apply the same selection rule to v10.
foreach ($variant in 'v11', 'v10') {
    foreach ($seed in 0..2) {
        $label = "${variant}_seed$seed"
        $run = Get-ChildItem checkpoints -Directory -Filter ('*_{0:D3}_combined_{1}' -f $seed, $variant) |
            Sort-Object Name -Descending |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'gru_actor_step_1500000.txt') } |
            Select-Object -First 1
        if (!$run -and $variant -eq 'v11') {
            & (Join-Path $scripts 'run_combined_variant.ps1') -Variant v11 -Seed $seed -EvaluationSeed 0
            $run = Get-ChildItem checkpoints -Directory -Filter ('*_{0:D3}_combined_v11' -f $seed) |
                Sort-Object Name -Descending | Select-Object -First 1
        }
        if (!$run -or !(Test-Path -LiteralPath (Join-Path $run.FullName 'gru_actor_step_1500000.txt'))) {
            throw "Missing final checkpoint for $label."
        }

        $validation = foreach ($evalSeed in 0..2) {
            $path = Join-Path $output "${label}_validation_seed$evalSeed.csv"
            $existingSweep = "training_runs\combined_${variant}_seed${seed}_full\checkpoint_evaluation.csv"
            if ($evalSeed -eq 0 -and (Test-Path -LiteralPath $existingSweep)) {
                $existingRows = @(Import-Csv -LiteralPath $existingSweep)
                $firstCheckpoint = Join-Path $run.FullName 'gru_actor_step_0.txt'
                if ($existingRows.Count -eq 151 -and $existingRows[0].checkpoint -eq $firstCheckpoint -and
                    ($variant -eq 'v11' -or $seed -eq 0)) {
                    $path = $existingSweep
                }
            }
            if ($path -ne $existingSweep) {
                & $sweepScript -CheckpointDirectory $run.FullName -OutputCsv $path -Variant $variant -Seed $evalSeed
            }
            $rows = @(Import-Csv -LiteralPath $path)
            if ($rows.Count -ne 151) { throw "Expected 151 checkpoints for $label." }
            $rows
        }
        $ranked = $validation | Group-Object step | ForEach-Object {
            $group = $_.Group
            [pscustomobject]@{
                step = [int]$_.Name
                nominal = ($group | Measure-Object nominal_length -Average).Average
                stress = ($group | Measure-Object stress_length -Average).Average
                checkpoint = $group[0].checkpoint
            }
        }
        $qualified = @($ranked | Where-Object nominal -GE $nominalFloor |
            Sort-Object -Property @{Expression='stress'; Descending=$true}, step)
        $candidate = if ($qualified.Count) { $qualified[0] } else {
            $ranked | Sort-Object -Property @{Expression='nominal'; Descending=$true},
                @{Expression='stress'; Descending=$true}, step | Select-Object -First 1
        }
        Write-Host ("{0} selected step {1}, validation nominal={2:F1}, stress={3:F1}, floor met={4}" -f
            $label, $candidate.step, $candidate.nominal, $candidate.stress, ($qualified.Count -gt 0))
        $candidate | Select-Object *, @{Name='nominal_floor_met'; Expression={$qualified.Count -gt 0}} |
            Export-Csv -LiteralPath (Join-Path $output "${label}_selection.csv") -NoTypeInformation
        $heldoutPath = Join-Path $output "${label}_heldout.csv"
        & $compareScript -BaselineCheckpoint $baseline.FullName -BaselineVariant v5 `
            -CandidateCheckpoint $candidate.checkpoint -CandidateVariant $variant -CandidateName $label `
            -OutputCsv $heldoutPath -SeedStart 40 -SeedCount 20
        $heldout = @(Import-Csv -LiteralPath $heldoutPath)
        $modelRows = @($heldout | Where-Object model -eq $label)
        $baselineRows = @($heldout | Where-Object model -eq 'v1_baseline')
        if ($modelRows.Count -ne 20 -or $baselineRows.Count -ne 20) {
            throw "Expected 20 held-out evaluations per model for $label."
        }
        $results += [pscustomobject]@{
            variant = $variant
            training_seed = $seed
            step = $candidate.step
            nominal_floor_met = $qualified.Count -gt 0
            nominal = ($modelRows | Measure-Object nominal_length -Average).Average
            stress = ($modelRows | Measure-Object stress_length -Average).Average
            baseline_nominal = ($baselineRows | Measure-Object nominal_length -Average).Average
            baseline_stress = ($baselineRows | Measure-Object stress_length -Average).Average
        }
        $results | Export-Csv -LiteralPath (Join-Path $output 'summary.csv') -NoTypeInformation
    }
}
