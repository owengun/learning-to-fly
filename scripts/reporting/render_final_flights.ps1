$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
$report = 'reports\final_integration'
$video = Join-Path $report 'videos'
$null = New-Item -ItemType Directory -Force -Path $video
$localDeps = 'build-combined-full\video_deps'
if (Test-Path -LiteralPath $localDeps) { $env:PYTHONPATH = (Resolve-Path $localDeps).Path }
$renderer = Join-Path $PSScriptRoot 'render_final_flights.py'

foreach ($scenario in @{Seed=180; Tag=''}, @{Seed=181; Tag='moving_'}) {
    foreach ($condition in 'nominal', 'stress') {
        $suffix = "$($scenario.Tag)$($condition)_seed$($scenario.Seed)"
        $b = Join-Path $video "v1_$suffix.csv"
        $r = Join-Path $video "v10_$suffix.csv"
        & '.\build-combined-full\src\training_combined.exe' --variant v5 --seed $scenario.Seed --condition $condition --rollout $b --evaluate "$report\policies\v1_gru_seed0_step1480000.txt"
        if ($LASTEXITCODE) { throw 'Baseline rollout failed.' }
        & '.\build-combined-full\src\training_combined_rnn.exe' --variant v10 --seed $scenario.Seed --condition $condition --rollout $r --evaluate "$report\policies\v10_rnn_seed0_step1480000.txt"
        if ($LASTEXITCODE) { throw 'RNN rollout failed.' }
        python $renderer $b $r (Join-Path $video "flight_comparison_$($scenario.Tag)$condition.mp4") --condition (Get-Culture).TextInfo.ToTitleCase($condition)
        if ($LASTEXITCODE) { throw 'MP4 rendering failed.' }
    }
}
