# Final adaptive-curriculum experiment (v5)

This directory contains the analysis, checkpoint-selection, and held-out stress evaluation artifacts for the adaptive curriculum v5 study. The underlying C++ training and stress-evaluation engines have been promoted into the unified core (`src/steps/adaptive_curriculum.h`, `src/steps/stress_evaluation.h`) and are executed through `./build/src/training_headless` and `./build/src/evaluate_models`.

## What is implemented

- TD3 training for 400,000 interactions with 25,000-step checkpoints (`--mode adaptive`)
- Performance-gated force, mass, and reward curriculum with nominal and severe-stress validation gates and rollback
- Diagnostic force, mass, and reward ablations (`--variant v5 | force-only | mass-only | force-mass-fixed`)
- Precision-constrained checkpoint selection without reading held-out test data (`select_checkpoints.py`)
- Paired, five-seed evaluation on a 16-condition held-out force/mass grid (`evaluate_models --stress-eval`)

## Layout

- `select_checkpoints.py`: validation-only checkpoint selection
- `analyze_training.py`: curriculum-exposure audit
- `analyze_heldout.py`: paired five-seed held-out analysis
- `analyze_ablation.py`: seed-2 diagnostic ablation analysis
- `analysis/`: compact derived result tables and JSON summaries
- `heldout_stress_v5_raw.csv`, `heldout_stress_v5_400_raw.csv`, `heldout_ablation_seed2_raw.csv`: archived evaluation CSVs

## Build

Configure and build from the repository root:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build -j8 --target training_headless evaluate_models
```

## Train & Evaluate

Train the 5-seed baseline (`--mode hover`) and adaptive curriculum v5 (`--mode adaptive`) for seeds `0..4`:

```bash
mkdir -p experiments/adaptive_curriculum_v5/run
cd experiments/adaptive_curriculum_v5/run
../../../build/src/training_headless --mode hover --seed 0
../../../build/src/training_headless --mode adaptive --variant v5 --seed 0
```

Diagnostic single-seed ablations use `--variant force-only`, `--variant mass-only`, or `--variant force-mass-fixed`.

Select checkpoints and audit promoted-stage exposure from the repository root:

```bash
cd ../../..
python3 experiments/adaptive_curriculum_v5/select_checkpoints.py
python3 experiments/adaptive_curriculum_v5/analyze_training.py
```

Run the 16-condition held-out stress evaluation (`force ∈ {1.25, 1.75, 2.5, 3.5}`, `mass ∈ {1.025, 1.075, 1.15, 1.25}`):

```bash
./build/src/evaluate_models --stress-eval OUTPUT.csv LABEL SEED CHECKPOINT.h5 [...]
python3 experiments/adaptive_curriculum_v5/analyze_heldout.py
python3 experiments/adaptive_curriculum_v5/analyze_ablation.py
```

## Verified result

Five 400k-interaction runs were completed. The selector chose checkpoints at 250k, 350k, 350k, 350k, and 325k interactions. Compared with the five-seed baseline over all 16 held-out conditions, the selected actors achieved:

- mean episode length: `+36.518` steps (`+9.71%`), paired bootstrap 95% CI `[14.913, 58.122]`, improved in 5/5 seeds
- success rate: `+0.09819` (`+9.82` percentage points), paired bootstrap 95% CI `[0.03495, 0.16211]`, improved in 5/5 seeds
- mean position error: `-0.007264 m` (`-2.41%`), CI crosses zero and only 1/5 seeds improved
- return per step: `+0.29423`, CI crosses zero and only 2/5 seeds improved

Thus the robust-survival improvement is reproducible across these five seeds; the precision and reward improvements are not statistically consistent.

## Interpretation limit

The training loop saves a checkpoint before running the gate at the same step. All five selected checkpoints precede actual promoted-stage exposure. The verified result therefore supports:

1. removing the original fixed curriculum, and
2. precision/stress-aware validation checkpoint selection.

It does **not** establish a causal benefit from the force/mass adaptive curriculum. A causal curriculum claim requires a new controlled, multi-seed fine-tuning experiment from identical starting checkpoints. The seed-2 ablation included here is diagnostic only.
