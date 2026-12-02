# Learning to Fly in Seconds — Unified Research & Extension Suite

> **Base Paper**: *Learning to Fly in Seconds* ([arXiv](https://arxiv.org/abs/2311.13081) | [IEEE RA-L 2024](https://doi.org/10.1109/LRA.2024.3396025)) built on [RLtools](https://github.com/rl-tools/rl-tools).
>
> Upstream ecosystem links: Python interface [`rl-tools/l2f`](https://github.com/rl-tools/l2f), CUDA demo [`rl-tools/l2f-benchmark`](https://github.com/rl-tools/l2f-benchmark), and [RLtools Zoo](https://zoo.rl.tools).

<p align="center">
  <img src="https://github.com/arplaboratory/learning_to_fly_media/blob/master/training_simulation.gif" alt="Training simulation" width="560"/>
</p>

This repository unifies the original **Learning to Fly in Seconds** simulator and TD3 baseline with **three research extensions** through shared core modules (`src/steps/`, `src/actors/`) and unified CLI entry points (`training_headless`, `evaluate_models`):

1. **Track 1 — Adaptive Curriculum v5 & Held-Out Stress Evaluation** (`--mode hover` / `--mode adaptive`, `--stress-eval`)
2. **Track 2 — Recurrent TD3 Actors (Vanilla RNN / LSTM / GRU) vs. Action-History MLP** (`src/actors/`, `experiments/rnn/`)
3. **Track 3 — Future-Reference Preview & Sub-2cm Precision Trajectory Tracking** (`--mode trajectory`, `evaluate_models`)

---

## 1. Research Tracks Overview

### Track 1: Adaptive Curriculum v5 & Held-Out Stress Evaluation
Investigates why the original fixed 100k-step curriculum underperforms under severe unseen disturbances and introduces performance-gated curriculum progression alongside precision/stress-aware checkpoint selection.
- **Unified Training & Ablations**: `training_headless --mode hover` (5-seed baseline) and `training_headless --mode adaptive --variant {v5,force-only,mass-only,force-mass-fixed}` implemented in [adaptive_curriculum.h](src/steps/adaptive_curriculum.h).
- **Precision-Constrained Checkpoint Selector**: Enforces baseline nominal error (`≤ 0.305 m`) without touching held-out test data ([select_checkpoints.py](experiments/adaptive_curriculum_v5/select_checkpoints.py)).
- **16-Condition Paired Held-Out Stress Evaluation**: `evaluate_models --stress-eval` across `force ∈ {1.25, 1.75, 2.5, 3.5}` × `mass ∈ {1.025, 1.075, 1.15, 1.25}` (`160,000` episodes across 5 seeds; [stress_evaluation.h](src/steps/stress_evaluation.h)).
- **Key Findings**:
  - Compared with the 5-seed baseline on held-out grids, selected checkpoints improved **mean episode length by `+36.52` steps (`+9.71%`: `376.00 → 412.52`)** and **success rate by `+9.82%p` (`70.39% → 80.21%`)** across `5/5` seeds, while keeping nominal error at `0.2943 m` vs. `0.3015 m`.
  - Exposure auditing revealed that `0/5` selected checkpoints had entered promoted force/mass stages—confirming that gains come from disabling the abrupt fixed curriculum and selecting checkpoints via nominal precision + stress survival gates.
  - Full evolution (`v1`–`v5`) and ablation analysis: [reports/learning_to_fly_reproduction_and_adaptive_curriculum_report.md](reports/learning_to_fly_reproduction_and_adaptive_curriculum_report.md).

### Track 2: Recurrent Actors (Vanilla RNN, LSTM, GRU) vs. Action-History MLP in TD3
Evaluates whether recurrent memory architectures can match or replace the original feed-forward `146 → 64 → 64 → 4` MLP (`13,828` parameters) under identical TD3 critics, observation normalization, and curriculum schedules.
- **Controlled Ablations (`src/actors/`)**:
  - `18`-input history-stripped comparison (`MLP`, `RNN`, `LSTM`, `GRU`) and `22`-input `GRU` (`18` obs + `4` previous applied action) with `32`-step detached burn-in and `8`-step windowed BPTT ([action_history_sampler.h](src/actors/action_history_sampler.h), [action_history_update.h](src/actors/action_history_update.h)).
  - **Parameter-Matched Full-Observation (`146`-input) Models** with custom `ActorAdam` matching RLtools weight decay ([actor_adam.h](src/actors/actor_adam.h)) and `200k`-step learning-rate decay (`1e-3 → 1e-4`):
    - **GRU (`h=26`, `13,602` params)** — 3-seed blind validation ([H26_BLIND_VALIDATION.md](experiments/rnn/docs/H26_BLIND_VALIDATION.md)).
    - **Vanilla tanh RNN (`h=64`, `13,764` params)** — Seed-0 evaluation ([RNN_FULL_SEED0.md](experiments/rnn/docs/RNN_FULL_SEED0.md)).
    - **LSTM (`h=21`, `14,200` params)** — Seed-0 evaluation ([LSTM_FULL_SEED0.md](experiments/rnn/docs/LSTM_FULL_SEED0.md)).
- **Key Findings**:
  - On 3-seed blind validation, the original `146`-input MLP achieved **`93.3%` final completion (`+23.74` return, `1.5300` position cost)** vs. GRU `h=26` decay **`86.7%` completion (`-327.26` return, `2.8096` position cost)**; Seed-0 gains did not generalize across unseen seeds.
  - Seed-0 RNN `h=64` and LSTM `h=21` each completed `8/10` episodes at `300k` (position cost `3.2326` and `3.1478`). Once `32`-step command history is embedded in the observation vector, the feed-forward MLP remains more consistent and accurate.

### Track 3: Future-Reference Preview & Gaussian Attractor Trajectory Tracking
Eliminates reactive point-to-point lag by providing relative future trajectory waypoints (`TrajectoryPoints`), replacing L1/L2 penalties with a Gaussian exponential attractor reward, and enforcing a strict `5 cm` termination corridor during training.
- **Simulator & Observation Extensions**:
  - `StateTrajectory` & `TrajectoryPoints` observation component ($e_{t+k\Delta t} = r_{t+k\Delta t} - p_t$ for $k=1,\dots,N$) in [multirotor.h](include/learning_to_fly/simulator/multirotor.h) and [operations_generic.h](include/learning_to_fly/simulator/operations_generic.h).
  - Parameterized reward topologies (`0`: Quadratic L2, `1`: Absolute L1, `2`: Gaussian Exponential) in [squared.h](include/learning_to_fly/simulator/parameters/reward_functions/squared.h).
  - Multi-shape evaluator (`0`: Figure-8, `1`: Circle Orbit, `2`: 3D Helix, `3`: Rounded Square Racetrack) over a `10.0s` (`1,000`-step) continuous flight horizon in [evaluate_models.cpp](src/evaluate_models.cpp).
- **117-Model Full-Factorial Matrix Ablation (`39 configs × 3 seeds`) & Zero-Shot Benchmark**:
  - **Reward Topology**: Gaussian Exponential reached **`1.78 cm` mean error (`62.6%` dwell `< 2 cm`)**, outperforming Quadratic (`3.50 cm`, `31.1%`) and Absolute (`14.2 cm`, `0%` survival).
  - **Golden Preview Window (`0.1s – 0.3s`)**: Matching $T_{\text{lookahead}} = N \cdot \Delta t$ to the quadrotor's rotational + thrust-tilt latency (`~150 ms`) achieved **`1.94 cm` mean error and `100%` survival** (compared to `2.30 cm` reactive lag at $N=0$ and `19.5 cm` peak overshoot for $T > 0.5\text{s}$).
  - **Zero-Shot Generalization (Trained only on Figure-8)**: Achieved **`1.71 cm`** on Circle Orbit, **`1.70 cm`** on Square Racetrack (with proactive pitch-up corner braking `100 ms` prior to turns), **`1.91 cm`** on 3D Helix, and **`3.49 cm`** under `+67%` speed stress (`T = 3.0s`).

---

## 2. Repository Structure

```text
learning-to-fly/
├── CMakeLists.txt                       # Unified root CMake configuration
├── include/learning_to_fly/simulator/   # Core quadrotor dynamics, StateTrajectory, rewards, metrics
├── src/
│   ├── CMakeLists.txt                   # Core targets + optional src/actors/ targets
│   ├── config/                          # Unified ablation specs (DEFAULT_ABLATION_SPEC, AdaptiveAblationSpec, TrajectoryAblationSpec)
│   ├── steps/                           # Core training & evaluation steps (incl. adaptive_curriculum.h, stress_evaluation.h)
│   ├── actors/                          # Recurrent (RNN/LSTM/GRU) & Matched-MLP actor framework + unit tests
│   ├── training.h / training_state.h    # Unified TD3 training state and step loop
│   ├── training.cpp                     # Unified headless trainer CLI (--mode hover|adaptive|trajectory)
│   └── evaluate_models.cpp              # Unified evaluator CLI (trajectory rollouts & --stress-eval grid)
├── experiments/
│   ├── adaptive_curriculum_v5/          # Track 1 checkpoint selection, analysis scripts, and raw CSV/JSON results
│   └── rnn/                             # Track 2 Python experiment runners and detailed audit/benchmark docs
├── scripts/
│   ├── run_matrix_ablation.py           # Track 3 39-config × 3-seed matrix training & evaluation runner
│   ├── evaluate_multi_trajectories.py   # Track 3 7-trajectory zero-shot benchmark
│   ├── trigger.py                       # Crazyflie real-hardware flight trigger
│   └── reporting/                       # Publication figures, 3D drone animations, and slide generator
├── reports/                             # Consolidated markdown technical reports
└── external/rl_tools/                   # Vendored RLtools library
```

---

## 3. Installation & Unified Build

### 3.1 Clone & Initialize Submodules
```bash
git clone https://github.com/owengun/learning-to-fly.git learning_to_fly
cd learning_to_fly
git submodule update --init -- external/rl_tools
cd external/rl_tools
git submodule update --init -- external/cli11 external/highfive external/json/ external/tensorboard tests/lib/googletest/
cd ../..
```

### 3.2 System Dependencies
- **macOS (Homebrew)**:
  ```bash
  brew install hdf5 protobuf boost
  ```
- **Ubuntu (24.04+)**:
  ```bash
  sudo apt update && sudo apt install -y libhdf5-dev libopenblas-dev protobuf-compiler libprotobuf-dev libboost-all-dev
  ```

### 3.3 Build All Tracks from Root
A single CMake build compiles all core tools (`training_headless`, `evaluate_models`, `training_benchmark`, `ablation_study`) and all Track 2 recurrent actor binaries/tests (`-DLEARNING_TO_FLY_ENABLE_EXPERIMENTS=ON` by default; pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` when using CMake 4.x):

```bash
# macOS (Accelerate backend)
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build -j8

# Ubuntu (OpenBLAS backend)
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DRL_TOOLS_BACKEND_ENABLE_OPENBLAS=ON
cmake --build build -j8
```

> **Note**: Pass `-DLEARNING_TO_FLY_ENABLE_EXPERIMENTS=OFF` to build only the core binaries without `src/actors/`.

### 3.4 Docker (Core UI / Benchmark)
```bash
docker build -t arpllab/learning_to_fly .
docker run -it --rm -p 8000:8000 arpllab/learning_to_fly
```
Navigate to `http://0.0.0.0:8000` for the web UI, or run headless training with TensorBoard:
```bash
docker run -it --rm -p 6006:6006 arpllab/learning_to_fly training_headless --mode hover
```

---

## 4. Running Experiments & Verification

### Track 1: Baseline Hover, Adaptive Curriculum v5 & Held-Out Stress Evaluation
```bash
# Train 5-seed baseline hover and adaptive curriculum v5 (or ablations: force-only, mass-only, force-mass-fixed)
./build/src/training_headless --mode hover --seed 0
./build/src/training_headless --mode adaptive --variant v5 --seed 0

# Select checkpoints via validation gates and audit curriculum exposure
python3 experiments/adaptive_curriculum_v5/select_checkpoints.py
python3 experiments/adaptive_curriculum_v5/analyze_training.py

# Evaluate checkpoints on the 16-condition held-out force/mass grid and summarize paired statistics
./build/src/evaluate_models --stress-eval results/heldout_stress.csv adaptive_v5 0 checkpoints/multirotor_td3/<run>/actor_000000000350000.h5
python3 experiments/adaptive_curriculum_v5/analyze_heldout.py
```

### Track 2: Recurrent vs. MLP TD3 Actors & Unit Tests
All binaries are built into `build/src/`:

```bash
# Run unit & numerical gradient / replay / checkpoint tests
./build/src/test_original_mlp_checkpoint
./build/src/test_matched_mlp_actor
./build/src/test_gated_actor
./build/src/test_action_history
./build/src/test_actor_adam
./build/src/test_full_observation
./build/src/test_gru_h26_decay
./build/src/test_rnn_recurrent_full
./build/src/test_lstm_recurrent_full

# Train or evaluate individual actor architectures (isolated working directory recommended)
./build/src/training_mlp --seed 0 --steps 300001
./build/src/training_gru_h26_decay --seed 0 --steps 300001
./build/src/training_rnn_full --seed 0 --steps 300001
./build/src/training_lstm_full --seed 0 --steps 300001
```
See [`experiments/rnn/README.md`](experiments/rnn/README.md) and [`experiments/rnn/docs/`](experiments/rnn/docs/) for exact Python orchestration commands (`run_h26_blind_validation.py`, `run_recurrent_full_budget.py`).

### Track 3: Trajectory Lookahead Training & Zero-Shot Evaluation
```bash
# Train a single trajectory lookahead configuration (CLI flags or positional arguments):
./build/src/training_headless --mode trajectory --points 2 --interval 50 --reward 2 --seed 0 --steps 1500000
# (Positional equivalent: ./build/src/training_headless 2 50 2 0 1500000)

# Evaluate an HDF5 checkpoint across custom trajectories (10.0s continuous rollout):
#   traj_type: 0=Figure-8 | 1=Circle Orbit | 2=3D Helix | 3=Rounded Square Racetrack
./build/src/evaluate_models checkpoints/multirotor_td3/<run>/actor_000000001500000.h5 2 50 3 0.4 5.0 1.0 0.0 results/racetrack.csv

# Run the 39-config × 3-seed matrix ablation and 7-trajectory zero-shot benchmark
python3 scripts/run_matrix_ablation.py --workers 4
python3 scripts/evaluate_multi_trajectories.py

# Optional: generate figures, animations, and slide deck into results/ (override via L2F_FIG_DIR, L2F_ANIM_DIR, L2F_PPTX_PATH)
python3 scripts/reporting/generate_progress_report_figures.py
python3 scripts/reporting/generate_extra_report_figures.py
python3 scripts/reporting/generate_evaluation_animations.py
python3 scripts/reporting/create_presentation.py
```

### Provisional Final Integration: RNN + v10 + Trajectory Preview

The provisional configuration uses a 64-unit vanilla RNN, the v10 force/mass curriculum and
replay, and two future-reference points at 50 ms intervals. The evaluation, raw
simulator rollouts, videos and ablation protocol are in
[reports/final_integration](reports/final_integration/README.md).

```bash
# Train the provisional final configuration
./build/src/training_combined_rnn --variant v10 --seed 0

# Evaluate the frozen example actor
./build/src/training_combined_rnn --variant v10 --seed 180 --evaluate reports/final_integration/policies/v10_rnn_seed0_step1480000.txt
```

RNN checkpoints use `checkpoints/<run-name>/actor_step_<step>.txt`. The early
v1 GRU checkpoint loads through `training_combined --variant v5`.
Historical orchestration scripts are in `scripts/old/`.

---

## 5. Deploying Trained Policies on a Crazyflie

Train a policy and export its C header checkpoint (e.g., `checkpoints/multirotor_td3/.../actor_000000000300000.h`), then build and flash the firmware:

```bash
docker build -t arpllab/learning_to_fly_build_firmware -f Dockerfile_build_firmware .
docker run -it --rm \
  -v $(pwd)/checkpoints/multirotor_td3/<run>/actor_000000000300000.h:/controller/data/actor.h:ro \
  -v $(pwd)/build_firmware:/output \
  arpllab/learning_to_fly_build_firmware

cfloader flash build_firmware/cf2.bin stm32-fw -w radio://0/80/2M
```

**Note: Running the learned controller on real hardware is at your own risk!**

You can use [scripts/trigger.py](scripts/trigger.py) (holding `Enter` as a dead man's switch) to test takeoff and flight modes:
```bash
python3 scripts/trigger.py --mode takeoff_and_switch
python3 scripts/trigger.py --mode hover_learned
python3 scripts/trigger.py --mode trajectory_tracking --trajectory-scale 0.3
```

---

## 6. Citing

If you use the base simulator or methodology in academic work, please cite:

```bibtex
@ARTICLE{eschmann2024learning,
  author={Eschmann, Jonas and Albani, Dario and Loianno, Giuseppe},
  journal={IEEE Robotics and Automation Letters},
  title={Learning to Fly in Seconds},
  year={2024},
  volume={},
  number={},
  pages={1-8},
  keywords={Training;Quadrotors;Taxonomy;Complexity theory;Task analysis;Rotors;Motors;Aerial Systems: Applications;Machine Learning for Robot Control;Reinforcement Learning},
  doi={10.1109/LRA.2024.3396025}
}
```
