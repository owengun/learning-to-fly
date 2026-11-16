# Recurrent TD3 Actor Experiment (`experiments/rnn`)

This directory contains the recurrent vs. feed-forward MLP actor experiments for *Learning to Fly in Seconds*.

## Directory Layout

- `CMakeLists.txt` — Builds all MLP/RNN/LSTM/GRU training binaries and unit tests into `build/src/`
- `recurrent_main.cpp`, `recurrent_training.h`, `recurrent_state_members.h`, `recurrent_mode.h` — Experiment runner and TD3 sequence training hooks
- `rnn_actor.h`, `gated_actor.h`, `matched_mlp_actor.h`, `actor_adam.h` — Vanilla RNN, LSTM, GRU, Matched MLP, and Adam optimizer implementations
- `sequence_sampler.h`, `action_history_sampler.h`, `action_history_update.h`, `observation_adapter.h`, `critic_gradient_adapter.h`, `rnn_environment_step.h`, `rnn_td3_actor_update.h`, `rnn_td3_critic_update.h`, `actor_checkpoint.h`, `original_mlp_checkpoint.h` — Sequence replay, burn-in, BPTT, and checkpoint utilities
- `tests/` — Unit and regression test sources (`test_*.cpp`)
- `scripts/` — Experiment orchestration and evaluation Python scripts (`run_*.py`, `replay_evaluation.py`, `summarize_h26_blind_validation.py`)
- `docs/` — Per-stage protocols, audits, and benchmark reports (`ORIGINAL_BASELINE_AUDIT.md`, `GRU_HISTORY.md`, `GRU_ADAM.md`, `GRU_FULL_OBSERVATION.md`, `GRU_H26_LR_DECAY.md`, `H26_BLIND_VALIDATION.md`, `RECURRENT_FULL_AUDIT.md`, `RNN_FULL_SEED0.md`, `LSTM_FULL_SEED0.md`, `COMPARISON.md`)

## Build and Run

From the repository root:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8 --target training_mlp training_rnn training_lstm training_gru training_gru_h26_decay training_rnn_full training_lstm_full test_action_history test_actor_adam test_full_observation test_rnn_recurrent_full test_lstm_recurrent_full
```

Run unit tests (from a scratch working directory if testing checkpoints):

```bash
./build/src/test_original_mlp_checkpoint
./build/src/test_action_history
./build/src/test_actor_adam
./build/src/test_full_observation
./build/src/test_rnn_recurrent_full
./build/src/test_lstm_recurrent_full
```

Run a training or evaluation binary from an isolated working directory:

```bash
./build/src/training_gru_full --seed 0 --steps 300001
./build/src/training_lstm_full --seed 0 --evaluate checkpoints/lstm-full/actor_step_300000.txt --episodes 10
```

See `docs/RECURRENT_FULL_AUDIT.md`, `docs/H26_BLIND_VALIDATION.md`, `docs/RNN_FULL_SEED0.md`, and `docs/LSTM_FULL_SEED0.md` for full protocols and benchmark results.
