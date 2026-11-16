
#pragma once

#include "rnn_actor.h"
#include "rnn_td3_critic_update.h"
#include "sequence_sampler.h"

#include <tuple>
#include <array>
#include <cstddef>

namespace learning_to_fly::rnn {

// Experimental RNN Actor update using the existing TD3 Critic.
//
// This function:
// 1. Samples chronological observation sequences.
// 2. Computes RNN actions at the final time step.
// 3. Evaluates these actions using the existing MLP Critic.
// 4. Obtains dLoss/dAction from the Critic.
// 5. Updates the RNN using BPTT.
//
// IMPORTANT:
// The RNN's environment hidden state is preserved.

template <std::size_t SEQ_LEN = 8, typename TS, typename RNN>
bool train_rnn_actor_td3(
    TS& ts,
    RNN& rnn,
    float learning_rate = 0.0001f
) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;

    using CONFIG = typename TS::SPEC;
    using TI = typename CONFIG::TI;

    using RB_SPEC =
        typename decltype(
            ts.off_policy_runner
        )::REPLAY_BUFFER_SPEC;

    constexpr std::size_t CAPACITY =
        RB_SPEC::CAPACITY;

    constexpr std::size_t BATCH_SIZE =
        CONFIG::ACTOR_CRITIC_TYPE::SPEC::
            PARAMETERS::ACTOR_BATCH_SIZE;

    constexpr std::size_t ACTION_DIM =
        CONFIG::ENVIRONMENT::ACTION_DIM;

    constexpr std::size_t CRITIC_OBS_DIM =
        CONFIG::CRITIC_TYPE::INPUT_DIM - ACTION_DIM;

    static_assert(ACTION_DIM == 4);

    static_assert(
        std::tuple_size<typename RNN::Input>::value == 18,
        "RNN must accept 18 input features"
    );

    static_assert(
        std::tuple_size<typename RNN::Output>::value ==
            ACTION_DIM,
        "RNN output dimension must match action dimension"
    );

    static_assert(
        CONFIG::OFF_POLICY_RUNNER_SPEC::N_ENVIRONMENTS == 1,
        "This version supports one environment"
    );

    // --------------------------------------------
    // 1. Access the real Replay Buffer
    // --------------------------------------------

    const auto& rb =
        ts.off_policy_runner.replay_buffers[0];

    const std::size_t count = replay_count(rb);

    if (count < SEQ_LEN) {
        return false;
    }

    auto& buffers = ts.actor_training_buffers;

    using Sequence =
        std::array<typename RNN::Input, SEQ_LEN>;

    std::array<Sequence, BATCH_SIZE> sequences{};

    // --------------------------------------------
    // 2. Preserve environment hidden state
    // --------------------------------------------

    // This hidden state belongs to the actual
    // ongoing drone episode.
    //
    // BPTT training will temporarily reset and
    // modify rnn.hidden, so we must restore it.
    const auto environment_hidden = rnn.hidden;

    // --------------------------------------------
    // 3. Sample chronological sequences
    // --------------------------------------------

    for (std::size_t row = 0; row < BATCH_SIZE; ++row) {

        bool found = false;
        std::size_t end_index = 0;

        for (
            std::size_t attempt = 0;
            attempt < 64;
            ++attempt
        ) {

            const auto candidate =
                rlt::random::uniform_int_distribution(
                    typename CONFIG::DEVICE::SPEC::RANDOM(),
                    static_cast<TI>(SEQ_LEN - 1),
                    static_cast<TI>(count - 1),
                    ts.rng
                );

            if (
                extract_sequence<SEQ_LEN, CAPACITY>(
                    rb,
                    candidate,
                    sequences[row]
                )
            ) {
                end_index = candidate;
                found = true;
                break;
            }
        }

        // No valid sequence found.
        if (!found) {
            rnn.hidden = environment_hidden;
            return false;
        }

        // ----------------------------------------
        // 4. Populate Critic observation & RNN action
        // ----------------------------------------

        const std::size_t physical_index = replay_physical(rb, end_index);

        // Training sequences are independent.
        // Each begins with zero hidden state.
        const auto action = forward_sequence(rnn, sequences[row]);
        set_actor_training_row(buffers, rb, row, physical_index, CRITIC_OBS_DIM, action);
    }

    // --------------------------------------------
    // 5. Evaluate RNN actions & compute TD3 dLoss/dAction
    // --------------------------------------------

    compute_td3_actor_action_gradients(ts);

    // --------------------------------------------
    // 6. Backpropagate Critic gradients into RNN
    // --------------------------------------------

    typename RNN::Gradients gradients{};
    for (
        std::size_t row = 0;
        row < BATCH_SIZE;
        ++row
    ) {
        const auto action_gradient =
            extract_actor_action_gradient<ACTION_DIM>(buffers, row, CRITIC_OBS_DIM);

        rnn.accumulate_sequence_gradient(
            sequences[row],
            action_gradient,
            gradients
        );
    }

#ifdef LEARNING_TO_FLY_ACTOR_GRU
    if (ts.step % 1000 == 0 || ts.step == CONFIG::N_WARMUP_STEPS_ACTOR +
                                         CONFIG::TD3_PARAMETERS::ACTOR_TRAINING_INTERVAL) {
        double sum = 0, max_abs = 0;
        for (std::size_t row = 0; row < BATCH_SIZE; ++row) {
            const double q = rlt::get(buffers.state_action_value, row, 0);
            sum += q;
            max_abs = std::max(max_abs, std::abs(q));
        }
        std::cout << "[GRU Diagnostics] step,q_mean,q_abs_max,grad_l2,mean_burn "
                  << ts.step << ',' << sum / BATCH_SIZE << ',' << max_abs << ','
                  << rnn.gradient_norm(gradients) << ",0\n";
    }
#endif
    rnn.apply_gradients(gradients, learning_rate);

    // --------------------------------------------
    // 9. Restore environment hidden state
    // --------------------------------------------

    // Training must not replace the ongoing
    // episode's recurrent memory.
    rnn.hidden = environment_hidden;

    return true;
}

} // namespace learning_to_fly::rnn
