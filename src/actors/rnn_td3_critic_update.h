
#pragma once

#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <array>
#include <cstddef>

// Critic training with target actions already supplied
// by an external RNN target actor, plus shared TD3 Actor/Critic helpers.
//
// The two critics remain the original MLP models.

namespace learning_to_fly::rnn {

template <typename DEVICE, typename REPLAY_BUFFER, typename BATCH>
void copy_replay_transition_to_critic_batch(DEVICE& device,
                                            const REPLAY_BUFFER& rb,
                                            BATCH& batch,
                                            std::size_t physical,
                                            std::size_t row_i) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    auto copy_row = [&](const auto& source_mat, auto& target_mat) {
        auto src = rlt::row(device, source_mat, physical);
        auto dst = rlt::row(device, target_mat, row_i);
        rlt::copy(device, device, src, dst);
    };
    copy_row(rb.observations, batch.observations);
    copy_row(rb.observations_privileged, batch.observations_privileged);
    copy_row(rb.actions, batch.actions);
    copy_row(rb.next_observations, batch.next_observations);
    copy_row(rb.next_observations_privileged, batch.next_observations_privileged);
    rlt::set(batch.rewards, 0, row_i, rlt::get(rb.rewards, physical, 0));
    rlt::set(batch.terminated, 0, row_i, rlt::get(rb.terminated, physical, 0));
    rlt::set(batch.truncated, 0, row_i, rlt::get(rb.truncated, physical, 0));
}

template <typename BUFFERS, typename REPLAY_BUFFER, typename ACTION>
void set_actor_training_row(BUFFERS& buffers,
                            const REPLAY_BUFFER& rb,
                            std::size_t batch_row,
                            std::size_t physical,
                            std::size_t obs_dim,
                            const ACTION& action) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    for (std::size_t j = 0; j < obs_dim; ++j) {
        rlt::set(buffers.observations, batch_row, j,
                 rlt::get(rb.observations_privileged, physical, j));
    }
    for (std::size_t j = 0; j < action.size(); ++j) {
        rlt::set(buffers.actions, batch_row, j, action[j]);
    }
}

template <std::size_t ACTION_DIM = 4, typename BUFFERS>
std::array<float, ACTION_DIM> extract_actor_action_gradient(const BUFFERS& buffers,
                                                            std::size_t batch_row,
                                                            std::size_t obs_dim) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    std::array<float, ACTION_DIM> grad{};
    for (std::size_t j = 0; j < ACTION_DIM; ++j) {
        grad[j] = static_cast<float>(rlt::get(buffers.d_critic_input, batch_row, obs_dim + j));
    }
    return grad;
}

template <typename TS>
void compute_td3_actor_action_gradients(TS& ts) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    using CONFIG = typename TS::SPEC;
    constexpr std::size_t batch_size = CONFIG::TD3_PARAMETERS::ACTOR_BATCH_SIZE;
    auto& buffers = ts.actor_training_buffers;
    auto& critic = ts.actor_critic.critic_1;
    rlt::forward(ts.device, critic, buffers.state_action_value_input, buffers.state_action_value);
    rlt::set_all(ts.device, buffers.d_output, static_cast<typename CONFIG::T>(-1.0 / batch_size));
    rlt::backward_input(ts.device, critic, buffers.d_output, buffers.d_critic_input,
                        ts.critic_buffers[0]);
}

template <
    typename DEVICE,
    typename ACTOR_CRITIC,
    typename CRITIC,
    typename BATCH,
    typename OPTIMIZER,
    typename CRITIC_BUFFERS,
    typename TRAINING_BUFFERS
>
void train_critic_with_rnn_targets(
    DEVICE& device,
    ACTOR_CRITIC& actor_critic,
    CRITIC& critic,
    BATCH& batch,
    OPTIMIZER& optimizer,
    CRITIC_BUFFERS& critic_buffers,
    TRAINING_BUFFERS& training_buffers,
    const float* sample_weights = nullptr,
    float* td_errors = nullptr
) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;

    // The caller must first populate:
    // training_buffers.next_actions
    // using the TARGET RNN on correctly aligned
    // next-observation sequences.

    rlt::zero_gradient(device, critic);

    // Same TD3 target-policy smoothing as baseline.
    rlt::noisy_next_actions(device, training_buffers);

    // The critic still receives privileged observations.
    rlt::copy(
        device,
        device,
        batch.next_observations_privileged,
        training_buffers.next_observations
    );

    // First target MLP Critic.
    rlt::evaluate(
        device,
        actor_critic.critic_target_1,
        training_buffers.next_state_action_value_input,
        training_buffers.next_state_action_value_critic_1,
        critic_buffers
    );

    // Second target MLP Critic.
    rlt::evaluate(
        device,
        actor_critic.critic_target_2,
        training_buffers.next_state_action_value_input,
        training_buffers.next_state_action_value_critic_2,
        critic_buffers
    );

#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
    auto check_values = [](const auto& matrix, const char* message) {
        for (std::size_t row = 0; row < std::remove_reference_t<decltype(matrix)>::ROWS; ++row)
            if (!std::isfinite(rlt::get(matrix, row, 0))) throw std::runtime_error(message);
    };
    check_values(training_buffers.next_state_action_value_critic_1, "Non-finite target Critic 1 Q");
    check_values(training_buffers.next_state_action_value_critic_2, "Non-finite target Critic 2 Q");
#endif

    // Original TD3 target calculation.
    rlt::target_actions(
        device,
        actor_critic,
        batch,
        training_buffers
    );

    // Train the original MLP Critic.
    rlt::forward(
        device,
        critic,
        batch.observations_and_actions
    );

#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
    check_values(training_buffers.target_action_value, "Non-finite TD3 target");
    check_values(rlt::output(critic), "Non-finite Critic output");
#endif
    rlt::nn::loss_functions::mse::gradient(
        device,
        rlt::output(critic),
        training_buffers.target_action_value,
        training_buffers.d_output
    );
    if (sample_weights || td_errors) {
        for (std::size_t row = 0; row < BATCH::BATCH_SIZE; ++row) {
            if (td_errors) td_errors[row] = std::abs(rlt::get(training_buffers.target_action_value, row, 0)
                                                    - rlt::get(rlt::output(critic), row, 0));
            if (sample_weights) rlt::set(training_buffers.d_output, row, 0,
                rlt::get(training_buffers.d_output, row, 0) * sample_weights[row]);
        }
    }

#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
    check_values(training_buffers.d_output, "Non-finite Critic loss gradient");
#endif
    rlt::backward(
        device,
        critic,
        batch.observations_and_actions,
        training_buffers.d_output,
        critic_buffers
    );

    rlt::step(
        device,
        optimizer,
        critic
    );
}

} // namespace learning_to_fly::rnn
