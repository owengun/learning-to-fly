
#pragma once

#include "rnn_actor.h"
#include "observation_adapter.h"
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE
#include "action_history_sampler.h"
#endif

namespace learning_to_fly::rnn {

template <typename DEVICE, typename ENV, typename STATE, typename RNG, typename Actor>
void reset_evaluation_episode(DEVICE& device, ENV& env, STATE& state, RNG& rng, Actor& actor) {
    actor.reset();
    RL_TOOLS_NAMESPACE_WRAPPER::rl_tools::sample_initial_state(device, env, state, rng);
}

// Replace the MLP policy during environment interaction.
// The Critic architecture is not changed.
template <typename TS, typename RNN>
void rnn_environment_step(TS& ts, RNN& actor) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;

    auto& runner = ts.off_policy_runner;

    // Before a new episode, discard the previous hidden state.
    // Initial runner.truncated is also true.
    const bool episode_start = rlt::get(runner.truncated, 0, 0);
    if (episode_start) {
        actor.reset();
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
        ts.critic_replay_priority.event = {};
#endif
    }

    // Prepare environment and obtain current observations.
    rlt::rl::components::off_policy_runner::prologue(
        ts.device, runner, ts.rng
    );

    // One environment, as in the current project configuration.
#if defined(LEARNING_TO_FLY_ACTOR_FULL_OBSERVATION)
    auto input = full_observation(runner.buffers.observations, 0);
#elif defined(LEARNING_TO_FLY_ACTOR_SEQUENCE)
    // Epilogue left the previous action after exploration and clipping here.
    auto input = history_input(runner.buffers.observations, 0, runner.buffers.actions, 0,
                               episode_start);
#else
    auto input = extract_rltools_observation(runner.buffers.observations);
#endif

    // RNN generates four motor actions.
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
    require_finite(input, "Non-finite online GRU observation");
#endif
    auto action = actor.forward(input);
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
    require_finite(actor.hidden.h, "Non-finite online GRU hidden state");
    require_finite(actor.hidden.cell, "Non-finite online recurrent cell state");
    require_finite(action, "Non-finite online GRU action");
#endif

    for (std::size_t i = 0; i < 4; ++i) {
        rlt::set(
            runner.buffers.actions,
            0,
            i,
            action[i]
        );
    }

    // Apply the RNN actions to the real simulator,
    // storing transitions in the existing Replay Buffer.
    rlt::rl::components::off_policy_runner::epilogue(
        ts.device, runner, ts.rng
    );
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
    const auto& rb = runner.replay_buffers[0];
    const auto row = (rb.position + rb.CAPACITY - 1) % rb.CAPACITY;
    const auto& next = rlt::get(rb.next_states, row, 0);
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
    auto& priority = ts.critic_replay_priority;
    if (priority.mode == ReplayPriority::td_error) {
        priority.scores[row] = 1.0f;
    }
    if (priority.mode == ReplayPriority::recovery) {
        const bool terminated = rlt::get(rb.terminated, row, 0);
        const bool truncated = rlt::get(rb.truncated, row, 0);
        priority.append(row, tracking_max_axis_error(ts.device, next), terminated, truncated && !terminated);
    }
#endif
    require_finite(next.position, "Non-finite simulator position");
    require_finite(next.orientation, "Non-finite simulator orientation");
    require_finite(next.linear_velocity, "Non-finite simulator velocity");
    require_finite(next.angular_velocity, "Non-finite simulator angular velocity");
    require_finite(next.rpm, "Non-finite simulator rotor speed");
    if (!std::isfinite(rlt::get(rb.rewards, row, 0)))
        throw std::runtime_error("Non-finite replay reward");
#endif
}

} // namespace learning_to_fly::rnn
