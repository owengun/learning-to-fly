#pragma once

#include "observation_adapter.h"
#include <algorithm>
#include <array>
#include <cstddef>

namespace learning_to_fly::rnn {

constexpr std::size_t HISTORY_BURN_IN = 32;
constexpr std::size_t HISTORY_LEARN = 8;

template <typename Input>
struct HistoryWindowFor {
    std::array<Input, HISTORY_BURN_IN + HISTORY_LEARN> inputs{};
    std::array<std::size_t, HISTORY_LEARN> transitions{};
    std::size_t burn = 0;
    std::size_t learn = 0;
};

using HistoryWindow = HistoryWindowFor<HistoryInput>;

template <typename REPLAY, typename Input>
bool extract_history_window(const REPLAY& rb, std::size_t end, std::size_t learn_limit,
                            HistoryWindowFor<Input>& window) {
    const std::size_t count = replay_count(rb);
    if (end >= count || learn_limit == 0 || learn_limit > HISTORY_LEARN) return false;
    auto episode_end = [&](std::size_t logical) {
        return replay_episode_end(rb, replay_physical(rb, logical));
    };
    std::size_t first = end;
    while (first > 0 && end - first + 1 < HISTORY_BURN_IN + learn_limit &&
           !episode_end(first - 1)) {
        --first;
    }
    // A window that starts at the oldest wrapped row has an unknown episode prefix.
    if (rb.full && first == 0) return false;
    const auto length = end - first + 1;
    window.learn = std::min(learn_limit, length);
    window.burn = length - window.learn;
    for (std::size_t i = 0; i < length; ++i) {
        const auto logical = first + i;
        const auto physical_row = replay_physical(rb, logical);
        if constexpr (std::tuple_size_v<Input> != 22) {
            window.inputs[i] = full_observation(rb.observations, physical_row);
        } else {
            const bool start = logical == 0 || episode_end(logical - 1);
            window.inputs[i] = history_input(rb.observations, physical_row, rb.actions,
                                             start ? 0 : replay_physical(rb, logical - 1), start);
        }
        if (i >= window.burn) window.transitions[i - window.burn] = physical_row;
    }
    return true;
}

template <typename DEVICE, typename REPLAY, typename RNG, typename Input>
bool sample_history_window(DEVICE&, const REPLAY& rb, std::size_t learn_limit,
                           RNG& rng, HistoryWindowFor<Input>& window,
                           std::size_t minimum_logical_index = 0,
                           double recent_probability = 1.0) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    using TI = typename DEVICE::index_t;
    const auto count = static_cast<TI>(replay_count(rb));
    if (count == 0) return false;
    const TI recent_minimum = static_cast<TI>(std::min<std::size_t>(
        minimum_logical_index, static_cast<std::size_t>(count - 1)));
    for (int attempt = 0; attempt < 128; ++attempt) {
        TI minimum = recent_minimum;
        if (recent_minimum > 0 && recent_probability < 1.0) {
            const auto recent_draw = rlt::random::uniform_real_distribution(
                typename DEVICE::SPEC::RANDOM{}, 0.0, 1.0, rng);
            if (recent_draw >= recent_probability) minimum = 0;
        }
        const TI end = rlt::random::uniform_int_distribution(
            typename DEVICE::SPEC::RANDOM{}, minimum, TI(count - 1), rng);
        if (extract_history_window(rb, end, learn_limit, window)) return true;
    }
    return false;
}

template <typename Actor>
typename Actor::State burn_in(const Actor& actor, const HistoryWindowFor<typename Actor::Input>& window) {
    typename Actor::State state{};
    for (std::size_t t = 0; t < window.burn; ++t)
        state = actor.advance(window.inputs[t], state).state;
    return state;
}

template <typename Actor, typename REPLAY>
typename Actor::Output next_history_action(const Actor& actor, const REPLAY& rb,
                                          std::size_t row, const typename Actor::State& state) {
    // The history ends in the current observation. Extend it once using the
    // stored next observation and the action actually applied to this transition.
    if constexpr (std::tuple_size_v<typename Actor::Input> != 22) {
        const auto next = full_observation(rb.next_observations, row);
        return actor.action(actor.advance(next, state).state.h);
    } else {
        const auto next = history_input(rb.next_observations, row, rb.actions, row, false);
        return actor.action(actor.advance(next, state).state.h);
    }
}

} // namespace learning_to_fly::rnn
