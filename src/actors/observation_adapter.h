
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <rl_tools/operations/cpu_mux.h>

namespace learning_to_fly::rnn {

using FullObservation = std::array<float, 146>;
using HistoryInput = std::array<float, 22>;

template <std::size_t DIM, typename MATRIX, typename TI = std::size_t>
std::array<float, DIM> extract_observation_row(const MATRIX& matrix, TI row = 0) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    std::array<float, DIM> input{};
    for (std::size_t i = 0; i < DIM; ++i) {
        input[i] = static_cast<float>(rlt::get(matrix, row, i));
    }
    return input;
}

// Convert one row of an RLtools observation matrix to 18-dim RNN input.
template <typename MATRIX, typename TI = std::size_t>
std::array<float, 18> extract_rltools_observation(const MATRIX& observation, TI row = 0) {
    return extract_observation_row<18>(observation, row);
}

template <typename OBSERVATIONS, typename TI = std::size_t>
FullObservation full_observation(const OBSERVATIONS& observations, TI row = 0) {
    static_assert(OBSERVATIONS::COLS == 146);
    return extract_observation_row<146>(observations, row);
}

template <typename OBSERVATIONS, typename ACTIONS, typename TI = std::size_t>
HistoryInput history_input(const OBSERVATIONS& observations, TI row,
                           const ACTIONS& actions, TI previous_row,
                           bool episode_start) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    HistoryInput input{};
    const auto base = extract_observation_row<18>(observations, row);
    std::copy(base.begin(), base.end(), input.begin());
    if (!episode_start) {
        for (std::size_t i = 0; i < 4; ++i) {
            input[18 + i] = static_cast<float>(rlt::get(actions, previous_row, i));
        }
    }
    return input;
}

template <typename REPLAY_BUFFER>
std::size_t replay_count(const REPLAY_BUFFER& rb) {
    return rb.full ? REPLAY_BUFFER::CAPACITY : static_cast<std::size_t>(rb.position);
}

template <typename REPLAY_BUFFER>
std::size_t replay_oldest(const REPLAY_BUFFER& rb) {
    return rb.full ? static_cast<std::size_t>(rb.position) : 0;
}

template <typename REPLAY_BUFFER>
std::size_t replay_physical(const REPLAY_BUFFER& rb, std::size_t logical) {
    return (replay_oldest(rb) + logical) % REPLAY_BUFFER::CAPACITY;
}

template <typename REPLAY_BUFFER>
bool replay_episode_end(const REPLAY_BUFFER& rb, std::size_t physical) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;
    return static_cast<bool>(rlt::get(rb.terminated, physical, 0)) ||
           static_cast<bool>(rlt::get(rb.truncated, physical, 0));
}

} // namespace learning_to_fly::rnn
