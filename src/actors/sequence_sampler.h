
#pragma once

#include "observation_adapter.h"
#include "rnn_td3_critic_update.h"
#include <array>
#include <cstddef>

namespace learning_to_fly::rnn {

template <std::size_t SEQ_LEN,
          std::size_t CAPACITY,
          typename REPLAY_BUFFER>
bool extract_sequence(
    const REPLAY_BUFFER& rb,
    std::size_t end_index,
    std::array<std::array<float, 18>, SEQ_LEN>& result
) {
    static_assert(SEQ_LEN > 0);
    static_assert(CAPACITY >= SEQ_LEN);

    // Number of valid transitions.
    const std::size_t count = replay_count(rb);

    if (count < SEQ_LEN || end_index >= count ||
        end_index < SEQ_LEN - 1) {
        return false;
    }

    const std::size_t first = end_index - (SEQ_LEN - 1);

    // Reject sequences that cross an episode boundary.
    // A terminal flag on the final transition is allowed.
    for (std::size_t t = 0; t + 1 < SEQ_LEN; ++t) {
        if (replay_episode_end(rb, replay_physical(rb, first + t))) {
            return false;
        }
    }

    // Read observations in chronological order.
    for (std::size_t t = 0; t < SEQ_LEN; ++t) {
        result[t] = extract_rltools_observation(rb.observations, replay_physical(rb, first + t));
    }

    return true;
}

template <
    std::size_t SEQ_LEN,
    std::size_t CAPACITY,
    typename DEVICE,
    typename REPLAY_BUFFER,
    typename BATCH,
    typename RNG
>
bool gather_aligned_sequence_batch(
    DEVICE& device,
    const REPLAY_BUFFER& rb,
    BATCH& batch,
    std::array<
        std::array<std::array<float, 18>, SEQ_LEN>,
        BATCH::BATCH_SIZE
    >& current_sequences,
    std::array<
        std::array<std::array<float, 18>, SEQ_LEN>,
        BATCH::BATCH_SIZE
    >& next_sequences,
    RNG& rng
) {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;

    const std::size_t count = replay_count(rb);

    if (count < SEQ_LEN) {
        return false;
    }

    constexpr std::size_t BATCH_SIZE = BATCH::BATCH_SIZE;

    for (std::size_t row_i = 0; row_i < BATCH_SIZE; ++row_i) {
        bool found = false;
        std::size_t end_index = 0;

        for (std::size_t attempt = 0; attempt < 128; ++attempt) {
            auto candidate = rlt::random::uniform_int_distribution(
                typename DEVICE::SPEC::RANDOM(),
                static_cast<typename DEVICE::index_t>(SEQ_LEN - 1),
                static_cast<typename DEVICE::index_t>(count - 1),
                rng
            );

            if (extract_sequence<SEQ_LEN, CAPACITY>(
                    rb, candidate, current_sequences[row_i])) {
                end_index = candidate;
                found = true;
                break;
            }
        }

        if (!found) {
            return false;
        }

        const std::size_t physical = replay_physical(rb, end_index);

        // Next sequence = shift current sequence,
        // then append next observation of this transition.
        for (std::size_t t = 0; t + 1 < SEQ_LEN; ++t) {
            next_sequences[row_i][t] =
                current_sequences[row_i][t + 1];
        }
        next_sequences[row_i][SEQ_LEN - 1] =
            extract_rltools_observation(rb.next_observations, physical);

        copy_replay_transition_to_critic_batch(device, rb, batch, physical, row_i);
    }

    return true;
}

} // namespace learning_to_fly::rnn
