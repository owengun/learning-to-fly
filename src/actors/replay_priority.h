#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace learning_to_fly::rnn {

enum class ReplayPriority { uniform, td_error, recovery };

struct RecoveryWindow {
    static constexpr std::size_t horizon = 25;
    static constexpr double entry = 0.04;
    static constexpr double recovered = 0.025;
    enum class Outcome { none, success, failure };

    std::size_t elapsed = 0;
    bool active = false;
    bool armed = true;

    Outcome observe(double error, bool terminated, bool time_limit) {
        if (active) {
            ++elapsed;
            if (terminated || error <= recovered || elapsed >= horizon) {
                active = false;
                armed = !terminated && error <= recovered;
                return armed ? Outcome::success : Outcome::failure;
            }
        }
        if (time_limit) {
            active = false;
            return Outcome::none;
        }
        if (error <= recovered) armed = true;
        if (!active && armed && error >= entry) {
            elapsed = 0;
            active = !terminated;
            armed = false;
            if (terminated) return Outcome::failure;
        }
        return Outcome::none;
    }
};

template <typename DEVICE, typename STATE>
double tracking_max_axis_error(DEVICE& device, const STATE& state) {
    using T = std::remove_cv_t<std::remove_reference_t<decltype(state.position[0])>>;
    T target[3], velocity[3];
    RL_TOOLS_NAMESPACE_WRAPPER::rl_tools::rl::environments::multirotor::target_trajectory(
        device, state, T(0), target, velocity);
    double error = 0;
    for (std::size_t axis = 0; axis < 3; ++axis)
        error = std::max(error, static_cast<double>(std::abs(state.position[axis] - target[axis])));
    return error;
}

struct CriticReplayPriority {
    ReplayPriority mode = ReplayPriority::uniform;
    std::vector<float> scores;
    RecoveryWindow event;
    std::size_t recovery_events = 0;
    std::size_t prioritized_draws = 0;

    void reset(ReplayPriority selected, std::size_t capacity) {
        mode = selected;
        if (mode != ReplayPriority::uniform) scores.assign(capacity, 1.0f);
    }

    void append(std::size_t row, double error, bool terminated, bool time_limit) {
        scores[row] = 1.0f;
        const auto outcome = event.observe(error, terminated, time_limit);
        if (outcome == RecoveryWindow::Outcome::none) return;
        ++recovery_events;
        // Only the current event, entirely within one episode.
        for (std::size_t i = 0; i <= event.elapsed; ++i)
            scores[(scores.size() + row - i) % scores.size()] = 4.0f;
    }
};

} // namespace learning_to_fly::rnn
