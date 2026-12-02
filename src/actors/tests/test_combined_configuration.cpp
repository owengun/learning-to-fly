#include "training.h"
#include "steps/adaptive_curriculum.h"

#include <iostream>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <utility>

int main() {
    using Recovery = learning_to_fly::rnn::RecoveryWindow;
    Recovery recovery;
    if (recovery.observe(0.041, false, false) != Recovery::Outcome::none ||
        recovery.observe(0.024, false, false) != Recovery::Outcome::success ||
        recovery.observe(0.041, false, false) != Recovery::Outcome::none ||
        recovery.observe(0.051, true, false) != Recovery::Outcome::failure) return 1;
    recovery = {};
    recovery.observe(0.041, false, false);
    for (std::size_t i = 1; i < Recovery::horizon; ++i) {
        if (recovery.observe(0.034, false, false) != Recovery::Outcome::none) return 1;
    }
    if (recovery.observe(0.034, false, false) != Recovery::Outcome::failure) return 1;
    recovery = {};
    recovery.observe(0.041, false, false);
    if (recovery.observe(0.033, false, true) != Recovery::Outcome::none || recovery.active) return 1;
    using Ablation = learning_to_fly::config::CombinedAblationSpec<2, 50>;
    using Config = learning_to_fly::config::Config<Ablation>;
    using State = learning_to_fly::TrainingState<Config>;
    using Actor = std::remove_reference_t<decltype(std::declval<State>().rnn_actor)>;

    static_assert(Ablation::TRAJECTORY_TRACKING);
    static_assert(!Ablation::ENABLE_CURRICULUM);
    static_assert(Ablation::NUM_TRAJECTORY_POINTS == 2);
    static_assert(Ablation::TRAJECTORY_INTERVAL_MS == 50);
    static_assert(Ablation::REWARD_TYPE == 2);
    static_assert(Config::ENVIRONMENT::OBSERVATION_DIM == 152);
    static_assert(std::tuple_size_v<typename Actor::Input> == 152);
    static_assert(Actor::parameter_count == 14070);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v4{};
    assert(learning_to_fly::steps::adaptive::resolve_variant("v4", v4));
    assert(!v4.precision_curriculum);
    assert(v4.trajectory_gate);
    assert(v4.wind_factors[0] == 1.0f && v4.wind_factors[4] == 3.0f);
    assert(v4.mass_max_factors[0] == 1.0f && v4.mass_max_factors[4] == 1.20f);
    for (const auto reward_stage : v4.reward_stages) assert(reward_stage == 0);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v6{};
    assert(learning_to_fly::steps::adaptive::resolve_variant("v6", v6));
    assert(!v6.precision_curriculum);
    assert(v6.trajectory_gate);
    assert(v6.randomize_wind_range);
    for (const auto reward_stage : v6.reward_stages) assert(reward_stage == 0);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v7{};
    assert(learning_to_fly::steps::adaptive::resolve_variant("v7", v7));
    assert(!v7.precision_curriculum);
    assert(v7.trajectory_gate);
    assert(v7.randomize_wind_range);
    assert(v7.weighted_difficulty_mixture);
    for (const auto reward_stage : v7.reward_stages) assert(reward_stage == 0);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v8{};
    assert(learning_to_fly::steps::adaptive::resolve_variant("v8", v8));
    assert(v8.trajectory_gate);
    assert(v8.randomize_wind_range);
    assert(v8.weighted_difficulty_mixture);
    assert(v8.constrain_realized_force);
    for (const auto reward_stage : v8.reward_stages) assert(reward_stage == 0);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v9{};
    assert(learning_to_fly::steps::adaptive::resolve_variant("v9", v9));
    assert(v9.trajectory_gate);
    assert(v9.randomize_wind_range);
    assert(v9.weighted_difficulty_mixture);
    assert(!v9.constrain_realized_force);
    assert(v9.exact_endpoint_bucket);
    assert(v9.recent_replay);
    assert(v9.stable_gate);
    assert(v9.recent_replay_probability == 1.0f);
    for (const auto reward_stage : v9.reward_stages) assert(reward_stage == 0);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v10{};
    assert(learning_to_fly::steps::adaptive::resolve_variant("v10", v10));
    assert(v10.exact_endpoint_bucket);
    assert(v10.recent_replay);
    assert(v10.stable_gate);
    assert(v10.recent_replay_probability == 0.5f);

    learning_to_fly::steps::adaptive::Variant<typename Config::T> v11{};
    if (!learning_to_fly::steps::adaptive::resolve_variant("v11", v11) ||
        !v11.ramp_difficulty || v11.recent_replay_probability != 0.5f) return 1;
    learning_to_fly::steps::adaptive::DifficultyRamp ramp;
    ramp.start();
    if (ramp.interpolate(1.0, 3.0) != 1.0) return 1;
    for (std::size_t i = 0; i < ramp.duration / 2; ++i) ramp.advance();
    ramp.validate(false);
    ramp.advance();
    if (!ramp.paused || ramp.interpolate(1.0, 3.0) != 2.0) return 1;
    ramp.validate(true);
    for (std::size_t i = 0; i < ramp.duration / 2; ++i) ramp.advance();
    if (ramp.active() || ramp.paused || ramp.interpolate(1.0, 3.0) != 3.0) return 1;

    // The actor does not receive force or mass, but v8 training can constrain
    // the realized force norm used by the simulator.
    typename Config::DEVICE device;
    typename Config::ENVIRONMENT environment;
    environment.parameters = ::parameters::environment<
        typename Config::T, typename Config::TI, Ablation>::parameters;
    environment.parameters.disturbances.random_force.min_norm = 0.04f;
    environment.parameters.disturbances.random_force.max_norm = 0.05f;
    auto rng = rlt::random::default_engine(typename Config::DEVICE::SPEC::RANDOM(), 123);
    for (int sample_i = 0; sample_i < 100; ++sample_i) {
        typename Config::ENVIRONMENT::State sampled_state;
        rlt::sample_initial_state(device, environment, sampled_state, rng);
        const float force_norm = std::sqrt(
            sampled_state.force[0] * sampled_state.force[0]
            + sampled_state.force[1] * sampled_state.force[1]
            + sampled_state.force[2] * sampled_state.force[2]);
        assert(force_norm >= 0.04f - 1e-6f);
        assert(force_norm <= 0.05f + 1e-6f);
    }

    std::cout << "Combined adaptive GRU trajectory configuration passed\n";
    return 0;
}
