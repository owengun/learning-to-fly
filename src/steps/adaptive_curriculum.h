#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace learning_to_fly::steps::adaptive {
    namespace rlt = RL_TOOLS_NAMESPACE_WRAPPER::rl_tools;

    struct FinalConfig : learning_to_fly::config::Config<learning_to_fly::config::AdaptiveAblationSpec> {
        using TI = typename learning_to_fly::config::Config<learning_to_fly::config::AdaptiveAblationSpec>::TI;
        static constexpr TI STEP_LIMIT = 400001;
        static constexpr TI ACTOR_CHECKPOINT_INTERVAL = 25000;
    };

    template <typename T>
    struct Variant {
        const char* name;
        const char* run_suffix;
        const char* description;
        std::array<T, 5> wind_factors;
        std::array<T, 5> mass_max_factors;
        std::array<int, 5> reward_stages;
        bool precision_curriculum;
        bool independent_precision;
        bool trajectory_gate;
        bool randomize_wind_range;
        bool weighted_difficulty_mixture;
        bool constrain_realized_force;
        bool exact_endpoint_bucket;
        bool recent_replay;
        bool stable_gate;
        T recent_replay_probability;
        bool ramp_difficulty = false;
        bool fixed_difficulty = false;
    };

    template <typename T>
    inline bool resolve_variant(const std::string& name, Variant<T>& out) {
        if (name == "v5") {
            out = {"v5", "_adaptive_v5", "Adaptive curriculum v5: baseline-level precision constraints",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 1, 1, 2, 2}, false, false, false, false, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "v4") {
            out = {"v4", "_combined_v4", "Combined v4: fixed 5 cm precision with gradual wind/mass curriculum",
                   {(T)1.0, (T)1.25, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.03, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, true, false, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "v6") {
            out = {"v6", "_combined_v6", "Combined v6: fixed 5 cm precision with mixed wind/mass curriculum",
                   {(T)1.0, (T)1.25, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.03, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, true, true, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "v7") {
            out = {"v7", "_combined_v7", "Combined v7: adaptive weighted nominal/mid/hard dynamics mixture",
                   {(T)1.0, (T)1.25, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.03, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, true, true, true, false, false, false, false, (T)0};
            return true;
        }
        if (name == "v8") {
            out = {"v8", "_combined_v8", "Combined v8: adaptive mixture with realized force-magnitude bins",
                   {(T)1.0, (T)1.25, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.03, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, true, true, true, true, false, false, false, (T)0};
            return true;
        }
        if (name == "v9") {
            out = {"v9", "_combined_v9", "Combined v9: evaluation-matched endpoints with recent replay",
                   {(T)1.0, (T)1.25, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.03, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, true, true, true, false, true, true, true, (T)1.0};
            return true;
        }
        if (name == "v10" || name == "v11") {
            const bool ramp = name == "v11";
            out = {ramp ? "v11" : "v10", ramp ? "_combined_v11" : "_combined_v10",
                   ramp ? "Combined v11: validation-controlled difficulty ramp" : "Combined v10: evaluation-matched endpoints with 50/50 replay",
                   {(T)1.0, (T)1.25, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.03, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, true, true, true, false, true, true, true, (T)0.5, ramp};
            return true;
        }
        if (name == "v2") {
            out = {"v2", "_combined_v2", "Combined v2: precision corridor plus adaptive force/mass curriculum",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 1, 1, 2, 2}, true, false, false, false, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "v3") {
            out = {"v3", "_combined_v3", "Combined v3: independent precision and force/mass curricula",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 1, 1, 2, 2}, true, true, false, false, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "force-only") {
            out = {"force-only", "_adaptive_v5_force_only", "Adaptive curriculum v5 ablation: force only, fixed reward",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.0, (T)1.0, (T)1.0},
                   {0, 0, 0, 0, 0}, false, false, false, false, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "mass-only") {
            out = {"mass-only", "_adaptive_v5_mass_only", "Adaptive curriculum v5 ablation: mass only, fixed reward",
                   {(T)1.0, (T)1.0, (T)1.0, (T)1.0, (T)1.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, false, false, false, false, false, false, false, (T)0};
            return true;
        }
        if (name == "force-mass-fixed") {
            out = {"force-mass-fixed", "_adaptive_v5_force_mass_fixed_reward", "Adaptive curriculum v5 ablation: force plus mass, fixed reward",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}, false, false, false, false, false, false, false, false, false, (T)0};
            return true;
        }
        return false;
    }

    struct DifficultyRamp {
        static constexpr std::size_t duration = 50000;
        std::size_t steps = duration;
        bool paused = false;

        bool active() const { return steps < duration; }
        void start() { steps = 0; paused = false; }
        void finish() { steps = duration; paused = false; }
        void advance() { if (active() && !paused) ++steps; }
        void validate(bool nominal_retained) { paused = active() && !nominal_retained; }

        template <typename T>
        T interpolate(T from, T to) const {
            if (!active()) return to;
            return from + (to - from) * (static_cast<T>(steps) / static_cast<T>(duration));
        }
    };

    template <typename T_CONFIG>
    struct TrainingState : learning_to_fly::TrainingState<T_CONFIG> {
        using CONFIG = T_CONFIG;
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        using RNG = decltype(rlt::random::default_engine(typename CONFIG::DEVICE::SPEC::RANDOM()));

        struct Transition {
            TI step;
            TI from_stage;
            TI to_stage;
            T episode_length_mean;
            T mean_position_error;
            T return_per_step;
            T stress_episode_length_mean;
            T stress_mean_position_error;
            T stress_return_per_step;
            std::string reason;
        };

        static constexpr TI STRESS_VALIDATION_N_EPISODES = 30;
        using STRESS_VALIDATION_SPEC = rlt::rl::utils::validation::Specification<T, TI, typename CONFIG::ENVIRONMENT>;
        using STRESS_TASK_SPEC = rlt::rl::utils::validation::TaskSpecification<
            STRESS_VALIDATION_SPEC,
            STRESS_VALIDATION_N_EPISODES,
            CONFIG::ENVIRONMENT_STEP_LIMIT
        >;
        rlt::rl::utils::validation::Task<STRESS_TASK_SPEC> stress_task;
        typename CONFIG::ENVIRONMENT stress_validation_envs[STRESS_VALIDATION_N_EPISODES];
        typename CONFIG::ACTOR_TYPE::template DoubleBuffer<STRESS_VALIDATION_N_EPISODES> stress_validation_actor_buffers;

        Variant<T> variant{};
        TI curriculum_stage = 0;
        TI precision_stage = 0;
        TI reward_stage = 0;
        TI consecutive_passes = 0;
        TI consecutive_failures = 0;
        TI last_transition_step = 0;
        DifficultyRamp difficulty_ramp;
        T promotion_nominal_length = 0;
        T nominal_mass = 0;
        T base_force_std = 0;
        RNG rng_curriculum;
        std::vector<Transition> transitions;
    };

    template <typename DEVICE, typename TASK>
    typename TASK::SPEC::T compute_mean_position_error(DEVICE& device, TASK& task) {
        using T = typename TASK::SPEC::T;
        using TI = typename TASK::SPEC::TI;
        T sum = 0;
        TI count = 0;
        for (TI episode_i = 0; episode_i < TASK::SPEC::N_EPISODES; episode_i++) {
            auto& episode_buffer = task.episode_buffer[episode_i];
            for (TI step_i = 0; step_i < task.episode_length[episode_i]; step_i++) {
                auto& state = rlt::get(episode_buffer.states, step_i, 0);
                const T squared = state.position[0] * state.position[0]
                                + state.position[1] * state.position[1]
                                + state.position[2] * state.position[2];
                sum += rlt::math::sqrt(device.math, squared);
                count++;
            }
        }
        return count > 0 ? sum / count : std::numeric_limits<T>::infinity();
    }

#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
    template <typename T>
    struct RecurrentValidationMetrics {
        T episode_length_mean = 0;
        T mean_position_error = 0;
        T return_mean = 0;
        std::size_t recovery_successes = 0;
        std::size_t recovery_failures = 0;
    };

    template <typename CONFIG>
    RecurrentValidationMetrics<typename CONFIG::T> evaluate_recurrent_policy(
        TrainingState<CONFIG>& ts, bool stress, bool measure_recovery = false, std::ostream* rollout = nullptr) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        using ENVIRONMENT = typename CONFIG::ENVIRONMENT;
        constexpr TI N_EPISODES = TrainingState<CONFIG>::STRESS_VALIDATION_N_EPISODES;

        ENVIRONMENT env;
        env.parameters = parameters::environment<T, TI, typename CONFIG::ABLATION_SPEC>::parameters;
        if (stress) {
            env.parameters.disturbances.random_force.std *= (T)3.0;
            env.parameters.dynamics.mass *= (T)1.20;
        }

        rlt::MatrixStatic<rlt::matrix::Specification<T, TI, 1, ENVIRONMENT::OBSERVATION_DIM>> observation;
        rlt::MatrixStatic<rlt::matrix::Specification<T, TI, 1, ENVIRONMENT::ACTION_DIM>> action;
        rlt::malloc(ts.device, observation);
        rlt::malloc(ts.device, action);

        T total_return = 0;
        T total_error = 0;
        TI total_steps = 0;
        std::size_t recovery_successes = 0, recovery_failures = 0;
        auto actor = ts.rnn_actor;
        for (TI episode_i = 0; episode_i < (rollout ? TI(1) : N_EPISODES); ++episode_i) {
            typename ENVIRONMENT::State state, next_state;
            rlt::sample_initial_state(ts.device, env, state, ts.rng_eval);
            actor.reset();
            learning_to_fly::rnn::RecoveryWindow recovery;
            for (TI step_i = 0; step_i < CONFIG::ENVIRONMENT_STEP_LIMIT; ++step_i) {
                rlt::observe(ts.device, env, state, observation, ts.rng_eval);
                const auto input = learning_to_fly::rnn::full_observation(observation, 0);
                const auto output = actor.forward(input);
                for (TI action_i = 0; action_i < ENVIRONMENT::ACTION_DIM; ++action_i) {
                    rlt::set(action, 0, action_i, output[action_i]);
                }
                rlt::step(ts.device, env, state, action, next_state, ts.rng_eval);
                total_return += rlt::reward(ts.device, env, state, action, next_state, ts.rng_eval);

                T target_position[3], target_velocity[3];
                rlt::rl::environments::multirotor::target_trajectory(
                    ts.device, next_state, (T)0, target_position, target_velocity);
                T squared_error = 0;
                T max_axis_error = 0;
                for (TI axis = 0; axis < 3; ++axis) {
                    const T error = next_state.position[axis] - target_position[axis];
                    squared_error += error * error;
                    if (measure_recovery) max_axis_error = std::max(max_axis_error, std::abs(error));
                }
                total_error += rlt::math::sqrt(ts.device.math, squared_error);
                ++total_steps;

                const bool terminated = rlt::terminated(ts.device, env, next_state, ts.rng_eval);
                if (rollout) {
                    *rollout << (step_i + 1) * env.parameters.integration.dt;
                    for (T value : next_state.position) *rollout << ',' << value;
                    for (T value : target_position) *rollout << ',' << value;
                    for (T value : next_state.orientation) *rollout << ',' << value;
                    *rollout << ',' << terminated << '\n';
                }
                if (measure_recovery) {
                    const auto outcome = recovery.observe(max_axis_error, terminated, step_i + 1 == CONFIG::ENVIRONMENT_STEP_LIMIT && !terminated);
                    recovery_successes += outcome == learning_to_fly::rnn::RecoveryWindow::Outcome::success;
                    recovery_failures += outcome == learning_to_fly::rnn::RecoveryWindow::Outcome::failure;
                }
                state = next_state;
                if (terminated) break;
            }
        }

        rlt::free(ts.device, observation);
        rlt::free(ts.device, action);
        RecurrentValidationMetrics<T> metrics;
        metrics.episode_length_mean = static_cast<T>(total_steps) / static_cast<T>(rollout ? 1 : N_EPISODES);
        metrics.mean_position_error = total_steps > 0
            ? total_error / static_cast<T>(total_steps)
            : std::numeric_limits<T>::infinity();
        metrics.return_mean = total_return / static_cast<T>(rollout ? 1 : N_EPISODES);
        metrics.recovery_successes = recovery_successes;
        metrics.recovery_failures = recovery_failures;
        return metrics;
    }
#endif

    template <typename CONFIG>
    void init(TrainingState<CONFIG>& ts, const Variant<typename CONFIG::T>& variant, typename CONFIG::TI seed) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        using ABLATION_SPEC = typename CONFIG::ABLATION_SPEC;

        ts.variant = variant;
        auto env_parameters = parameters::environment<T, TI, ABLATION_SPEC>::parameters;
        auto env_parameters_eval = parameters::environment<T, TI, learning_to_fly::config::template ABLATION_SPEC_EVAL<ABLATION_SPEC>>::parameters;
        for (auto& env : ts.envs) {
            env.parameters = env_parameters;
        }
        ts.env_eval.parameters = env_parameters_eval;

        const TI effective_seed = CONFIG::BASE_SEED + seed;
        ts.run_name = learning_to_fly::helpers::run_name<ABLATION_SPEC, CONFIG>(effective_seed) + variant.run_suffix;
        rlt::construct(ts.device, ts.device.logger, std::string("logs"), ts.run_name);
        rlt::set_step(ts.device, ts.device.logger, 0);
        rlt::add_scalar(ts.device, ts.device.logger, "loop/seed", effective_seed);
        rlt::rl::algorithms::td3::loop::init(ts, effective_seed);
        ts.off_policy_runner.parameters = CONFIG::off_policy_runner_parameters;
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
        learning_to_fly::init_recurrent(ts, effective_seed);
#endif

        for (typename CONFIG::ENVIRONMENT& env : ts.validation_envs) {
            env.parameters = parameters::environment<T, TI, ABLATION_SPEC>::parameters;
        }
        rlt::malloc(ts.device, ts.validation_actor_buffers);
        rlt::init(ts.device, ts.task, ts.validation_envs, ts.rng_eval);

        for (typename CONFIG::ENVIRONMENT& env : ts.stress_validation_envs) {
            env.parameters = parameters::environment<T, TI, ABLATION_SPEC>::parameters;
            env.parameters.disturbances.random_force.std *= (T)3.0;
            env.parameters.dynamics.mass *= (T)1.20;
        }
        rlt::malloc(ts.device, ts.stress_validation_actor_buffers);
        rlt::init(ts.device, ts.stress_task, ts.stress_validation_envs, ts.rng_eval);

        ts.curriculum_stage = 0;
        ts.precision_stage = 0;
        ts.reward_stage = 0;
        ts.consecutive_passes = 0;
        ts.consecutive_failures = 0;
        ts.last_transition_step = 0;
        ts.nominal_mass = env_parameters.dynamics.mass;
        ts.base_force_std = env_parameters.disturbances.random_force.std;
        ts.rng_curriculum = rlt::random::default_engine(typename CONFIG::DEVICE::SPEC::RANDOM(), effective_seed + 1000003);

        std::cout << variant.description << std::endl;
        std::cout << "Seed: " << effective_seed << std::endl;
        std::cout << "Nominal mass: " << ts.nominal_mass << " kg" << std::endl;
        std::cout << "Base force std: " << ts.base_force_std << " N" << std::endl;
    }

    template <typename CONFIG>
    void apply_precision_stage(TrainingState<CONFIG>& ts) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        constexpr T PRECISION_CORRIDOR[] = {(T)0.20, (T)0.12, (T)0.08, (T)0.06, (T)0.05};
        if (!ts.variant.precision_curriculum) return;
        const TI precision_stage = ts.variant.independent_precision
            ? ts.precision_stage
            : ts.curriculum_stage;
        for (auto& env : ts.off_policy_runner.envs) {
            env.parameters.mdp.termination.position_threshold = PRECISION_CORRIDOR[precision_stage];
        }
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/precision_stage", precision_stage);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/position_threshold", PRECISION_CORRIDOR[precision_stage]);
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
        using OPTIMIZER_PARAMETERS = typename CONFIG::OPTIMIZER::PARAMETERS;
        if (ts.variant.independent_precision && precision_stage >= 4
            && ts.history_adam.alpha > OPTIMIZER_PARAMETERS::ALPHA * (T)0.5) {
            ts.history_adam.alpha = OPTIMIZER_PARAMETERS::ALPHA * (T)0.1;
            std::cout << "[Combined v3] Actor Adam LR reduced to " << ts.history_adam.alpha
                      << " at precision stage " << precision_stage << std::endl;
        }
#endif
    }

    template <typename CONFIG>
    void update_precision_schedule(TrainingState<CONFIG>& ts) {
        using TI = typename CONFIG::TI;
        if (!ts.variant.independent_precision) return;
        constexpr TI TRANSITION_STEPS[] = {0, 100000, 250000, 500000, 750000};
        TI target_stage = 0;
        for (TI stage = 1; stage < 5; ++stage) {
            if (ts.step >= TRANSITION_STEPS[stage]) target_stage = stage;
        }
        if (target_stage != ts.precision_stage) {
            const TI previous = ts.precision_stage;
            ts.precision_stage = target_stage;
            apply_precision_stage(ts);
            std::cout << "Precision curriculum transition " << previous << " -> " << target_stage
                      << " at step " << ts.step << std::endl;
        }
    }

    template <typename CONFIG>
    void apply_stage(TrainingState<CONFIG>& ts) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;

        const TI stage = ts.curriculum_stage;
        for (auto& env : ts.off_policy_runner.envs) {
            // v6 samples the full range on reset, preserving nominal examples
            // even at the hardest stage.  Set the lower bound here so active
            // episodes are never abruptly pushed into a new disturbance level.
            env.parameters.disturbances.random_force.std = ts.base_force_std
                * (ts.variant.randomize_wind_range ? (T)1.0 : ts.variant.wind_factors[stage]);
        }

        const TI target_reward_stage = static_cast<TI>(ts.variant.reward_stages[stage]);
        const bool reward_changed = ts.reward_stage != target_reward_stage;
        const auto base_parameters = parameters::environment<T, TI, typename CONFIG::ABLATION_SPEC>::parameters;
        for (auto& env : ts.off_policy_runner.envs) {
            env.parameters.mdp.reward = base_parameters.mdp.reward;
            for (TI promotion = 0; promotion < target_reward_stage; promotion++) {
                env.parameters.mdp.reward.action = rlt::math::min(ts.device.math, env.parameters.mdp.reward.action * (T)1.4, (T)1.0);
                env.parameters.mdp.reward.position = rlt::math::min(ts.device.math, env.parameters.mdp.reward.position * (T)1.2, (T)40.0);
                env.parameters.mdp.reward.linear_velocity = rlt::math::min(ts.device.math, env.parameters.mdp.reward.linear_velocity * (T)1.4, (T)1.0);
            }
        }
        ts.reward_stage = target_reward_stage;
        if (reward_changed && (ts.off_policy_runner.replay_buffers[0].position > 0 || ts.off_policy_runner.replay_buffers[0].full)) {
            rlt::recalculate_rewards(ts.device, ts.off_policy_runner.replay_buffers[0], ts.off_policy_runner.envs[0], ts.rng_eval);
        }

        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stage", stage);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/wind_force_std", ts.base_force_std * ts.variant.wind_factors[stage]);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/mass_factor_min", (T)1.0);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/mass_factor_max", ts.variant.mass_max_factors[stage]);
        if (ts.variant.precision_curriculum) {
            apply_precision_stage(ts);
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
            using OPTIMIZER_PARAMETERS = typename CONFIG::OPTIMIZER::PARAMETERS;
            if (!ts.variant.independent_precision && stage >= 2
                && ts.history_adam.alpha > OPTIMIZER_PARAMETERS::ALPHA * (T)0.5) {
                ts.history_adam.alpha = OPTIMIZER_PARAMETERS::ALPHA * (T)0.1;
                std::cout << "[Combined v2] Actor Adam LR reduced to " << ts.history_adam.alpha
                          << " at curriculum stage " << stage << std::endl;
            }
#endif
        }
    }

    template <typename CONFIG>
    void randomize_dynamics_on_episode_reset(TrainingState<CONFIG>& ts) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        // v7 keeps a permanent nominal fraction while increasing both the
        // probability and the upper bound of hard dynamics with curriculum
        // stage.  The policy never observes the selected bucket or factors.
        constexpr T NOMINAL_PROBABILITY[] = {(T)1.00, (T)0.70, (T)0.50, (T)0.30, (T)0.25};
        constexpr T HARD_PROBABILITY[] = {(T)0.00, (T)0.10, (T)0.20, (T)0.30, (T)0.40};
        constexpr T V9_NOMINAL_PROBABILITY[] = {(T)1.00, (T)0.65, (T)0.50, (T)0.40, (T)0.40};
        constexpr T V9_HARD_PROBABILITY[] = {(T)0.00, (T)0.15, (T)0.25, (T)0.35, (T)0.40};
        constexpr T HARD_RANGE_FRACTION = (T)0.75;
        typename CONFIG::DEVICE::SPEC::RANDOM random_device;
        for (TI env_i = 0; env_i < CONFIG::N_ENVIRONMENTS; env_i++) {
            if (rlt::get(ts.off_policy_runner.truncated, 0, env_i)) {
                const TI stage = ts.curriculum_stage;
                const TI previous = stage > 0 ? stage - 1 : stage;
                const T mass_max = ts.difficulty_ramp.interpolate(
                    ts.variant.mass_max_factors[previous], ts.variant.mass_max_factors[stage]);
                const T wind_max = ts.difficulty_ramp.interpolate(
                    ts.variant.wind_factors[previous], ts.variant.wind_factors[stage]);
                T mass_min = (T)1.0;
                T wind_min = (T)1.0;
                T bucket = (T)1.0; // 0: nominal, 1: middle, 2: hard
                if (ts.variant.weighted_difficulty_mixture) {
                    const T draw = rlt::random::uniform_real_distribution(
                        random_device, (T)0.0, (T)1.0, ts.rng_curriculum);
                    const T nominal_probability = ts.variant.exact_endpoint_bucket
                        ? ts.difficulty_ramp.interpolate(V9_NOMINAL_PROBABILITY[previous], V9_NOMINAL_PROBABILITY[stage])
                        : NOMINAL_PROBABILITY[stage];
                    const T hard_probability = ts.variant.exact_endpoint_bucket
                        ? ts.difficulty_ramp.interpolate(V9_HARD_PROBABILITY[previous], V9_HARD_PROBABILITY[stage])
                        : HARD_PROBABILITY[stage];
                    if (draw < nominal_probability) {
                        bucket = (T)0.0;
                    }
                    else if (draw >= (T)1.0 - hard_probability) {
                        bucket = (T)2.0;
                        mass_min = (T)1.0 + HARD_RANGE_FRACTION * (mass_max - (T)1.0);
                        wind_min = (T)1.0 + HARD_RANGE_FRACTION * (wind_max - (T)1.0);
                    }
                }

                T mass_factor = (T)1.0;
                T wind_factor = (T)1.0;
                if (!ts.variant.weighted_difficulty_mixture || bucket > (T)0.5) {
                    mass_factor = rlt::random::uniform_real_distribution(
                        random_device, mass_min, mass_max, ts.rng_curriculum);
                    if (ts.variant.randomize_wind_range) {
                        wind_factor = rlt::random::uniform_real_distribution(
                            random_device, wind_min, wind_max, ts.rng_curriculum);
                    }
                }
                if (ts.variant.exact_endpoint_bucket && bucket > (T)1.5) {
                    // Match the fixed stress evaluation endpoint exactly.  Force
                    // remains an unconstrained Gaussian; only sigma and mass vary.
                    mass_factor = mass_max;
                    wind_factor = wind_max;
                }
                ts.off_policy_runner.envs[env_i].parameters.dynamics.mass = ts.nominal_mass * mass_factor;
                rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/episode_mass_factor", mass_factor, 1000);
                if (ts.variant.randomize_wind_range) {
                    ts.off_policy_runner.envs[env_i].parameters.disturbances.random_force.std = ts.base_force_std * wind_factor;
                    rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/episode_wind_factor", wind_factor, 1000);
                }
                auto& force_distribution = ts.off_policy_runner.envs[env_i].parameters.disturbances.random_force;
                force_distribution.min_norm = (T)-1.0;
                force_distribution.max_norm = (T)-1.0;
                if (ts.variant.constrain_realized_force && bucket > (T)0.5) {
                    const T force_sigma = ts.base_force_std * wind_factor;
                    if (bucket > (T)1.5) {
                        force_distribution.min_norm = force_sigma * (T)1.5;
                        force_distribution.max_norm = force_sigma * (T)2.5;
                    }
                    else {
                        force_distribution.min_norm = force_sigma * (T)0.75;
                        force_distribution.max_norm = force_sigma * (T)2.0;
                    }
                    rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/force_norm_min", force_distribution.min_norm, 1000);
                    rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/force_norm_max", force_distribution.max_norm, 1000);
                }
                if (ts.variant.weighted_difficulty_mixture) {
                    rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/episode_difficulty_bucket", bucket, 1000);
                }
            }
        }
    }

    template <typename CONFIG>
    void adaptive_validation_and_gate(TrainingState<CONFIG>& ts) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        constexpr TI VALIDATION_INTERVAL = 25000;
        constexpr TI MIN_STAGE_DWELL = 50000;
        constexpr TI REQUIRED_CONSECUTIVE_PASSES = 3;
        constexpr TI REQUIRED_CONSECUTIVE_FAILURES = 1;
        constexpr TI ROLLBACK_GRACE = 25000;
        constexpr TI MAX_STAGE = 4;
        constexpr T LENGTH_THRESHOLDS[] = {(T)250, (T)350, (T)425, (T)450};
        constexpr T POSITION_ERROR_THRESHOLDS[] = {(T)0.32, (T)0.30, (T)0.28, (T)0.25};
        constexpr T RETURN_PER_STEP_THRESHOLDS[] = {(T)-1.00, (T)-0.75, (T)-0.50, (T)-0.25};
        constexpr T RETENTION_LENGTH[] = {(T)0, (T)150, (T)250, (T)350, (T)400};
        constexpr T RETENTION_POSITION_ERROR[] = {(T)1.0, (T)0.35, (T)0.33, (T)0.31, (T)0.30};
        constexpr T RETENTION_RETURN_PER_STEP[] = {(T)-10, (T)-2.0, (T)-1.5, (T)-1.0, (T)-0.75};
        constexpr T STRESS_LENGTH_THRESHOLDS[] = {(T)300, (T)325, (T)350, (T)375};
        constexpr T STRESS_POSITION_ERROR_THRESHOLDS[] = {(T)0.45, (T)0.40, (T)0.36, (T)0.33};
        constexpr T STRESS_RETURN_PER_STEP_THRESHOLDS[] = {(T)-2.0, (T)-1.5, (T)-1.0, (T)-0.75};
        constexpr T STRESS_RETENTION_LENGTH[] = {(T)0, (T)350, (T)375, (T)400, (T)425};
        constexpr T STRESS_RETENTION_POSITION_ERROR[] = {(T)1.0, (T)0.45, (T)0.40, (T)0.36, (T)0.33};
        constexpr T STRESS_RETENTION_RETURN_PER_STEP[] = {(T)-10, (T)-2.5, (T)-2.0, (T)-1.5, (T)-1.0};
        constexpr T V2_LENGTH_THRESHOLDS[] = {(T)200, (T)275, (T)350, (T)425};
        constexpr T V2_POSITION_ERROR_THRESHOLDS[] = {(T)0.040, (T)0.035, (T)0.030, (T)0.0275};
        constexpr T V2_STRESS_LENGTH_THRESHOLDS[] = {(T)100, (T)150, (T)200, (T)250};
        constexpr T V2_STRESS_POSITION_ERROR_THRESHOLDS[] = {(T)0.045, (T)0.040, (T)0.035, (T)0.0325};
        constexpr T V2_RETENTION_LENGTH[] = {(T)0, (T)150, (T)225, (T)300, (T)375};
        constexpr T V2_RETENTION_POSITION_ERROR[] = {(T)1.0, (T)0.045, (T)0.040, (T)0.035, (T)0.0325};
        constexpr T V2_STRESS_RETENTION_LENGTH[] = {(T)0, (T)75, (T)110, (T)160, (T)210};
        constexpr T V2_STRESS_RETENTION_POSITION_ERROR[] = {(T)1.0, (T)0.050, (T)0.045, (T)0.040, (T)0.035};
        // Gates calibrated from the strict-5-cm combined v1 learning curve.  They
        // deliberately change only disturbance and mass; termination, reward,
        // replay semantics, and optimizer learning rate remain stationary.
        constexpr T V4_LENGTH_THRESHOLDS[] = {(T)150, (T)180, (T)220, (T)260};
        constexpr T V4_POSITION_ERROR_THRESHOLDS[] = {(T)0.040, (T)0.038, (T)0.035, (T)0.033};
        constexpr T V4_STRESS_LENGTH_THRESHOLDS[] = {(T)50, (T)60, (T)75, (T)90};
        constexpr T V4_STRESS_POSITION_ERROR_THRESHOLDS[] = {(T)0.050, (T)0.0475, (T)0.045, (T)0.0425};
        constexpr T V4_RETENTION_LENGTH[] = {(T)0, (T)100, (T)120, (T)150, (T)180};
        constexpr T V4_RETENTION_POSITION_ERROR[] = {(T)1.0, (T)0.045, (T)0.043, (T)0.040, (T)0.038};
        constexpr T V4_STRESS_RETENTION_LENGTH[] = {(T)0, (T)35, (T)40, (T)50, (T)60};
        constexpr T V4_STRESS_RETENTION_POSITION_ERROR[] = {(T)1.0, (T)0.055, (T)0.0525, (T)0.050, (T)0.0475};

        if (ts.step % VALIDATION_INTERVAL != 0) {
            return;
        }

#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
        const auto nominal_metrics = evaluate_recurrent_policy(ts, false);
        const T episode_length_mean = nominal_metrics.episode_length_mean;
        const T position_error = nominal_metrics.mean_position_error;
        const T return_mean = nominal_metrics.return_mean;
        const T return_per_step = episode_length_mean > 0 ? return_mean / episode_length_mean : (T)-10;

        const auto stress_metrics = evaluate_recurrent_policy(ts, true);
        const T stress_episode_length_mean = stress_metrics.episode_length_mean;
        const T stress_position_error = stress_metrics.mean_position_error;
        const T stress_return_mean = stress_metrics.return_mean;
        const T stress_return_per_step = stress_episode_length_mean > 0 ? stress_return_mean / stress_episode_length_mean : (T)-10;
#else
        rlt::reset(ts.device, ts.task, ts.rng_eval);
        bool completed = false;
        while (!completed) {
            completed = rlt::step(ts.device, ts.task, ts.actor_critic.actor, ts.validation_actor_buffers, ts.rng_eval);
        }
        rlt::analyse_log(ts.device, ts.task, typename TrainingState<CONFIG>::SPEC::METRICS{});

        const T episode_length_mean = rlt::evaluate(ts.device, rlt::rl::utils::validation::metrics::EpisodeLengthMean{}, ts.task);
        const T position_error = compute_mean_position_error(ts.device, ts.task);
        const T return_mean = rlt::evaluate(ts.device, rlt::rl::utils::validation::metrics::ReturnMean{}, ts.task);
        const T return_per_step = episode_length_mean > 0 ? return_mean / episode_length_mean : (T)-10;

        rlt::reset(ts.device, ts.stress_task, ts.rng_eval);
        completed = false;
        while (!completed) {
            completed = rlt::step(ts.device, ts.stress_task, ts.actor_critic.actor, ts.stress_validation_actor_buffers, ts.rng_eval);
        }
        const T stress_episode_length_mean = rlt::evaluate(ts.device, rlt::rl::utils::validation::metrics::EpisodeLengthMean{}, ts.stress_task);
        const T stress_position_error = compute_mean_position_error(ts.device, ts.stress_task);
        const T stress_return_mean = rlt::evaluate(ts.device, rlt::rl::utils::validation::metrics::ReturnMean{}, ts.stress_task);
        const T stress_return_per_step = stress_episode_length_mean > 0 ? stress_return_mean / stress_episode_length_mean : (T)-10;
#endif

        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/gate_episode_length", episode_length_mean);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/gate_mean_position_error", position_error);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/gate_return_per_step", return_per_step);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stress_episode_length", stress_episode_length_mean);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stress_mean_position_error", stress_position_error);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stress_return_per_step", stress_return_per_step);
        std::cout << "[Adaptive Validation] step " << ts.step
                  << " | nominal length " << episode_length_mean
                  << " error " << position_error
                  << " return/step " << return_per_step
                  << " | stress length " << stress_episode_length_mean
                  << " error " << stress_position_error
                  << " return/step " << stress_return_per_step << std::endl;

        if (ts.variant.fixed_difficulty) return;

        if (ts.curriculum_stage > 0 && ts.step - ts.last_transition_step >= ROLLBACK_GRACE) {
            const T retention_length = ts.variant.trajectory_gate ? V4_RETENTION_LENGTH[ts.curriculum_stage]
                : (ts.variant.precision_curriculum ? V2_RETENTION_LENGTH[ts.curriculum_stage] : RETENTION_LENGTH[ts.curriculum_stage]);
            const T retention_error = ts.variant.trajectory_gate ? V4_RETENTION_POSITION_ERROR[ts.curriculum_stage]
                : (ts.variant.precision_curriculum ? V2_RETENTION_POSITION_ERROR[ts.curriculum_stage] : RETENTION_POSITION_ERROR[ts.curriculum_stage]);
            const T stress_retention_length = ts.variant.trajectory_gate ? V4_STRESS_RETENTION_LENGTH[ts.curriculum_stage]
                : (ts.variant.precision_curriculum ? V2_STRESS_RETENTION_LENGTH[ts.curriculum_stage] : STRESS_RETENTION_LENGTH[ts.curriculum_stage]);
            const T stress_retention_error = ts.variant.trajectory_gate ? V4_STRESS_RETENTION_POSITION_ERROR[ts.curriculum_stage]
                : (ts.variant.precision_curriculum ? V2_STRESS_RETENTION_POSITION_ERROR[ts.curriculum_stage] : STRESS_RETENTION_POSITION_ERROR[ts.curriculum_stage]);
            const bool nominal_retained = episode_length_mean >= retention_length
                                       && position_error <= retention_error
                                       && return_per_step >= RETENTION_RETURN_PER_STEP[ts.curriculum_stage];
            if (ts.difficulty_ramp.active()) {
                const bool was_paused = ts.difficulty_ramp.paused;
                ts.difficulty_ramp.validate(nominal_retained &&
                    episode_length_mean >= (T)0.90 * ts.promotion_nominal_length);
                if (was_paused != ts.difficulty_ramp.paused) {
                    std::cout << "[Difficulty Ramp] "
                              << (ts.difficulty_ramp.paused ? "Paused" : "Resumed")
                              << " at step " << ts.step << " after "
                              << ts.difficulty_ramp.steps << " active steps\n";
                }
            }
            const bool retained = nominal_retained && stress_episode_length_mean >= stress_retention_length
                                  && stress_position_error <= stress_retention_error
                                  && stress_return_per_step >= STRESS_RETENTION_RETURN_PER_STEP[ts.curriculum_stage];
            ts.consecutive_failures = retained ? 0 : ts.consecutive_failures + 1;
            rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/consecutive_failures", ts.consecutive_failures);
            const TI required_failures = ts.variant.stable_gate ? (TI)2 : REQUIRED_CONSECUTIVE_FAILURES;
            if (ts.consecutive_failures >= required_failures) {
                const TI old_stage = ts.curriculum_stage;
                ts.curriculum_stage--;
                ts.difficulty_ramp.finish();
                ts.consecutive_passes = 0;
                ts.consecutive_failures = 0;
                ts.last_transition_step = ts.step;
                ts.transitions.push_back({ts.step, old_stage, ts.curriculum_stage, episode_length_mean, position_error, return_per_step, stress_episode_length_mean, stress_position_error, stress_return_per_step, "rollback"});
                apply_stage(ts);
                std::cout << "Curriculum rollback " << old_stage << " -> " << ts.curriculum_stage
                          << " at step " << ts.step << " (length " << episode_length_mean
                          << ", position error " << position_error << ", return/step " << return_per_step
                          << ", stress length " << stress_episode_length_mean
                          << ", stress error " << stress_position_error << ")" << std::endl;
                return;
            }
        }

        if (ts.curriculum_stage >= MAX_STAGE) {
            return;
        }

        const bool dwell_satisfied = !ts.difficulty_ramp.active()
                                  && ts.step - ts.last_transition_step >= MIN_STAGE_DWELL;
        const T promotion_length = ts.variant.trajectory_gate ? V4_LENGTH_THRESHOLDS[ts.curriculum_stage]
            : (ts.variant.precision_curriculum ? V2_LENGTH_THRESHOLDS[ts.curriculum_stage] : LENGTH_THRESHOLDS[ts.curriculum_stage]);
        const T promotion_error = ts.variant.trajectory_gate ? V4_POSITION_ERROR_THRESHOLDS[ts.curriculum_stage]
            : (ts.variant.precision_curriculum ? V2_POSITION_ERROR_THRESHOLDS[ts.curriculum_stage] : POSITION_ERROR_THRESHOLDS[ts.curriculum_stage]);
        const T stress_promotion_length = ts.variant.trajectory_gate ? V4_STRESS_LENGTH_THRESHOLDS[ts.curriculum_stage]
            : (ts.variant.precision_curriculum ? V2_STRESS_LENGTH_THRESHOLDS[ts.curriculum_stage] : STRESS_LENGTH_THRESHOLDS[ts.curriculum_stage]);
        const T stress_promotion_error = ts.variant.trajectory_gate ? V4_STRESS_POSITION_ERROR_THRESHOLDS[ts.curriculum_stage]
            : (ts.variant.precision_curriculum ? V2_STRESS_POSITION_ERROR_THRESHOLDS[ts.curriculum_stage] : STRESS_POSITION_ERROR_THRESHOLDS[ts.curriculum_stage]);
        const bool performance_satisfied = episode_length_mean >= promotion_length
                                           && position_error <= promotion_error
                                           && return_per_step >= RETURN_PER_STEP_THRESHOLDS[ts.curriculum_stage]
                                           && stress_episode_length_mean >= stress_promotion_length
                                           && stress_position_error <= stress_promotion_error
                                           && stress_return_per_step >= STRESS_RETURN_PER_STEP_THRESHOLDS[ts.curriculum_stage];
        ts.consecutive_passes = (dwell_satisfied && performance_satisfied) ? ts.consecutive_passes + 1 : 0;
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/consecutive_passes", ts.consecutive_passes);

        const TI required_passes = ts.variant.stable_gate
            ? (TI)3
            : (ts.variant.trajectory_gate ? (TI)2 : REQUIRED_CONSECUTIVE_PASSES);
        if (ts.consecutive_passes >= required_passes) {
            const TI old_stage = ts.curriculum_stage;
            ts.curriculum_stage++;
            if (ts.variant.ramp_difficulty) {
                ts.promotion_nominal_length = episode_length_mean;
                ts.difficulty_ramp.start();
            }
            ts.consecutive_passes = 0;
            ts.consecutive_failures = 0;
            ts.last_transition_step = ts.step;
            ts.transitions.push_back({ts.step, old_stage, ts.curriculum_stage, episode_length_mean, position_error, return_per_step, stress_episode_length_mean, stress_position_error, stress_return_per_step, "promotion"});
            apply_stage(ts);
            std::cout << "Curriculum transition " << old_stage << " -> " << ts.curriculum_stage
                      << " at step " << ts.step << " (episode length " << episode_length_mean
                      << ", mean position error " << position_error << ", return/step " << return_per_step
                      << ", stress length " << stress_episode_length_mean
                      << ", stress error " << stress_position_error << ")" << std::endl;
        }
    }

    template <typename CONFIG>
    void step(TrainingState<CONFIG>& ts) {
        constexpr std::size_t RECENT_REPLAY_WINDOW = 300000;
        ts.replay_sample_minimum = ts.variant.recent_replay && ts.step > RECENT_REPLAY_WINDOW
            ? static_cast<std::size_t>(ts.step - RECENT_REPLAY_WINDOW)
            : 0;
        ts.replay_recent_probability = static_cast<double>(ts.variant.recent_replay_probability);
        if (ts.step % 10000 == 0) {
            std::cout << "Step: " << ts.step << ", adaptive stage: " << ts.curriculum_stage << std::endl;
        }
        rlt::set_step(ts.device, ts.device.logger, ts.step);
        update_precision_schedule(ts);
#ifndef LEARNING_TO_FLY_ACTOR_COMBINED
        learning_to_fly::steps::checkpoint<CONFIG>(ts);
#endif
        adaptive_validation_and_gate(ts);
        randomize_dynamics_on_episode_reset(ts);
        ts.difficulty_ramp.advance();
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
        learning_to_fly::step_recurrent(ts);
#else
        rlt::rl::algorithms::td3::loop::step(ts);
#endif
        learning_to_fly::steps::trajectory_collection<CONFIG>(ts);
    }

    template <typename CONFIG>
    void save_results(TrainingState<CONFIG>& ts, double elapsed_seconds) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;

        std::ofstream transitions(std::string("curriculum_transitions_") + ts.run_name + ".csv");
        transitions << "step,from_stage,to_stage,episode_length_mean,mean_position_error,return_per_step,stress_episode_length_mean,stress_mean_position_error,stress_return_per_step,reason\n";
        for (const auto& transition : ts.transitions) {
            transitions << transition.step << ',' << transition.from_stage << ',' << transition.to_stage << ','
                        << transition.episode_length_mean << ',' << transition.mean_position_error << ','
                        << transition.return_per_step << ',' << transition.stress_episode_length_mean << ','
                        << transition.stress_mean_position_error << ',' << transition.stress_return_per_step << ','
                        << transition.reason << '\n';
        }

        std::ofstream summary(std::string("run_summary_") + ts.run_name + ".csv");
        summary << "run_name,elapsed_seconds,final_stage,transition_count\n";
        summary << ts.run_name << ',' << std::setprecision(10) << elapsed_seconds << ','
                << ts.curriculum_stage << ',' << ts.transitions.size() << '\n';

        learning_to_fly::helpers::save_learning_curves(ts);
    }

    template <typename CONFIG>
    void destroy(TrainingState<CONFIG>& ts) {
        rlt::destroy(ts.device, ts.stress_task);
        rlt::free(ts.device, ts.stress_validation_actor_buffers);
        learning_to_fly::destroy<CONFIG>(ts);
    }

    inline int run_adaptive_curriculum(const std::string& variant_name,
                                       typename FinalConfig::TI seed,
                                       typename FinalConfig::TI max_steps = 0) {
        using CONFIG = FinalConfig;
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;

        Variant<T> variant{};
        if (!resolve_variant(variant_name, variant)) {
            std::cerr << "Unknown adaptive curriculum variant: " << variant_name
                      << " (expected: v8, v7, v6, v4, v5, v2, v3, force-only, mass-only, force-mass-fixed)\n";
            return 2;
        }

        const TI total_steps = (max_steps > 0 && max_steps <= CONFIG::STEP_LIMIT) ? max_steps : CONFIG::STEP_LIMIT;
        auto ts = std::make_unique<TrainingState<CONFIG>>();
        const auto start = std::chrono::high_resolution_clock::now();
        init(*ts, variant, seed);
        apply_stage(*ts);
        for (TI step_i = 0; step_i < total_steps; step_i++) {
            step(*ts);
        }
        const auto end = std::chrono::high_resolution_clock::now();
        const double elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
        save_results(*ts, elapsed_seconds);
        destroy(*ts);
        std::cout << "Training took: " << elapsed_seconds << "s" << std::endl;
        return 0;
    }

} // namespace learning_to_fly::steps::adaptive
