#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
    };

    template <typename T>
    inline bool resolve_variant(const std::string& name, Variant<T>& out) {
        if (name == "v5") {
            out = {"v5", "_adaptive_v5", "Adaptive curriculum v5: baseline-level precision constraints",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 1, 1, 2, 2}};
            return true;
        }
        if (name == "force-only") {
            out = {"force-only", "_adaptive_v5_force_only", "Adaptive curriculum v5 ablation: force only, fixed reward",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.0, (T)1.0, (T)1.0},
                   {0, 0, 0, 0, 0}};
            return true;
        }
        if (name == "mass-only") {
            out = {"mass-only", "_adaptive_v5_mass_only", "Adaptive curriculum v5 ablation: mass only, fixed reward",
                   {(T)1.0, (T)1.0, (T)1.0, (T)1.0, (T)1.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}};
            return true;
        }
        if (name == "force-mass-fixed") {
            out = {"force-mass-fixed", "_adaptive_v5_force_mass_fixed_reward", "Adaptive curriculum v5 ablation: force plus mass, fixed reward",
                   {(T)1.0, (T)1.5, (T)1.5, (T)2.0, (T)3.0},
                   {(T)1.0, (T)1.0, (T)1.05, (T)1.10, (T)1.20},
                   {0, 0, 0, 0, 0}};
            return true;
        }
        return false;
    }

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
        TI reward_stage = 0;
        TI consecutive_passes = 0;
        TI consecutive_failures = 0;
        TI last_transition_step = 0;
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
    void apply_stage(TrainingState<CONFIG>& ts) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;

        const TI stage = ts.curriculum_stage;
        for (auto& env : ts.off_policy_runner.envs) {
            env.parameters.disturbances.random_force.std = ts.base_force_std * ts.variant.wind_factors[stage];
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
    }

    template <typename CONFIG>
    void randomize_mass_on_episode_reset(TrainingState<CONFIG>& ts) {
        using T = typename CONFIG::T;
        using TI = typename CONFIG::TI;
        typename CONFIG::DEVICE::SPEC::RANDOM random_device;
        for (TI env_i = 0; env_i < CONFIG::N_ENVIRONMENTS; env_i++) {
            if (rlt::get(ts.off_policy_runner.truncated, 0, env_i)) {
                const T factor = rlt::random::uniform_real_distribution(
                    random_device,
                    (T)1.0,
                    ts.variant.mass_max_factors[ts.curriculum_stage],
                    ts.rng_curriculum
                );
                ts.off_policy_runner.envs[env_i].parameters.dynamics.mass = ts.nominal_mass * factor;
                rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/episode_mass_factor", factor, 1000);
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

        if (ts.step % VALIDATION_INTERVAL != 0) {
            return;
        }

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

        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/gate_episode_length", episode_length_mean);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/gate_mean_position_error", position_error);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/gate_return_per_step", return_per_step);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stress_episode_length", stress_episode_length_mean);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stress_mean_position_error", stress_position_error);
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/stress_return_per_step", stress_return_per_step);

        if (ts.curriculum_stage > 0 && ts.step - ts.last_transition_step >= ROLLBACK_GRACE) {
            const bool retained = episode_length_mean >= RETENTION_LENGTH[ts.curriculum_stage]
                                  && position_error <= RETENTION_POSITION_ERROR[ts.curriculum_stage]
                                  && return_per_step >= RETENTION_RETURN_PER_STEP[ts.curriculum_stage]
                                  && stress_episode_length_mean >= STRESS_RETENTION_LENGTH[ts.curriculum_stage]
                                  && stress_position_error <= STRESS_RETENTION_POSITION_ERROR[ts.curriculum_stage]
                                  && stress_return_per_step >= STRESS_RETENTION_RETURN_PER_STEP[ts.curriculum_stage];
            ts.consecutive_failures = retained ? 0 : ts.consecutive_failures + 1;
            rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/consecutive_failures", ts.consecutive_failures);
            if (ts.consecutive_failures >= REQUIRED_CONSECUTIVE_FAILURES) {
                const TI old_stage = ts.curriculum_stage;
                ts.curriculum_stage--;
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

        const bool dwell_satisfied = ts.step - ts.last_transition_step >= MIN_STAGE_DWELL;
        const bool performance_satisfied = episode_length_mean >= LENGTH_THRESHOLDS[ts.curriculum_stage]
                                           && position_error <= POSITION_ERROR_THRESHOLDS[ts.curriculum_stage]
                                           && return_per_step >= RETURN_PER_STEP_THRESHOLDS[ts.curriculum_stage]
                                           && stress_episode_length_mean >= STRESS_LENGTH_THRESHOLDS[ts.curriculum_stage]
                                           && stress_position_error <= STRESS_POSITION_ERROR_THRESHOLDS[ts.curriculum_stage]
                                           && stress_return_per_step >= STRESS_RETURN_PER_STEP_THRESHOLDS[ts.curriculum_stage];
        ts.consecutive_passes = (dwell_satisfied && performance_satisfied) ? ts.consecutive_passes + 1 : 0;
        rlt::add_scalar(ts.device, ts.device.logger, "adaptive_curriculum/consecutive_passes", ts.consecutive_passes);

        if (ts.consecutive_passes >= REQUIRED_CONSECUTIVE_PASSES) {
            const TI old_stage = ts.curriculum_stage;
            ts.curriculum_stage++;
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
        if (ts.step % 10000 == 0) {
            std::cout << "Step: " << ts.step << ", adaptive stage: " << ts.curriculum_stage << std::endl;
        }
        rlt::set_step(ts.device, ts.device.logger, ts.step);
        learning_to_fly::steps::checkpoint<CONFIG>(ts);
        adaptive_validation_and_gate(ts);
        randomize_mass_on_episode_reset(ts);
        rlt::rl::algorithms::td3::loop::step(ts);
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

#if defined(RL_TOOLS_ENABLE_HDF5) && !defined(RL_TOOLS_DISABLE_HDF5)
        auto data_file = HighFive::File(std::string("learning_curves_") + ts.run_name + ".h5", HighFive::File::Overwrite);
        std::vector<TI> steps;
        std::vector<T> returns_mean, returns_std, episode_length_mean, episode_length_std;
        for (TI eval_i = 0; eval_i < TrainingState<CONFIG>::N_EVALUATIONS; eval_i++) {
            steps.push_back(eval_i * CONFIG::EVALUATION_INTERVAL);
            returns_mean.push_back(ts.evaluation_results[eval_i].returns_mean);
            returns_std.push_back(ts.evaluation_results[eval_i].returns_std);
            episode_length_mean.push_back(ts.evaluation_results[eval_i].episode_length_mean);
            episode_length_std.push_back(ts.evaluation_results[eval_i].episode_length_std);
        }
        data_file.createDataSet("step", steps);
        data_file.createDataSet("returns_mean", returns_mean);
        data_file.createDataSet("returns_std", returns_std);
        data_file.createDataSet("episode_length_mean", episode_length_mean);
        data_file.createDataSet("episode_length_std", episode_length_std);
#endif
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
                      << " (expected: v5, force-only, mass-only, force-mass-fixed)\n";
            return 2;
        }

        const TI total_steps = (max_steps > 0 && max_steps <= CONFIG::STEP_LIMIT) ? max_steps : CONFIG::STEP_LIMIT;
        TrainingState<CONFIG> ts;
        const auto start = std::chrono::high_resolution_clock::now();
        init(ts, variant, seed);
        apply_stage(ts);
        for (TI step_i = 0; step_i < total_steps; step_i++) {
            step(ts);
        }
        const auto end = std::chrono::high_resolution_clock::now();
        const double elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
        save_results(ts, elapsed_seconds);
        destroy(ts);
        std::cout << "Training took: " << elapsed_seconds << "s" << std::endl;
        return 0;
    }

} // namespace learning_to_fly::steps::adaptive
