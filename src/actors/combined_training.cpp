#include "training.h"
#include "steps/adaptive_curriculum.h"

#include <charconv>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

namespace {
using ABLATION_SPEC = learning_to_fly::config::CombinedAblationSpec<2, 50>;
using CONFIG = learning_to_fly::config::Config<ABLATION_SPEC>;
using TI = typename CONFIG::TI;

void usage(const char* executable) {
    std::cerr << "Usage: " << executable
              << " [--variant v11|v10|v10-fixed|v10-td|v10-recovery|v9|v8|v7|v6|v4|v5|v2|v3|force-only|mass-only|force-mass-fixed]"
              << " [--seed N] [--steps N] [--evaluate CHECKPOINT] [--rollout CSV --condition nominal|stress]\n";
}

template <typename INTEGER>
bool parse_integer(std::string_view value, INTEGER& destination) {
    const auto* end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, destination);
    return result.ec == std::errc{} && result.ptr == end;
}
} // namespace

int main(int argc, char** argv) {
    std::string variant_name = "v5";
    TI seed = 0;
    TI steps = CONFIG::STEP_LIMIT;
    std::string evaluation_checkpoint;
    std::string rollout_path;
    std::string rollout_condition = "stress";
    for (int argument_i = 1; argument_i < argc; ++argument_i) {
        const std::string_view option = argv[argument_i];
        if (option == "--help" || option == "-h") {
            usage(argv[0]);
            return 0;
        }
        if (argument_i + 1 >= argc) {
            usage(argv[0]);
            return 2;
        }
        const std::string_view value = argv[++argument_i];
        if (option == "--variant") {
            variant_name = std::string(value);
        } else if (option == "--evaluate") {
            evaluation_checkpoint = std::string(value);
        } else if (option == "--rollout") {
            rollout_path = std::string(value);
        } else if (option == "--condition" && (value == "nominal" || value == "stress")) {
            rollout_condition = std::string(value);
        } else if (option == "--seed") {
            if (!parse_integer(value, seed)) {
                usage(argv[0]);
                return 2;
            }
        } else if (option == "--steps") {
            if (!parse_integer(value, steps) || steps == 0 || steps > CONFIG::STEP_LIMIT) {
                usage(argv[0]);
                return 2;
            }
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!rollout_path.empty() && evaluation_checkpoint.empty()) {
        usage(argv[0]);
        return 2;
    }

    using ADAPTIVE_STATE = learning_to_fly::steps::adaptive::TrainingState<CONFIG>;
    using T = typename CONFIG::T;
    learning_to_fly::steps::adaptive::Variant<T> variant{};
    using Priority = learning_to_fly::rnn::ReplayPriority;
    auto priority = Priority::uniform;
    if (variant_name == "v10-td") priority = Priority::td_error;
    if (variant_name == "v10-recovery") priority = Priority::recovery;
    const bool fixed_difficulty = variant_name == "v10-fixed";
    const bool v10_control = fixed_difficulty || priority != Priority::uniform;
    if (!learning_to_fly::steps::adaptive::resolve_variant(v10_control ? "v10" : variant_name, variant)) {
        std::cerr << "Unknown adaptive curriculum variant: " << variant_name << '\n';
        return 2;
    }

    // TrainingState contains replay buffers and validation environments.  Keep
    // it off the Windows thread stack, especially after trajectory state is added.
    auto state = std::make_unique<ADAPTIVE_STATE>();
    using Actor = typename ADAPTIVE_STATE::ExperimentActor;
    const std::string run_suffix = (v10_control ? "_combined_" + variant_name :
        std::string(variant.run_suffix)) + Actor::run_tag;
    variant.run_suffix = run_suffix.c_str();
    variant.fixed_difficulty = fixed_difficulty;
    std::cout << "Combined training: adaptive=" << variant_name
              << ", actor=" << Actor::architecture << ", actor_parameters=" << Actor::parameter_count
              << ", trajectory_points=2, interval_ms=50"
              << ", reward=gaussian, observation_dim=" << CONFIG::ENVIRONMENT::OBSERVATION_DIM
              << ", seed=" << seed << ", steps=" << steps << '\n';

    const auto start = std::chrono::high_resolution_clock::now();
    learning_to_fly::steps::adaptive::init(*state, variant, seed);
    if (fixed_difficulty) state->curriculum_stage = 4;
    learning_to_fly::steps::adaptive::apply_stage(*state);
    if (!evaluation_checkpoint.empty()) {
        if (!learning_to_fly::rnn::load_actor(state->rnn_actor, evaluation_checkpoint)) {
            std::cerr << "Invalid or incompatible combined checkpoint: "
                      << evaluation_checkpoint << '\n';
            learning_to_fly::steps::adaptive::destroy(*state);
            return 1;
        }
        if (!rollout_path.empty()) {
            std::ofstream rollout(rollout_path);
            if (!rollout) {
                std::cerr << "Cannot open rollout CSV: " << rollout_path << '\n';
                learning_to_fly::steps::adaptive::destroy(*state);
                return 1;
            }
            rollout << "time_s,x,y,z,target_x,target_y,target_z,qw,qx,qy,qz,terminated\n";
            rollout << std::setprecision(9);
            learning_to_fly::steps::adaptive::evaluate_recurrent_policy(
                *state, rollout_condition == "stress", false, &rollout);
            rollout.flush();
            learning_to_fly::steps::adaptive::destroy(*state);
            return rollout ? 0 : 1;
        }
        const auto nominal = learning_to_fly::steps::adaptive::evaluate_recurrent_policy(*state, false, true);
        const auto stress = learning_to_fly::steps::adaptive::evaluate_recurrent_policy(*state, true, true);
        std::cout << "Combined evaluation (30 episodes per condition)\n"
                  << "  nominal: length=" << nominal.episode_length_mean
                  << ", tracking_error=" << nominal.mean_position_error
                  << ", return=" << nominal.return_mean << '\n'
                  << "  stress:  length=" << stress.episode_length_mean
                  << ", tracking_error=" << stress.mean_position_error
                  << ", return=" << stress.return_mean << '\n';
        std::cout << "  nominal recovery: successes=" << nominal.recovery_successes
                  << ", failures=" << nominal.recovery_failures << '\n'
                  << "  stress recovery: successes=" << stress.recovery_successes
                  << ", failures=" << stress.recovery_failures << '\n';
        learning_to_fly::steps::adaptive::destroy(*state);
        return 0;
    }
    state->critic_replay_priority.reset(priority, CONFIG::REPLAY_BUFFER_CAP);
    for (TI step_i = 0; step_i < steps; ++step_i) {
        learning_to_fly::steps::adaptive::step(*state);
    }
    if (priority != Priority::uniform) {
        std::cout << "Priority draws above candidate mean: " << state->critic_replay_priority.prioritized_draws
                  << ", labeled recovery events: " << state->critic_replay_priority.recovery_events << '\n';
    }
    const auto end = std::chrono::high_resolution_clock::now();
    const double elapsed = std::chrono::duration<double>(end - start).count();
    learning_to_fly::steps::adaptive::save_results(*state, elapsed);
    learning_to_fly::steps::adaptive::destroy(*state);
    std::cout << "Combined training took: " << elapsed << "s\n";
    return 0;
}
