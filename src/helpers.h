namespace learning_to_fly{
    namespace helpers{
        template <typename ABLATION_SPEC>
        std::string ablation_name(){
            std::string n = "";
            n += std::string("d") + (ABLATION_SPEC::DISTURBANCE ? "+"  : "-");
            n += std::string("o") + (ABLATION_SPEC::OBSERVATION_NOISE ? "+"  : "-");
            n += std::string("a") + (ABLATION_SPEC::ASYMMETRIC_ACTOR_CRITIC ? "+"  : "-");
            n += std::string("r") + (ABLATION_SPEC::ROTOR_DELAY ? "+"  : "-");
            n += std::string("h") + (ABLATION_SPEC::ACTION_HISTORY ? "+"  : "-");
            n += std::string("c") + (ABLATION_SPEC::ENABLE_CURRICULUM ? "+"  : "-");
            n += std::string("f") + (ABLATION_SPEC::USE_INITIAL_REWARD_FUNCTION ? "+"  : "-");
            n += std::string("w") + (ABLATION_SPEC::RECALCULATE_REWARDS ? "+"  : "-");
            n += std::string("e") + (ABLATION_SPEC::EXPLORATION_NOISE_DECAY ? "+"  : "-");
            if constexpr (ABLATION_SPEC::TRAJECTORY_TRACKING) {
                n += std::string("_t") + std::to_string(ABLATION_SPEC::NUM_TRAJECTORY_POINTS);
                if constexpr (ABLATION_SPEC::NUM_TRAJECTORY_POINTS > 0) {
                    n += std::string("_i") + std::to_string(ABLATION_SPEC::TRAJECTORY_INTERVAL_MS);
                }
                n += std::string("_rew") + std::to_string(ABLATION_SPEC::REWARD_TYPE);
            }
            return n;
        }
        template <typename ABLATION_SPEC, typename CONFIG>
        std::string run_name(typename CONFIG::TI seed) {
            std::stringstream run_name_ss;
            run_name_ss << "";
            auto now = std::chrono::system_clock::now();
            auto local_time = std::chrono::system_clock::to_time_t(now);
            std::tm *tm = std::localtime(&local_time);
            run_name_ss << "" << std::put_time(tm, "%Y_%m_%d_%H_%M_%S");
            if constexpr (CONFIG::BENCHMARK) {
                run_name_ss << "_BENCHMARK";
            }
            run_name_ss << "_" << helpers::ablation_name<ABLATION_SPEC>();
            run_name_ss << "_" << std::setw(3) << std::setfill('0') << seed;
            return run_name_ss.str();
        }

        template <typename TRAINING_STATE>
        void save_learning_curves(const TRAINING_STATE& ts) {
#if defined(RL_TOOLS_ENABLE_HDF5) && !defined(RL_TOOLS_DISABLE_HDF5)
            using CONFIG = typename TRAINING_STATE::CONFIG;
            using T = typename CONFIG::T;
            using TI = typename CONFIG::TI;
            auto data_file = HighFive::File(std::string("learning_curves_") + ts.run_name + ".h5", HighFive::File::Overwrite);
            std::vector<TI> step;
            std::vector<T> returns_mean, returns_std, episode_length_mean, episode_length_std;
            for (TI eval_i = 0; eval_i < TRAINING_STATE::N_EVALUATIONS; eval_i++) {
                step.push_back(eval_i * CONFIG::EVALUATION_INTERVAL);
                returns_mean.push_back(ts.evaluation_results[eval_i].returns_mean);
                returns_std.push_back(ts.evaluation_results[eval_i].returns_std);
                episode_length_mean.push_back(ts.evaluation_results[eval_i].episode_length_mean);
                episode_length_std.push_back(ts.evaluation_results[eval_i].episode_length_std);
            }
            data_file.createDataSet("step", step);
            data_file.createDataSet("returns_mean", returns_mean);
            data_file.createDataSet("returns_std", returns_std);
            data_file.createDataSet("episode_length_mean", episode_length_mean);
            data_file.createDataSet("episode_length_std", episode_length_std);
#else
            (void)ts;
#endif
        }
    }
}
