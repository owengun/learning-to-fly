#include <queue>
#include <vector>
#include <mutex>
#ifdef LEARNING_TO_FLY_EXPERIMENTAL_RNN
#include "../experiments/rnn/matched_mlp_actor.h"
#include "../experiments/rnn/gated_actor.h"
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
#include "../experiments/rnn/actor_adam.h"
#endif
#endif

namespace learning_to_fly {
    template <typename T_CONFIG>
    struct TrainingState : rlt::rl::algorithms::td3::loop::TrainingState<T_CONFIG> {
        using CONFIG = T_CONFIG;
        std::string run_name;
        std::queue<std::vector<typename CONFIG::ENVIRONMENT::State>> trajectories;
        std::mutex trajectories_mutex;
        std::vector<typename CONFIG::ENVIRONMENT::State> episode;
        // validation
        rlt::rl::utils::validation::Task<typename CONFIG::TASK_SPEC> task;
        typename CONFIG::ENVIRONMENT validation_envs[CONFIG::VALIDATION_N_EPISODES];
        typename CONFIG::ACTOR_TYPE::template DoubleBuffer<CONFIG::VALIDATION_N_EPISODES> validation_actor_buffers;
#ifdef LEARNING_TO_FLY_EXPERIMENTAL_RNN
#include "../experiments/rnn/recurrent_state_members.h"
#endif
    };
}
