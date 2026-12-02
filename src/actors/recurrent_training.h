#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

#include "rnn_td3_actor_update.h"
#include "rnn_td3_critic_update.h"
#include "rnn_environment_step.h"
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE
#include "action_history_update.h"
#endif
#include "actor_checkpoint.h"

namespace learning_to_fly {

    template <typename CONFIG>
    void init_recurrent(TrainingState<CONFIG>& ts, typename CONFIG::TI effective_seed) {
        ts.rnn_actor.initialize(effective_seed);
        ts.rnn_actor.reset();
        ts.rnn_actor_target = ts.rnn_actor;
        ts.rnn_actor_target.reset();
        std::cout << "[RNN] Actor initialized" << std::endl;
    }

    template <typename CONFIG>
    void step_recurrent(TrainingState<CONFIG>& ts, bool save_final_checkpoint = false) {
        using TI = typename CONFIG::TI;

        rlt::set_step(ts.device, ts.device.logger, ts.step);

        // Save RNN weights every 10000 steps and at completion.
        if (ts.step % 10000 == 0 ||
            save_final_checkpoint || ts.step + 1 >= CONFIG::STEP_LIMIT) {

#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
            constexpr const char* checkpoint_prefix = decltype(ts.rnn_actor)::run_tag[0] == '\0'
                ? "/gru_actor_step_" : "/actor_step_";
            std::string filename =
                std::string("checkpoints/") + ts.run_name + checkpoint_prefix +
                std::to_string(ts.step) + ".txt";
#else
            std::string filename =
                std::string("checkpoints/") + decltype(ts.rnn_actor)::name + "/actor_step_" +
                std::to_string(ts.step) + ".txt";
#endif

            bool saved = rnn::save_actor(ts.rnn_actor, filename);
            const auto target_filename = std::filesystem::path(filename).parent_path() /
                ("target_step_" + std::to_string(ts.step) + ".txt");
            saved = rnn::save_actor(ts.rnn_actor_target, target_filename) && saved;

            if (saved) {
                std::cout << "[RNN] Weights saved at step " << ts.step << std::endl;
            }
        }

#ifdef LEARNING_TO_FLY_ACTOR_SECOND_CURRICULUM_LR
        steps::curriculum_with_actor_decay(ts);
#else
        steps::curriculum(ts);
#endif

        // 1. Environment interaction using RNN
        rnn::rnn_environment_step(ts, ts.rnn_actor);

        // Training episode statistics (exploration noise ON).
        {
            constexpr std::size_t EPISODE_WINDOW = 100;
            constexpr std::size_t CAPACITY =
                decltype(ts.off_policy_runner)::REPLAY_BUFFER_SPEC::CAPACITY;

            static double episode_return = 0.0;
            static std::size_t episode_length = 0;
            static std::size_t episode_count = 0;
            static std::array<double, EPISODE_WINDOW> recent_returns{};
            static std::array<double, EPISODE_WINDOW> recent_lengths{};
            static std::size_t recent_count = 0;
            static std::size_t recent_next = 0;
            static std::size_t last_report_step = 0;

            const auto& rb = ts.off_policy_runner.replay_buffers[0];
            if (rb.position != 0 || rb.full) {
                const std::size_t latest =
                    (static_cast<std::size_t>(rb.position) + CAPACITY - 1) % CAPACITY;
                const double reward = static_cast<double>(rlt::get(rb.rewards, latest, 0));
                const bool terminated = static_cast<bool>(rlt::get(rb.terminated, latest, 0));
                const bool truncated = static_cast<bool>(rlt::get(rb.truncated, latest, 0));

                episode_return += reward;
                ++episode_length;

                if (terminated || truncated) {
                    ++episode_count;
                    recent_returns[recent_next] = episode_return;
                    recent_lengths[recent_next] = static_cast<double>(episode_length);
                    recent_next = (recent_next + 1) % EPISODE_WINDOW;
                    if (recent_count < EPISODE_WINDOW) ++recent_count;

#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
                    const std::filesystem::path csv_path =
                        std::string("checkpoints/") + ts.run_name + "/training_episodes.csv";
#else
                    const std::filesystem::path csv_path =
                        std::string("checkpoints/") + decltype(ts.rnn_actor)::name + "/training_episodes.csv";
#endif
                    std::error_code dir_error;
                    std::filesystem::create_directories(csv_path.parent_path(), dir_error);
                    if (!dir_error) {
                        const bool write_header = !std::filesystem::exists(csv_path);
                        std::ofstream csv(csv_path, std::ios::app);
                        if (csv) {
                            if (write_header) {
                                csv << "step,episode,return,length,terminated,truncated\n";
                            }
                            csv << ts.step << ',' << episode_count << ','
                                << std::setprecision(10) << episode_return << ','
                                << episode_length << ',' << terminated << ','
                                << truncated << '\n';
                        }
                    }

                    episode_return = 0.0;
                    episode_length = 0;
                }
            }

            if (ts.step > 0 && ts.step % 10000 == 0 && last_report_step != ts.step) {
                last_report_step = ts.step;
                if (recent_count == 0) {
                    std::cout << "[RNN Train] No completed episodes yet" << std::endl;
                } else {
                    double sum_returns = 0.0;
                    double sum_lengths = 0.0;
                    for (std::size_t i = 0; i < recent_count; ++i) {
                        sum_returns += recent_returns[i];
                        sum_lengths += recent_lengths[i];
                    }
                    std::cout << "[RNN Train] Step " << ts.step
                              << " | Episodes " << episode_count
                              << " | Recent " << recent_count
                              << " | Mean Return " << sum_returns / recent_count
                              << " | Mean Length " << sum_lengths / recent_count
                              << " (exploration ON)" << std::endl;
                }
            }
        }

        // 2. Train the original MLP Critics
        if (ts.step > CONFIG::N_WARMUP_STEPS_CRITIC &&
            ts.step % CONFIG::TD3_PARAMETERS::CRITIC_TRAINING_INTERVAL == 0) {
#ifndef LEARNING_TO_FLY_ACTOR_SEQUENCE
            constexpr std::size_t sequence_length = 8;
            constexpr auto capacity = CONFIG::OFF_POLICY_RUNNER_SPEC::REPLAY_BUFFER_CAPACITY;
            using RNN = decltype(ts.rnn_actor_target);
            using Sequence = std::array<typename RNN::Input, sequence_length>;
            constexpr auto batch_size = CONFIG::TD3_PARAMETERS::CRITIC_BATCH_SIZE;
            std::array<Sequence, batch_size> current_sequences;
            std::array<Sequence, batch_size> next_sequences;
#endif
            for (TI critic_i = 0; critic_i < 2; ++critic_i) {
                auto& buffers = ts.critic_training_buffers;
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE
                if (!rnn::gather_history_critic(ts)) continue;
#else
                if (!rnn::gather_aligned_sequence_batch<sequence_length, capacity>(
                        ts.device, ts.off_policy_runner.replay_buffers[0],
                        ts.critic_batch, current_sequences, next_sequences, ts.rng)) {
                    continue;
                }

                auto& target = ts.rnn_actor_target;
                for (TI row = 0; row < batch_size; ++row) {
                    const auto action = rnn::forward_sequence(target, next_sequences[row]);
                    for (TI j = 0; j < CONFIG::ENVIRONMENT::ACTION_DIM; ++j) {
                        rlt::set(buffers.next_actions, row, j, action[j]);
                    }
                }
#endif
                rlt::target_action_noise(
                    ts.device, ts.actor_critic, buffers.target_next_action_noise, ts.rng
                );
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
                auto& priority = ts.critic_replay_priority;
                const bool use_priority = priority.mode != rnn::ReplayPriority::uniform;
                const bool update_td = priority.mode == rnn::ReplayPriority::td_error;
#endif
                rnn::train_critic_with_rnn_targets(
                    ts.device, ts.actor_critic,
                    critic_i == 0 ? ts.actor_critic.critic_1 : ts.actor_critic.critic_2,
                    ts.critic_batch, ts.critic_optimizers[critic_i],
                    ts.critic_buffers[critic_i], buffers
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
                    , use_priority ? ts.critic_replay_weights.data() : nullptr,
                    update_td ? ts.critic_td_errors.data() : nullptr
#endif
                );
#ifdef LEARNING_TO_FLY_ACTOR_COMBINED
                if (update_td) {
                    for (std::size_t first = 0; first < ts.critic_td_errors.size();) {
                        const auto end = ts.critic_window_ends[first];
                        std::size_t row = first;
                        float sum = 0.0f;
                        do {
                            sum += ts.critic_td_errors[row++];
                        } while (row < ts.critic_td_errors.size() && ts.critic_window_ends[row] == end);
                        priority.scores[end] = std::clamp(std::sqrt(0.01f + sum / (row - first)), 0.1f, 10.0f);
                        first = row;
                    }
                }
#endif
            }
        }

        // 3. Train the RNN Actor
        if (ts.step > CONFIG::N_WARMUP_STEPS_ACTOR &&
            ts.step % CONFIG::TD3_PARAMETERS::ACTOR_TRAINING_INTERVAL == 0) {
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE
            const bool updated = rnn::train_history_actor(ts, 0.0001f);
#else
            const bool updated = rnn::train_rnn_actor_td3<8>(ts, ts.rnn_actor, 0.0001f);
#endif
            static unsigned long long rnn_update_count = 0;
            if (updated) {
                ++rnn_update_count;
                if (rnn_update_count == 1 || rnn_update_count % 1000 == 0) {
                    std::cout << "[RNN] Update count: " << rnn_update_count
                              << " at step " << ts.step << std::endl;
                }
            }
        }

        // 4. Update Critic target networks
        if (ts.step > CONFIG::N_WARMUP_STEPS_CRITIC &&
            ts.step % CONFIG::TD3_PARAMETERS::CRITIC_TARGET_UPDATE_INTERVAL == 0) {
            rlt::update_critic_targets(ts.device, ts.actor_critic);
        }

        // 5. Soft-update the TARGET RNN Actor
        if (ts.step > CONFIG::N_WARMUP_STEPS_ACTOR &&
            ts.step % CONFIG::TD3_PARAMETERS::ACTOR_TARGET_UPDATE_INTERVAL == 0) {
            rnn::update_target(ts.rnn_actor_target, ts.rnn_actor,
                               CONFIG::TD3_PARAMETERS::ACTOR_POLYAK);
        }

        // 6. Advance training without invoking standard MLP loop::step
        ++ts.step;
        ts.finished = ts.step >= CONFIG::STEP_LIMIT;
    }

} // namespace learning_to_fly
