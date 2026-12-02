#if defined(LEARNING_TO_FLY_ACTOR_COMBINED)
#if defined(LEARNING_TO_FLY_ACTOR_COMBINED_MLP)
        struct RecurrentActor : rnn::GatedActor<false, CONFIG::ENVIRONMENT::OBSERVATION_DIM, 90, 4, true, true> {
            static constexpr const char* name = "mlp-adaptive-trajectory";
            static constexpr const char* architecture = "MLP-h90";
            static constexpr const char* run_tag = "_mlp";
        };
#elif defined(LEARNING_TO_FLY_ACTOR_COMBINED_RNN)
        struct RecurrentActor : rnn::GatedActor<false, CONFIG::ENVIRONMENT::OBSERVATION_DIM, 64, 4, true> {
#ifdef LEARNING_TO_FLY_MASK_TRAJECTORY_PREVIEW
            static constexpr const char* name = "rnn-adaptive-masked-preview";
            static constexpr const char* architecture = "RNN-h64 (masked preview)";
            static constexpr const char* run_tag = "_rnn_no_preview";
#else
            static constexpr const char* name = "rnn-adaptive-trajectory";
            static constexpr const char* architecture = "RNN-h64";
            static constexpr const char* run_tag = "_rnn";
#endif
        };
#elif defined(LEARNING_TO_FLY_ACTOR_COMBINED_LSTM)
        struct RecurrentActor : rnn::GatedActor<true, CONFIG::ENVIRONMENT::OBSERVATION_DIM, 20> {
            static constexpr const char* name = "lstm-adaptive-trajectory";
            static constexpr const char* architecture = "LSTM-h20";
            static constexpr const char* run_tag = "_lstm";
        };
#else
        struct RecurrentActor : rnn::GatedActor<false, CONFIG::ENVIRONMENT::OBSERVATION_DIM, 26> {
            static constexpr const char* name = "gru-adaptive-trajectory";
            static constexpr const char* architecture = "GRU-h26";
            static constexpr const char* run_tag = "";
        };
#endif
#elif defined(LEARNING_TO_FLY_ACTOR_RNN_FULL)
        using RecurrentActor = rnn::GatedActor<false, 146, 64, 4, true>;
        static_assert(RecurrentActor::parameter_count == 13764);
#elif defined(LEARNING_TO_FLY_ACTOR_LSTM_FULL)
        using RecurrentActor = rnn::GatedActor<true, 146, 21>;
        static_assert(RecurrentActor::parameter_count == 14200);
#elif defined(LEARNING_TO_FLY_ACTOR_FULL_OBSERVATION)
        using RecurrentActor = rnn::GatedActor<false, 146, 26>;
        static_assert(RecurrentActor::parameter_count == 13602);
#elif defined(LEARNING_TO_FLY_ACTOR_SEQUENCE)
        using RecurrentActor = rnn::GatedActor<false, 22>;
#elif defined(LEARNING_TO_FLY_ACTOR_LSTM)
        using RecurrentActor = rnn::GatedActor<true>;
#elif defined(LEARNING_TO_FLY_ACTOR_GRU)
        using RecurrentActor = rnn::GatedActor<false>;
#else
        using RecurrentActor = rnn::RNNActor<>;
#endif
#ifdef LEARNING_TO_FLY_ACTOR_MATCHED_MLP
        using ExperimentActor = rnn::MatchedMLPActor;
#else
        using ExperimentActor = RecurrentActor;
#endif
        ExperimentActor rnn_actor;
        ExperimentActor rnn_actor_target;
#ifdef LEARNING_TO_FLY_ACTOR_SEQUENCE_ADAM
        rnn::ActorAdam<ExperimentActor, typename CONFIG::OPTIMIZER::PARAMETERS> history_adam;
#endif
