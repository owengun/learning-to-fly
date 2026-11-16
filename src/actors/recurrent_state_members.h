#if defined(LEARNING_TO_FLY_ACTOR_RNN_FULL)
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
