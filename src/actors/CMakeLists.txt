set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/src)

if(NOT MSVC)
    add_library(learning_to_fly_ieee_fp INTERFACE)
    target_compile_options(learning_to_fly_ieee_fp INTERFACE -fno-fast-math)
endif()

function(add_rnn_target TARGET_NAME SOURCE_FILE)
    cmake_parse_arguments(ARG "" "" "DEFS;LIBS" ${ARGN})
    add_executable(${TARGET_NAME} ${SOURCE_FILE})
    target_compile_features(${TARGET_NAME} PRIVATE cxx_std_17)
    target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    if(ARG_LIBS)
        target_link_libraries(${TARGET_NAME} PRIVATE ${ARG_LIBS})
    endif()
    if(NOT MSVC)
        target_link_libraries(${TARGET_NAME} PRIVATE learning_to_fly_ieee_fp)
    endif()
    if(ARG_DEFS)
        target_compile_definitions(${TARGET_NAME} PRIVATE ${ARG_DEFS})
    endif()
endfunction()

# Baseline MLP & Matched-Parameter MLP
add_rnn_target(training_mlp recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_MLP)
add_rnn_target(training_mlp_matched recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_MATCHED_MLP)
add_rnn_target(test_matched_mlp_actor tests/test_matched_mlp_actor.cpp)
add_rnn_target(test_original_mlp_checkpoint tests/test_original_mlp_checkpoint.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_MLP)

# 18-Input Recurrent Variants (RNN / LSTM / GRU)
foreach(actor IN ITEMS rnn lstm gru)
    string(TOUPPER ${actor} actor_define)
    add_rnn_target(training_${actor} recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_${actor_define})
endforeach()
add_rnn_target(test_gated_actor tests/test_gated_actor.cpp)

# 22-Input GRU with Action History + Burn-In + Adam
add_rnn_target(training_gru_history recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_GRU_HISTORY)
add_rnn_target(test_action_history tests/test_action_history.cpp LIBS rl_tools learning_to_fly)

add_rnn_target(training_gru_adam recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_GRU_HISTORY LEARNING_TO_FLY_ACTOR_GRU_ADAM)
add_rnn_target(test_actor_adam tests/test_actor_adam.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_GRU_HISTORY LEARNING_TO_FLY_ACTOR_GRU_ADAM)

# 146-Input Full-Observation GRU (h26) & LR Decay
set(GRU_FULL_DEFS LEARNING_TO_FLY_ACTOR_GRU_HISTORY LEARNING_TO_FLY_ACTOR_GRU_ADAM LEARNING_TO_FLY_ACTOR_GRU_FULL)
add_rnn_target(training_gru_full recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS ${GRU_FULL_DEFS})
add_rnn_target(test_full_observation tests/test_full_observation.cpp LIBS rl_tools learning_to_fly DEFS ${GRU_FULL_DEFS})

set(GRU_DECAY_DEFS ${GRU_FULL_DEFS} LEARNING_TO_FLY_ACTOR_GRU_SECOND_CURRICULUM_LR)
add_rnn_target(training_gru_h26_decay recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS ${GRU_DECAY_DEFS})
add_rnn_target(test_gru_h26_decay tests/test_gru_h26_decay.cpp LIBS rl_tools learning_to_fly DEFS ${GRU_DECAY_DEFS})

# Final combined experiment: adaptive curriculum + GRU h26 + trajectory preview.
add_rnn_target(training_combined combined_training.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_COMBINED)
add_rnn_target(training_combined_rnn combined_training.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_COMBINED LEARNING_TO_FLY_ACTOR_COMBINED_RNN)
add_rnn_target(training_combined_rnn_no_preview combined_training.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_COMBINED LEARNING_TO_FLY_ACTOR_COMBINED_RNN LEARNING_TO_FLY_MASK_TRAJECTORY_PREVIEW)
add_rnn_target(training_combined_mlp combined_training.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_COMBINED LEARNING_TO_FLY_ACTOR_COMBINED_MLP)
add_rnn_target(training_combined_lstm combined_training.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_COMBINED LEARNING_TO_FLY_ACTOR_COMBINED_LSTM)
add_rnn_target(test_combined_configuration tests/test_combined_configuration.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_COMBINED)

# 146-Input Parameter-Matched Vanilla RNN (h64) & LSTM (h21)
foreach(cell IN ITEMS rnn lstm)
    string(TOUPPER ${cell} cell_define)
    add_rnn_target(training_${cell}_full recurrent_main.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_${cell_define}_FULL)
    add_rnn_target(test_${cell}_recurrent_full tests/test_recurrent_full.cpp LIBS rl_tools learning_to_fly DEFS LEARNING_TO_FLY_ACTOR_${cell_define}_FULL)
endforeach()
