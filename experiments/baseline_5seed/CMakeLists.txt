cmake_minimum_required(VERSION 3.16)
project(learning_to_fly_baseline_5seed)

set(CMAKE_CXX_STANDARD 17)

if(NOT TARGET rl_tools)
    find_package(HDF5)
    if(HDF5_FOUND)
        set(RL_TOOLS_ENABLE_HDF5 ON)
    endif()
    set(HIGHFIVE_USE_BOOST OFF CACHE BOOL "" FORCE)
    if(APPLE)
        find_package(Protobuf CONFIG)
    else()
        find_package(Protobuf)
    endif()
    if(Protobuf_FOUND)
        set(RL_TOOLS_ENABLE_TENSORBOARD ON)
    endif()
    set(RL_TOOLS_ENABLE_JSON OFF)
    set(RL_TOOLS_ENABLE_BOOST_BEAST OFF)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../external/rl_tools ${CMAKE_CURRENT_BINARY_DIR}/rl_tools EXCLUDE_FROM_ALL)
endif()

if(NOT TARGET learning_to_fly_experiment)
    add_library(learning_to_fly_experiment INTERFACE)
    target_include_directories(
        learning_to_fly_experiment
        INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src
    )
endif()

add_executable(baseline_5seed_training baseline_training.cpp)
target_link_libraries(baseline_5seed_training PRIVATE rl_tools learning_to_fly_experiment)
