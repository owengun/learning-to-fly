cmake_minimum_required(VERSION 3.16)
cmake_policy(SET CMP0003 NEW)

project(learning_to_fly)

set(CMAKE_CXX_STANDARD 17)
set(HIGHFIVE_USE_BOOST OFF CACHE BOOL "" FORCE)

find_package(HDF5)
if(HDF5_FOUND)
    set(RL_TOOLS_ENABLE_HDF5 ON)
endif()
if(APPLE)
    find_package(Protobuf CONFIG)
else()
    find_package(Protobuf)
endif()
if(Protobuf_FOUND)
    set(RL_TOOLS_ENABLE_TENSORBOARD ON)
endif()
set(RL_TOOLS_ENABLE_JSON ON)
set(RL_TOOLS_ENABLE_BOOST_BEAST OFF)

if(APPLE)
    set(RL_TOOLS_BACKEND_ENABLE_ACCELERATE ON)
endif()

add_library(learning_to_fly INTERFACE)
target_include_directories(learning_to_fly INTERFACE include)

add_subdirectory(external/rl_tools)

option(LEARNING_TO_FLY_ENABLE_EXPERIMENTS "Build recurrent actor variants and tests" ON)
add_subdirectory(src)

option(LEARNING_TO_FLY_IN_SECONDS_ENABLE_TESTS "Enable tests" OFF)
if(LEARNING_TO_FLY_IN_SECONDS_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()
