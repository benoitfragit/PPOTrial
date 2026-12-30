# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.19)
project(TopPPO LANGUAGES CXX)

# Example libraries also go into DLLs (environment, network and Visualiseur libraries).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (MSVC)
    add_compile_options(/Zc:__cplusplus)
endif()
# Floating point as written: GNU mode lets GCC and Clang fuse a multiply and an add into one
# FMA (-ffp-contract=fast) wherever the target has FMA, differently in each copy of a formula.
# Bit-for-bit checks (GAE, Adam, the Blue MAPPO update on the shared graph backend) then fail
# on an FMA runner only. MSVC does not contract by default; GCC and Clang must not either.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-ffp-contract=off)
endif()

option(PPO_BUILD_DESKTOP "Build every example (ECS world, FlightControl3D) for the desktop programs of PPOStudio" ON)
# Tests are opt-in for local development; CI workflows enable them explicitly.
option(PPO_BUILD_CORE_TESTS "Build dependency-free RL core tests" OFF)
option(PPO_BUILD_CHECKPOINT_TESTS "Verify existing policy checkpoints without training" OFF)
option(PPO_BUILD_FLIGHT_CONTROL "Build the native JSBSim FlightControl3D example" ${PPO_BUILD_DESKTOP})
option(PPO_BUILD_CLOUDBREAK "Build the Cloudbreak example (JSBSim 3D air-combat game under ppokit-run)" ${PPO_BUILD_DESKTOP})
# The ECS world of the 2D examples without graphics (EnTT only): the environment and network
# DLLs of BlueDefense for ppokit-run. The desktop build always has it.
option(PPO_BUILD_WORLD "Build the ECS world of the 2D examples without graphics (BlueDefense DLLs)" OFF)

if (PPO_BUILD_CORE_TESTS)
    enable_testing()
endif()

# Repository layout. Each project (Examples/<Name>/projects/<Project>) holds its settings and
# its models; the 2D world layers they share live in Examples/Shared.
add_library(PPOLayout INTERFACE)
target_compile_definitions(PPOLayout INTERFACE
    PPO_SHARED_SETTINGS="${CMAKE_SOURCE_DIR}/Examples/Shared/settings"
    PPO_AIRSPACE_PROJECTS="${CMAKE_SOURCE_DIR}/Examples/Airspace/projects"
    PPO_BLUEDEFENSE_PROJECT="${CMAKE_SOURCE_DIR}/Examples/BlueDefense/projects/BluePatrol"
    PPO_FLIGHT_T6_PROJECT="${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/T6"
    PPO_FLIGHT_PC7_PROJECT="${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/PC7")

# PPOStudio (PPOKit programs and SDK, nlohmann_json), from its release, is shared by
# every build flavour.
include(${CMAKE_SOURCE_DIR}/cmake/PPOStudio.cmake)

if (PPO_BUILD_CORE_TESTS)
    # The repository's checkpoints through the network and environment ABIs; each example
    # adds its projects (Examples/*/CMakeLists.txt) and the DLLs they need.
    add_executable(PPOKitPublishedModelsTests tests/published_models_tests.cpp)
    target_link_libraries(PPOKitPublishedModelsTests PRIVATE PPOKit::Network PPOKit::Evaluation PPOKit::Schema PPOKit::Artifacts)
    target_compile_definitions(PPOKitPublishedModelsTests PRIVATE
        PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
    # Compares two versions of the repository bit for bit (tools/regression/compare_trees.py).
    add_executable(project_trace EXCLUDE_FROM_ALL tools/regression/project_trace.cpp)
    target_link_libraries(project_trace PRIVATE PPOKit::Network PPOKit::Evaluation PPOKit::Schema PPOKit::Artifacts
        PPOKit::Training)
endif()
add_subdirectory(Framework/RL/Core Core)
add_subdirectory(Framework/RL/Runtime Runtime)

# The ECS world (EnTT) and the 2D examples on it, without graphics.
macro(ppo_add_world)
    add_subdirectory(Framework/Support/Serialization Serialization)
    add_subdirectory(Framework/Simulation/Entities Entities)
    add_subdirectory(Examples/Shared/World2D SharedWorld)
    add_subdirectory(Examples/Airspace/RL/Agents/Bindings Bindings)
    add_subdirectory(Framework/Simulation/Env Env)
    add_subdirectory(Framework/Simulation/Meta Meta)
endmacro()

# Core contracts deliberately compile independently of EnTT and graphics.
if (NOT PPO_BUILD_DESKTOP)
    if (PPO_BUILD_FLIGHT_CONTROL)
        add_subdirectory(Examples/FlightControl3D)
    endif()
    if (PPO_BUILD_CLOUDBREAK)
        add_subdirectory(Examples/Cloudbreak)
    endif()
    if (PPO_BUILD_WORLD)
        include(${CMAKE_SOURCE_DIR}/world_dependencies.cmake)
        ppo_add_world()
        # Examples/ without the desktop programs.
        add_subdirectory(Examples)
    endif()
    if (PPO_BUILD_CORE_TESTS)
        # The world's examples already define the shared regressions; this adds the others.
        add_subdirectory(Examples/BlueDefense/tests BlueDefenseCoreTests)
    endif()
    if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
        ppo_add_install_test()
    endif()
    ppokit_write_program_registry()
    return()
endif()

# The desktop build targets x64 (Visual Studio 2022).
set(CMAKE_GENERATOR_PLATFORM x64)

# The ECS world of the 2D examples (EnTT); the programs and their GUI come from PPOStudio.
include(${CMAKE_SOURCE_DIR}/world_dependencies.cmake)

ppo_add_world()
add_subdirectory(Examples)
if (PPO_BUILD_CORE_TESTS)
    # The shared contract tests also apply to the desktop build; existing world tests are skipped.
    add_subdirectory(Examples/BlueDefense/tests BlueDefenseCoreTests)
endif()
if (PPO_BUILD_FLIGHT_CONTROL)
    # Runs under ppokit-run (environment, network and Visualiseur DLLs): no desktop part.
    add_subdirectory(Examples/FlightControl3D)
endif()
if (PPO_BUILD_CLOUDBREAK)
    # Runs under ppokit-run only, like FlightControl3D.
    add_subdirectory(Examples/Cloudbreak)
endif()
if (PPO_BUILD_CHECKPOINT_TESTS)
    enable_testing()
endif()

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    ppo_add_install_test()
endif()
ppokit_write_program_registry()
