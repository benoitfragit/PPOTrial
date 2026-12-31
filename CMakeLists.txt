# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.24)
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

option(PPO_BUILD_DESKTOP "Build every example" ON)
option(PPO_BUILD_WORLD "Build the 2D examples (Airspace, BlueDefense) on the ECS world" ${PPO_BUILD_DESKTOP})
option(PPO_BUILD_FLIGHT_CONTROL "Build FlightControl3D (JSBSim)" ${PPO_BUILD_DESKTOP})
option(PPO_BUILD_CLOUDBREAK "Build Cloudbreak (JSBSim)" ${PPO_BUILD_DESKTOP})
# A build folder made before keeps WORLD=OFF in its cache: the whole build has every example.
if (PPO_BUILD_DESKTOP)
    set(PPO_BUILD_WORLD ON)
endif()
# Tests are opt-in for local development; CI workflows enable them explicitly.
option(PPO_BUILD_CORE_TESTS "Build the tests" OFF)
if (PPO_BUILD_CORE_TESTS)
    enable_testing()
endif()

# What cmake --install puts in install/release, and the installation that the tests use.
include(cmake/Install.cmake)
# PPOStudio (PPOKit programs and SDK, nlohmann_json), from its release, is shared by
# every build flavour.
include(cmake/PPOStudio.cmake)

if (PPO_BUILD_CORE_TESTS)
    # Where the tests find the settings and the installed projects.
    add_library(PPOLayout INTERFACE)
    target_compile_definitions(PPOLayout INTERFACE
        PPO_SHARED_SETTINGS="${PPO_TEST_TREE}/Examples/Shared/settings"
        PPO_AIRSPACE_PROJECTS="${PPO_TEST_TREE}/Examples/Airspace/projects"
        PPO_BLUEDEFENSE_PROJECT="${PPO_TEST_TREE}/Examples/BlueDefense/projects/BluePatrol"
        PPO_FLIGHT_T6_PROJECT="${PPO_TEST_TREE}/Examples/FlightControl3D/projects/T6"
        PPO_FLIGHT_PC7_PROJECT="${PPO_TEST_TREE}/Examples/FlightControl3D/projects/PC7")
    # The versioned checkpoints through the network and environment ABIs; each example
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
if (PPO_BUILD_WORLD)
    include(cmake/EnTT.cmake)
endif()
add_subdirectory(Examples/Shared/Files)
# Without the world: only the reader of the settings files, then the headers of BlueDefense and their tests.
add_subdirectory(Framework)
if (PPO_BUILD_WORLD)
    add_subdirectory(Examples/Shared/World2D)
    add_subdirectory(Examples/Shared/View2D)
    add_subdirectory(Examples/Airspace)
endif()
add_subdirectory(Examples/BlueDefense)
if (PPO_BUILD_FLIGHT_CONTROL OR PPO_BUILD_CLOUDBREAK)
    include(cmake/JSBSim.cmake)
endif()
if (PPO_BUILD_FLIGHT_CONTROL)
    add_subdirectory(Examples/FlightControl3D)
endif()
if (PPO_BUILD_CLOUDBREAK)
    # The 3D bricks: small libraries without reinforcement learning nor PPOKit.
    foreach (brick IN ITEMS Math3D ObsNorm World3D Aircraft3D Sensors3D Ballistics Combat)
        add_subdirectory(Examples/Shared/${brick})
    endforeach()
    add_subdirectory(Examples/Cloudbreak)
endif()
if (PPO_BUILD_CORE_TESTS)
    ppo_add_install_tests()
endif()
ppokit_write_program_registry()
