# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.24)
project(TopPPO LANGUAGES CXX)
include(cmake/CompilerOptions.cmake)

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

# What cmake --install puts in install/release.
include(cmake/Install.cmake)
# PPOStudio (PPOKit programs and SDK, nlohmann_json), from its release, is shared by
# every build flavour.
include(cmake/PPOStudio.cmake)
if (PPO_BUILD_WORLD)
    include(cmake/EnTT.cmake)
endif()
if (PPO_BUILD_FLIGHT_CONTROL OR PPO_BUILD_CLOUDBREAK)
    include(cmake/JSBSim.cmake)
endif()
if (PPO_BUILD_CORE_TESTS)
    enable_testing()
    include(cmake/Tests.cmake)
endif()

add_subdirectory(Framework)
add_subdirectory(Examples)
if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
    add_subdirectory(tools/regression)
endif()
ppokit_write_program_registry()
