# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The team, its roles and the geometry of its patrol: header only, without the ECS world.
add_library(BlueDefensePatrol INTERFACE)
add_library(BlueDefense::Patrol ALIAS BlueDefensePatrol)
target_include_directories(BlueDefensePatrol INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

if (PPO_BUILD_WORLD)
    # Where the team and the Reds start, and the rules of the match.
    add_library(BlueDefenseSimulation STATIC
        bluedefenserules.hpp
        bluedefenserules.cpp
        initializer.hpp
        initializer.cpp
        spawn.hpp
        spawn.cpp
        spawn_config.hpp
        spawn_config.cpp)
    add_library(BlueDefense::Simulation ALIAS BlueDefenseSimulation)
    target_link_libraries(BlueDefenseSimulation PUBLIC
        BlueDefense::Patrol Airspace::Rules Framework::Entities Framework::Settings Shared::World2D)
    # GCC takes the value of an empty std::optional for a read one, although patrol_geometry.hpp asks first.
    target_compile_options(BlueDefenseSimulation PRIVATE $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
endif()
