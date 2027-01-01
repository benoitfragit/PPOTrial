# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
target_include_directories(BlueDefenseTeam INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

if (PPO_BUILD_WORLD)
    # One generalized MAPPO IAgent owns all P blue ECS mobiles per step.
    add_library(BlueDefenseAgent STATIC
        generalized_patrol_team_agent.hpp
        generalized_patrol_team_agent.cpp)
    add_library(BlueDefense::Agent ALIAS BlueDefenseAgent)
    target_link_libraries(BlueDefenseAgent PUBLIC
        BlueDefense::Team Framework::Agents Framework::Entities Shared::World2D PRIVATE BlueDefense::Simulation)
endif()
