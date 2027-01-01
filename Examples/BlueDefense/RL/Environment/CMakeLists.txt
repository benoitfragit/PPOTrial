# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The world of a scenario: the Blues of the team, the Reds of Airspace.
add_library(BlueDefenseWorld STATIC
    bluedefenseexample.hpp
    bluedefenseexample.cpp)
add_library(BlueDefense::World ALIAS BlueDefenseWorld)
target_include_directories(BlueDefenseWorld PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(BlueDefenseWorld PUBLIC Framework::World nlohmann_json::nlohmann_json PRIVATE Airspace::Mission Airspace::World BlueDefense::Agent
    BlueDefense::Simulation PPOKit::Schema)

# BluePatrol environment for the common graph network in ppokit-run.
ppo_add_environment(blue_environment TASK "${BLUEDEFENSE_PROJECTS}/BluePatrol/task.json" SOURCES blue_environment.cpp
    LIBRARIES BlueDefense::World BlueDefense::Agent PPOKit::Core PPOKit::Schema)
