# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# BluePatrol: a team of Blues that patrols and defends an objective against Reds, in the 2D world.
# Without the world, only the headers of its rules, observation and rewards, with their tests.
set(BLUEDEFENSE_PROJECTS "${CMAKE_CURRENT_SOURCE_DIR}/projects")

add_subdirectory(Simulation)
add_subdirectory(RL)
if (PPO_BUILD_WORLD)
    add_subdirectory(projects)
endif()

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
