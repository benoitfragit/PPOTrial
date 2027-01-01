# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
add_subdirectory(Observation)

# The decisions, the rewards and the measures of the team include each other: one header-only library,
# to which each folder adds itself. No ECS world.
add_library(BlueDefenseTeam INTERFACE)
add_library(BlueDefense::Team ALIAS BlueDefenseTeam)
target_link_libraries(BlueDefenseTeam INTERFACE BlueDefense::Patrol BlueDefense::Observation Framework::Settings)
add_subdirectory(Rewards)
add_subdirectory(Evaluation)
add_subdirectory(Agent)

if (PPO_BUILD_WORLD)
    add_subdirectory(Environment)
    add_subdirectory(Visualiser)
endif()
