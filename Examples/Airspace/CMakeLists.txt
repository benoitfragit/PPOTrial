# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# RLMission and RLSNA: an aircraft that reaches its target and one that intercepts, in the 2D world.
set(AIRSPACE_PROJECTS "${CMAKE_CURRENT_SOURCE_DIR}/projects")

add_subdirectory(Simulation)
add_subdirectory(RL)
add_subdirectory(projects)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
