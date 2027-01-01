# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# T6 and PC7: a policy that lands an aircraft simulated by JSBSim.
set(FLIGHT_PROJECTS "${CMAKE_CURRENT_SOURCE_DIR}/projects")

add_subdirectory(Simulation)
add_subdirectory(RL)
add_subdirectory(Tools)
add_subdirectory(projects)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
