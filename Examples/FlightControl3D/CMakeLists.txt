# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Fleet: one policy that lands six aircraft simulated by JSBSim.
set(FLIGHT_PROJECT "${CMAKE_CURRENT_SOURCE_DIR}/projects/Fleet")

add_subdirectory(Simulation)
add_subdirectory(RL)
add_subdirectory(Tools)
add_subdirectory(projects)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
