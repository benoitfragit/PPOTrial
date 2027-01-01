# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# JSBSim trim of the nominal approach: the action reference of a new aircraft's scenario.
add_executable(flight_trim flight_trim_tool.cpp)
target_link_libraries(flight_trim PRIVATE Flight::Aircraft)
ppo_place_tools(flight_trim)
