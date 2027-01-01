# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The copilot's interface: goal actions, decision rate, the macro step that flies a decision.
add_library(CloudbreakMissionControl STATIC
    mission_control.hpp
    mission_control.cpp)
add_library(Cloudbreak::MissionControl ALIAS CloudbreakMissionControl)
target_include_directories(CloudbreakMissionControl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakMissionControl PUBLIC Cloudbreak::Rewards Cloudbreak::GoalPilot)
