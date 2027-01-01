# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Who flies the Reds: a scripted pilot reads the game and answers with its commands.
add_library(CloudbreakScriptedPilot STATIC
    scripted_pilot.hpp
    scripted_pilot.cpp)
add_library(Cloudbreak::ScriptedPilot ALIAS CloudbreakScriptedPilot)
target_include_directories(CloudbreakScriptedPilot PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakScriptedPilot PUBLIC Cloudbreak::FlightLaws)
