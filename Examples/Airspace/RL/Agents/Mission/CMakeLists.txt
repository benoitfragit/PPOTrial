# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The agent of RLMission, which the Reds of BlueDefense also fly.
add_library(AirspaceMission STATIC
    missionlayout.hpp
    missiontrackfilter.hpp
    targetselector.hpp
    targetselector.cpp)
add_library(Airspace::Mission ALIAS AirspaceMission)
target_include_directories(AirspaceMission PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(AirspaceMission PUBLIC Airspace::Bindings Framework::Entities PRIVATE Shared::World2D)
