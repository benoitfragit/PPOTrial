# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The agent of RLSNA: what it sees and what it earns.
add_library(AirspaceInterception STATIC
    interception.hpp
    interception.cpp)
add_library(Airspace::Interception ALIAS AirspaceInterception)
target_include_directories(AirspaceInterception PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(AirspaceInterception PUBLIC Airspace::Bindings Framework::Entities PRIVATE Shared::World2D)
