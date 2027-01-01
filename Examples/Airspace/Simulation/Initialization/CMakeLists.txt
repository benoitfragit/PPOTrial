# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Draws where the entities start.
add_library(AirspaceInitialization STATIC
    data/randominitializersystem.hpp
    src/randominitializersystem.cpp)
add_library(Airspace::Initialization ALIAS AirspaceInitialization)
target_include_directories(AirspaceInitialization PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(AirspaceInitialization PUBLIC Framework::Entities PRIVATE Shared::World2D)
