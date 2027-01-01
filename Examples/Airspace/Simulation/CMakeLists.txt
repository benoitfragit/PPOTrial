# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
add_subdirectory(Initialization)

# What ends an episode and what the evaluation counts. The Reds of BlueDefense follow them too.
add_library(AirspaceRules STATIC
    airspaceworldrules.hpp
    airspaceworldrules.cpp)
add_library(Airspace::Rules ALIAS AirspaceRules)
target_include_directories(AirspaceRules PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(AirspaceRules PUBLIC Framework::World Shared::World2D)
