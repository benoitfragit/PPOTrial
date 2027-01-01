# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The world of the 2D examples: its scenario, its rules and the steps that its agents play.
add_library(FrameworkWorld STATIC
    data/environment.hpp
    data/scenarioconfig.hpp
    data/worldrules.hpp
    src/environment.cpp
    src/scenarioconfig.cpp)
add_library(Framework::World ALIAS FrameworkWorld)
target_include_directories(FrameworkWorld PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(FrameworkWorld PUBLIC Framework::Agents Framework::Entities Framework::Settings)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
