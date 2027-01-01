# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Camps, arena, zones, ground objectives and their ray queries. Depends on Math3D only.
add_library(SharedWorld3D STATIC
    src/world3d.hpp
    src/world3d.cpp)
add_library(Shared::World3D ALIAS SharedWorld3D)
target_include_directories(SharedWorld3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedWorld3D PUBLIC Shared::Math3D)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
