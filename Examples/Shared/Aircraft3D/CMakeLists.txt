# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# One aircraft flown by a native JSBSim model: the only code that talks to JSBSim.
add_library(SharedAircraft3D STATIC
    src/aircraft3d.hpp
    src/aircraft3d.cpp)
add_library(Shared::Aircraft3D ALIAS SharedAircraft3D)
target_include_directories(SharedAircraft3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedAircraft3D PUBLIC Shared::Math3D PRIVATE Shared::Files libJSBSim)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
