# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Vectors, attitudes and frame changes shared by the 3D bricks. No dependency.
add_library(SharedMath3D STATIC
    src/math3d.hpp
    src/math3d.cpp)
add_library(Shared::Math3D ALIAS SharedMath3D)
target_include_directories(SharedMath3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
