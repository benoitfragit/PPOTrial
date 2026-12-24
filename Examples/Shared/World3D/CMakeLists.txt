# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Camps, arena, zones, ground objectives and their ray queries. Depends on Math3D only.
add_library(SharedWorld3D STATIC src/world3d.hpp src/world3d.cpp)
target_compile_features(SharedWorld3D PUBLIC cxx_std_17)
target_include_directories(SharedWorld3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedWorld3D PUBLIC SharedMath3D)

ppo_add_shared_brick_test(SharedWorld3DTests world3d_tests.cpp SharedWorld3D)
