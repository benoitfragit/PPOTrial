# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Vectors, attitudes and frame changes shared by the 3D bricks. No dependency.
add_library(SharedMath3D STATIC src/math3d.hpp src/math3d.cpp)
target_compile_features(SharedMath3D PUBLIC cxx_std_17)
target_include_directories(SharedMath3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

ppo_add_shared_brick_test(SharedMath3DTests math3d_tests.cpp SharedMath3D)
