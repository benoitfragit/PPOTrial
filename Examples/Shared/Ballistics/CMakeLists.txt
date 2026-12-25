# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Ballistics: a bullet under gravity and air drag, the gun that fires it at a bounded rate,
# and the table of its lethal range. No aircraft, no camp, no reinforcement learning.
add_library(SharedBallistics STATIC src/ballistics.hpp src/ballistics.cpp)
target_compile_features(SharedBallistics PUBLIC cxx_std_17)
target_include_directories(SharedBallistics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedBallistics PUBLIC SharedMath3D)

ppo_add_shared_brick_test(SharedBallisticsTests ballistics_tests.cpp SharedBallistics)
