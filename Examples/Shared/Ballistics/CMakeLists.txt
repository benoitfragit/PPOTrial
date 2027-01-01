# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Ballistics: a bullet under gravity and air drag, the gun that fires it at a bounded rate,
# and the table of its lethal range. No aircraft, no camp, no reinforcement learning.
add_library(SharedBallistics STATIC
    src/ballistics.hpp
    src/ballistics.cpp)
add_library(Shared::Ballistics ALIAS SharedBallistics)
target_include_directories(SharedBallistics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedBallistics PUBLIC Shared::Math3D)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
