# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Combat: what a bullet hits during a physics step (segment against spheres). No reward,
# no reinforcement learning.
add_library(SharedCombat STATIC
    src/combat.hpp
    src/combat.cpp)
add_library(Shared::Combat ALIAS SharedCombat)
target_include_directories(SharedCombat PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedCombat PUBLIC Shared::World3D)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
