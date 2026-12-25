# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Combat: what a bullet hits during a physics step (segment against spheres). No reward,
# no reinforcement learning.
add_library(SharedCombat STATIC src/combat.hpp src/combat.cpp)
target_compile_features(SharedCombat PUBLIC cxx_std_17)
target_include_directories(SharedCombat PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedCombat PUBLIC SharedWorld3D)

ppo_add_shared_brick_test(SharedCombatTests combat_tests.cpp SharedCombat)
