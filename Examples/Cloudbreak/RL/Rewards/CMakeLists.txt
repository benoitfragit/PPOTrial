# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# One function per channel of task.json, of the states before and after a step.
add_library(CloudbreakRewards STATIC
    rewards.hpp
    rewards.cpp)
add_library(Cloudbreak::Rewards ALIAS CloudbreakRewards)
target_include_directories(CloudbreakRewards PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakRewards PUBLIC Cloudbreak::Game Cloudbreak::TaskLayout)
