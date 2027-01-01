# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Self-play: a frozen policy of the learned team flies the other camp, through the inference
# API of PPOKit and the project's own network library.
add_library(CloudbreakFrozenPilot STATIC
    frozen_policy_pilot.hpp
    frozen_policy_pilot.cpp)
add_library(Cloudbreak::FrozenPilot ALIAS CloudbreakFrozenPilot)
target_include_directories(CloudbreakFrozenPilot PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakFrozenPilot PUBLIC Cloudbreak::Observation Cloudbreak::MissionControl PRIVATE PPOKit::Network PPOKit::Schema PPOKit::Artifacts)
