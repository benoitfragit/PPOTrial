# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# What each Blue sees: header only.
add_library(BlueDefenseObservation INTERFACE)
add_library(BlueDefense::Observation ALIAS BlueDefenseObservation)
target_include_directories(BlueDefenseObservation INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(BlueDefenseObservation INTERFACE BlueDefense::Patrol)
