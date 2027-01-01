# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# What a step earns.
add_library(FlightRewards STATIC
    flight_reward.hpp
    flight_reward.cpp)
add_library(Flight::Rewards ALIAS FlightRewards)
target_include_directories(FlightRewards PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(FlightRewards PUBLIC Flight::Simulation)
