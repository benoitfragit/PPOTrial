# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# What the policy sees, and how its actions are read.
add_library(FlightObservation STATIC
    flight_airspeed_range.hpp
    flight_observation.hpp
    flight_observation.cpp
    flight_policy.hpp)
add_library(Flight::Observation ALIAS FlightObservation)
target_include_directories(FlightObservation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(FlightObservation PUBLIC Flight::Simulation)
