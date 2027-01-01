# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# When an episode ends, and the row that the view reads: without JSBSim.
add_library(FlightMission STATIC
    flight_mission.hpp
    flight_mission.cpp
    flight_world.hpp)
add_library(Flight::Mission ALIAS FlightMission)
target_include_directories(FlightMission PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(FlightMission PUBLIC Flight::Simulation PRIVATE Flight::Rewards)

# An episode: the aircraft of JSBSim, its mission, its observation and its rewards.
add_library(FlightEnvironment STATIC
    flight_environment.hpp
    flight_environment.cpp)
add_library(Flight::Environment ALIAS FlightEnvironment)
target_link_libraries(FlightEnvironment PUBLIC Flight::Aircraft Flight::Mission Flight::Observation PRIVATE Flight::Rewards)

# The DLL of the project: one environment per aircraft, one episode flies one of them.
ppo_add_environment(flight_environment TASK "${FLIGHT_PROJECT}/task.json"
    SOURCES aircraft_environment.hpp fleet_environment.hpp flight_environment_library.cpp
    LIBRARIES Flight::Environment Flight::Rewards nlohmann_json::nlohmann_json PPOKit::Schema)
