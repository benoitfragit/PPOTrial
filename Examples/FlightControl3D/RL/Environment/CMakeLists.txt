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

# The example provides the simulation; ppokit_graph_network reads the project topology.
ppo_add_environment(flight_environment TASK "${FLIGHT_PROJECTS}/T6/task.json" SOURCES flight_environment_library.cpp
    LIBRARIES Flight::Environment nlohmann_json::nlohmann_json PPOKit::Schema)
# The same for two aircraft: one network learns to land the T-6 and the PC-7.
ppo_add_environment(trainers_environment TASK "${FLIGHT_PROJECTS}/Trainers/task.json" SOURCES trainers_environment_library.cpp
    LIBRARIES Flight::Environment nlohmann_json::nlohmann_json PPOKit::Schema)
