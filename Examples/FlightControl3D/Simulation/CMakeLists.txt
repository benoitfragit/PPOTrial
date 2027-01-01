# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The scenario, the runway, the guidance and the landing: without JSBSim, for the view and the rewards.
add_library(FlightSimulation STATIC
    flight_aircraft_performance.hpp
    flight_config.hpp
    flight_config.cpp
    flight_display.hpp
    flight_guidance.hpp
    flight_guidance.cpp
    flight_landing.hpp
    flight_landing.cpp
    flight_spawn.hpp
    flight_spawn.cpp
    flight_types.hpp
    runway_geometry.hpp
    runway_geometry.cpp)
add_library(Flight::Simulation ALIAS FlightSimulation)
target_include_directories(FlightSimulation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(FlightSimulation PRIVATE nlohmann_json::nlohmann_json)

# The aircraft that JSBSim flies, and its trim.
add_library(FlightAircraft STATIC
    flight_trim.hpp
    flight_trim.cpp
    jsbsim_aircraft.hpp
    jsbsim_aircraft.cpp)
add_library(Flight::Aircraft ALIAS FlightAircraft)
target_compile_definitions(FlightAircraft PRIVATE PPO_JSBSIM_DATA_ROOT="${PPO_JSBSIM_DATA_ROOT}")
target_link_libraries(FlightAircraft PUBLIC Flight::Simulation PRIVATE Shared::Files libJSBSim)
