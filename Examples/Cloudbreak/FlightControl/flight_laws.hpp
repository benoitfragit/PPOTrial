/**
 * @file Examples/Cloudbreak/FlightControl/flight_laws.hpp
 * @brief The reference pilot: simple flight laws, heading by bank, climb angle by pitch,
 *        airspeed by power. They turn a flight goal (state.hpp) into the control actions of
 *        the game. The scripted pilots fly with them, and so does a copilot whose pilot is
 *        the reference one (FlightControl/goal_pilot.hpp).
 * @details Pure functions of the measured flight state and of the gains of the aircraft type
 * (aircraft/<name>.json, "flight_laws"). The actions are those a learned policy gives: pitch,
 * roll, yaw and power in [-1, 1], where zero holds the trimmed level flight.
 */
#pragma once

#include "settings.hpp"
#include "state.hpp"

#include <array>

namespace ppo::examples::cloudbreak {

/** @brief Angle of the flight path above the horizon, in radians; 0 for an aircraft that does not move. */
double ClimbAngle(shared::aircraft3d::AircraftState const& flight) noexcept;

/** @brief The climb angle that brings the aircraft to an altitude: proportional to the error, bounded. */
double ClimbTowards(double altitude, shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept;

/** @brief Control actions (pitch, roll, yaw, power) that fly the aircraft towards a goal. */
std::array<double, ControlActions> FlyTowards(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws) noexcept;

} // namespace ppo::examples::cloudbreak
