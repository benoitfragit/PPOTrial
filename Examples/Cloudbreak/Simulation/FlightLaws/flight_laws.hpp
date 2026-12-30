// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.hpp
 * @brief The reference pilot: simple flight laws, heading by bank, climb angle by pitch,
 *        airspeed by power. They turn a flight goal (state.hpp) into the control actions of
 *        the game. The scripted pilots fly with them, and so does a copilot whose pilot is
 *        the reference one (RL/Pilot/goal_pilot.hpp).
 * @details Pure functions of the measured flight state and of the gains of the aircraft type
 * (`config/aircraft/<name>.json`, "flight_laws"). The actions are those a learned policy gives: pitch,
 * roll, yaw and power in [-1, 1], where zero holds the trimmed level flight.
 *
 * Signs: heading grows from north to east, bank is positive to the right, climb angle and pitch
 * are positive upwards; a positive action rolls right, pulls up, adds power.
 *
 * They are not only a fallback. They fly the Reds, and every aircraft of a type the neural pilot
 * was not trained on; they show that a goal can be flown before a network is asked to learn it;
 * and their bank limit is also imposed on the learned pilot (PilotControls, pilot_course.hpp).
 *
 * What they do not do: no integral term, so a constant error can remain; no look at the floor,
 * the ceiling or the other aircraft, which the goal must take care of.
 */
#pragma once

#include "settings.hpp"
#include "state.hpp"

#include <array>

namespace ppo::examples::cloudbreak {

/**
 * @brief Angle of the flight path above the local horizon (AircraftState::localVelocity), in
 *        radians, positive in a climb; 0 for an aircraft that does not move or whose speed is
 *        not a number.
 * @details The angle of the motion, not of the nose: the two differ by the angle of attack.
 */
double ClimbAngle(shared::aircraft3d::AircraftState const& flight) noexcept;

/**
 * @brief The climb angle that brings the aircraft to an altitude: proportional to the error, bounded.
 * @param altitude Altitude to reach, in metres above sea level.
 * @param flight Current flight of the aircraft.
 * @param laws Gains and limits of the aircraft type.
 * @return A climb angle within [-maximumDive, maximumClimb], in radians; it shrinks to 0 as the
 *         altitude is reached, so the aircraft levels off by itself.
 */
double ClimbTowards(double altitude, shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept;

/**
 * @brief The climb angle that brings the aircraft to the height of a point of the mission
 *        frame, a place in a wedge or a racetrack: both heights read in the world plane, where
 *        the point is drawn, as ClimbTowards bounds them.
 */
double ClimbTowardsPoint(shared::math3d::Vec3 const& point, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws) noexcept;

/**
 * @brief Control actions (pitch, roll, yaw, power) that fly the aircraft towards a goal.
 * @param goal Heading and climb angle in radians, airspeed in m/s; the climb is brought back
 *             within the limits of the laws.
 * @param flight Current flight of the aircraft.
 * @param laws Gains and limits of the aircraft type.
 * @return The four actions, each in [-1, 1].
 */
std::array<double, ControlActions> FlyTowards(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws) noexcept;

} // namespace ppo::examples::cloudbreak
