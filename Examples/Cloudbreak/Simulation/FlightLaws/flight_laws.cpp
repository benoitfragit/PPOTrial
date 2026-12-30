// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.cpp
 * @brief Proportional laws with rate damping, one per axis.
 */
#include "flight_laws.hpp"

#include "math3d.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief The action within the range the game accepts, [-1, 1]. */
double Bounded(double action) noexcept
{
    return std::clamp(action, -1.0, 1.0);
}

} // namespace

double ClimbAngle(shared::aircraft3d::AircraftState const& flight) noexcept
{
    // In the aircraft's local horizon, the one its attitude is measured against: in the world
    // plane a level flight far from the tangent point would read as a climb or a dive.
    shared::math3d::Vec3 const& velocity = flight.localVelocity;
    double const speed = shared::math3d::Norm(velocity);
    if (!(speed > 0.0))
    {
        return 0.0;
    }
    return std::asin(std::clamp(velocity.z / speed, -1.0, 1.0));
}

double ClimbTowards(double altitude, shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept
{
    double const wanted = laws.climbPerAltitudeError * (altitude - flight.altitude);
    return std::clamp(wanted, -laws.maximumDive, laws.maximumClimb);
}

double ClimbTowardsPoint(shared::math3d::Vec3 const& point, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws) noexcept
{
    return ClimbTowards(flight.altitude + (point.z - flight.position.z), flight, laws);
}

std::array<double, ControlActions> FlyTowards(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws) noexcept
{
    // Heading, two loops one inside the other: an aircraft turns by banking, so the heading
    // error asks for a bank, k * error within the limit of the type, and the roll action closes
    // the error of that bank, damped by the roll rate. As the heading comes in, the bank asked
    // shrinks and the wings come level by themselves.
    double const headingError = shared::math3d::WrapAngle(goal.heading - flight.attitude.heading);
    double const bank = std::clamp(laws.bankPerHeadingError * headingError, -laws.maximumBank, laws.maximumBank);
    double const roll = laws.rollPerBankError * (bank - flight.attitude.roll) - laws.rollRateDamping * flight.rollRate;
    // Climb: the pitch action closes the error of the flight path angle, damped by the pitch
    // rate. In a turn the path sinks, the error grows and the law pulls: no term for the bank.
    // The goal is first brought within the climb and the dive of the type.
    double const climbError =
        std::clamp(goal.climbAngle, -laws.maximumDive, laws.maximumClimb) - ClimbAngle(flight);
    // The pitch action is bounded: at speed, a full pull would overload the airframe.
    double const pitch = std::clamp(
        laws.pitchPerClimbError * climbError - laws.pitchRateDamping * flight.pitchRate, -laws.maximumPitchAction,
        laws.maximumPitchAction);
    // Yaw only coordinates the turn (it answers the sideslip); it is never used to change heading.
    double const yaw = laws.yawPerSideslip * flight.sideslip;
    double const power = laws.powerPerSpeedError * (goal.airspeed - flight.airspeed);
    return {Bounded(pitch), Bounded(roll), Bounded(yaw), Bounded(power)};
}

} // namespace ppo::examples::cloudbreak
