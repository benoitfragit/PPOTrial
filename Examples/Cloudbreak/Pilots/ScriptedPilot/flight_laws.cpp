/**
 * @file Examples/Cloudbreak/Pilots/ScriptedPilot/flight_laws.cpp
 * @brief Proportional laws with rate damping, one per axis.
 */
#include "flight_laws.hpp"

#include "math3d.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

double Bounded(double action) noexcept
{
    return std::clamp(action, -1.0, 1.0);
}

} // namespace

double ClimbAngle(shared::aircraft3d::AircraftState const& flight) noexcept
{
    double const speed = shared::math3d::Norm(flight.velocity);
    if (speed <= 0.0)
    {
        return 0.0;
    }
    return std::asin(std::clamp(flight.velocity.z / speed, -1.0, 1.0));
}

double ClimbTowards(double altitude, shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept
{
    double const wanted = laws.climbPerAltitudeError * (altitude - flight.position.z);
    return std::clamp(wanted, -laws.maximumDive, laws.maximumClimb);
}

std::array<double, ControlActions> FlyTowards(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws) noexcept
{
    // Heading: a bank proportional to the heading error turns the aircraft; the roll action
    // takes that bank, damped by the roll rate.
    double const headingError = shared::math3d::WrapAngle(goal.heading - flight.attitude.heading);
    double const bank = std::clamp(laws.bankPerHeadingError * headingError, -laws.maximumBank, laws.maximumBank);
    double const roll = laws.rollPerBankError * (bank - flight.attitude.roll) - laws.rollRateDamping * flight.rollRate;
    // Climb: the pitch action closes the error of the flight path angle, damped by the pitch
    // rate. In a turn the path sinks, the error grows and the law pulls: no term for the bank.
    double const climbError =
        std::clamp(goal.climbAngle, -laws.maximumDive, laws.maximumClimb) - ClimbAngle(flight);
    // The pitch action is bounded: at speed, a full pull would overload the airframe.
    double const pitch = std::clamp(
        laws.pitchPerClimbError * climbError - laws.pitchRateDamping * flight.pitchRate, -laws.maximumPitchAction,
        laws.maximumPitchAction);
    double const yaw = laws.yawPerSideslip * flight.sideslip;
    double const power = laws.powerPerSpeedError * (goal.airspeed - flight.airspeed);
    return {Bounded(pitch), Bounded(roll), Bounded(yaw), Bounded(power)};
}

} // namespace ppo::examples::cloudbreak
