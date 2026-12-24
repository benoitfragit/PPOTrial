// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/pilot_observation.cpp
 * @brief The groups of the pilot's observation, in task.json order.
 */
#include "pilot_observation.hpp"

#include "cloudbreak_pilot_layout.hpp"
#include "flight_laws.hpp"

#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief Offsets and names generated from the pilot project's task.json. */
using Layout = pilot_task::TaskLayout;
using shared::obsnorm::Observe;
using shared::obsnorm::SoftSaturate;

/**
 * @brief Writes one named value of a group of the observation.
 * @tparam Group The group in the generated layout; the feature must be one of its own, so a
 *         value cannot be written at the place of another group.
 */
template<typename Group>
void Set(float* out, typename Group::Feature feature, double value) noexcept
{
    out[Group::Offset + static_cast<std::size_t>(feature)] = static_cast<float>(value);
}

} // namespace

std::size_t PilotObservationSize() noexcept
{
    return Layout::Observation::Size;
}

void WritePilotObservation(Unit const& unit, FlightGoal const& goal, FlightDomains const& domains,
    shared::world3d::Arena const& arena, PilotSettings const& settings, float* out) noexcept
{
    using Navigation = Layout::Observation::Navigation;
    using Directions = Layout::Observation::Directions;
    using Flight = Layout::Observation::Flight;
    using Controls = Layout::Observation::Controls;
    using Goal = Layout::Observation::Goal;
    // Quantities of the aircraft on the ranges of its type; the bank and the pitch as a sine and
    // a cosine, which have no jump at the half turn.
    shared::aircraft3d::AircraftState const& flight = unit.flight;
    Set<Flight>(out, Flight::Feature::Airspeed, Observe(flight.airspeed, domains.airspeed));
    Set<Flight>(out, Flight::Feature::Altitude, Observe(flight.altitude, domains.altitude));
    Set<Flight>(out, Flight::Feature::AngleOfAttack, Observe(flight.angleOfAttack, domains.angleOfAttack));
    Set<Flight>(out, Flight::Feature::Sideslip, Observe(flight.sideslip, domains.sideslip));
    Set<Flight>(out, Flight::Feature::LoadFactor, Observe(flight.loadFactor, domains.loadFactor));
    Set<Flight>(out, Flight::Feature::RollRate, Observe(flight.rollRate, domains.rollRate));
    Set<Flight>(out, Flight::Feature::PitchRate, Observe(flight.pitchRate, domains.pitchRate));
    Set<Flight>(out, Flight::Feature::YawRate, Observe(flight.yawRate, domains.yawRate));
    Set<Flight>(out, Flight::Feature::RollSin, std::sin(flight.attitude.roll));
    Set<Flight>(out, Flight::Feature::RollCos, std::cos(flight.attitude.roll));
    Set<Flight>(out, Flight::Feature::PitchSin, std::sin(flight.attitude.pitch));
    Set<Flight>(out, Flight::Feature::PitchCos, std::cos(flight.attitude.pitch));
    Set<Flight>(out, Flight::Feature::ClimbAngle, SoftSaturate(ClimbAngle(flight) / (2.0 * settings.climbScale)));
    // The filtered controls the flight model applies: the pilot's actions reach them with a lag.
    Set<Controls>(out, Controls::Feature::PitchControl, unit.controls.pitch);
    Set<Controls>(out, Controls::Feature::RollControl, unit.controls.roll);
    Set<Controls>(out, Controls::Feature::YawControl, unit.controls.yaw);
    Set<Controls>(out, Controls::Feature::ThrottleControl, shared::obsnorm::Centre(unit.controls.throttle, {0.0, 1.0}));
    // The errors the rewards are computed from. The climb and the airspeed of the goal are given
    // too: an error alone does not say what attitude or power holds the goal once it is reached.
    // The heading of the goal is not: only the difference matters, whatever the compass says.
    GoalErrors const errors = ErrorsOf(goal, flight);
    Set<Goal>(out, Goal::Feature::HeadingErrorSin, std::sin(errors.heading));
    Set<Goal>(out, Goal::Feature::HeadingErrorCos, std::cos(errors.heading));
    Set<Goal>(out, Goal::Feature::ClimbError, SoftSaturate(errors.climb / settings.climbScale));
    Set<Goal>(out, Goal::Feature::AirspeedError, SoftSaturate(errors.airspeed / settings.airspeedScale));
    Set<Goal>(out, Goal::Feature::GoalClimb, SoftSaturate(goal.climbAngle / (2.0 * settings.climbScale)));
    Set<Goal>(out, Goal::Feature::GoalAirspeed, Observe(goal.airspeed, domains.airspeed));
    // Where the goal points and where the aircraft flies, in the aircraft's axes (forward,
    // right, up): what FlightControl3D shows its pilot. The attitude, the goal and the velocity
    // are all taken in the local horizon, the one JSBSim measures the attitude against.
    shared::math3d::Rotation const axes(flight.attitude);
    shared::math3d::Vec3 const target = axes.ToBody(GoalDirection(goal));
    shared::math3d::Vec3 const moving = axes.ToBody(shared::math3d::Normalized(flight.localVelocity));
    Set<Directions>(out, Directions::Feature::TargetForward, target.x);
    Set<Directions>(out, Directions::Feature::TargetRight, target.y);
    Set<Directions>(out, Directions::Feature::TargetUp, target.z);
    Set<Directions>(out, Directions::Feature::VelocityForward, moving.x);
    Set<Directions>(out, Directions::Feature::VelocityRight, moving.y);
    Set<Directions>(out, Directions::Feature::VelocityUp, moving.z);
    // What the arena leaves above and below, in altitude: crossing the floor or the ceiling
    // loses the aircraft. No horizontal position: a margin to the walls let the throttle follow
    // the place over the ground instead of the airspeed (README, decision 171).
    double const height = flight.altitude;
    Set<Navigation>(out, Navigation::Feature::FloorMargin, SoftSaturate((height - arena.floor) / settings.heightMarginScale));
    Set<Navigation>(out, Navigation::Feature::CeilingMargin, SoftSaturate((arena.ceiling - height) / settings.heightMarginScale));
}

} // namespace ppo::examples::cloudbreak
