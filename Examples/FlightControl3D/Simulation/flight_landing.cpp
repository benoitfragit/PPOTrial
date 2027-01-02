// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_landing.cpp
 * @brief Measurements around the contact substep and the crash conditions built on them.
 *
 * Attitudes are measured relative to the deck: roll and pitch from the deck normal in body
 * axes, heading from the body forward axis in runway axes. Each touchdown measurement takes
 * the worst value of the before and after snapshots.
 *
 * Read next: flight_landing.hpp, flight_mission.cpp (how a crash ends the episode).
 */
#include "flight_landing.hpp"
#include <algorithm>

namespace ppo::examples::flight {
namespace {
/** @brief Roll, pitch and heading of the aircraft relative to the deck, in radians. */
struct DeckAttitude final
{
    /** @brief Bank relative to the deck, positive right wing down. */
    double roll{};
    /** @brief Pitch relative to the deck, positive nose up. */
    double pitch{};
    /** @brief Heading relative to the runway, positive to the right. */
    double heading{};
};

/**
 * @brief Attitude of the body axes relative to the level deck.
 *
 * roll = atan2(-right . n, up . n), pitch = asin(forward . n),
 * heading = atan2(forward . runwayRight, forward . runwayForward), with n the deck normal.
 */
DeckAttitude RelativeAttitude(Runway const& runway, AircraftState const& aircraft) noexcept
{
    auto const body = AircraftAxes(aircraft.roll, aircraft.pitch, aircraft.heading);
    auto const normal = RunwayNormal(runway);
    return {std::atan2(-Dot(body.right, normal), Dot(body.up, normal)),
        std::asin(std::clamp(Dot(body.forward, normal), -1.0, 1.0)),
        std::atan2(Dot(body.forward, RunwayRight(runway)), Dot(body.forward, RunwayForward(runway)))};
}

/** @brief Worst values of the touchdown measurements over the two contact snapshots. */
struct TouchdownMeasurements final
{
    /** @brief Largest sink rate, in m/s (positive downward). */
    double sink{};
    /** @brief Largest horizontal ground speed, in m/s. */
    double speed{};
    /** @brief Largest absolute deck-relative bank, in radians. */
    double roll{};
    /** @brief Lowest deck-relative pitch, in radians. */
    double pitchLow{};
    /** @brief Highest deck-relative pitch, in radians. */
    double pitchHigh{};
    /** @brief Largest absolute heading error relative to the runway, in radians. */
    double heading{};
};

/** @brief Deck-relative touchdown measurements, each the worst of the two snapshots. */
TouchdownMeasurements Measure(Runway const& runway, AircraftState const& before,
    AircraftState const& after) noexcept
{
    auto const velocityBefore = DeckRelativeVelocity(runway, before.velocity);
    auto const velocityAfter = DeckRelativeVelocity(runway, after.velocity);
    auto const attitudeBefore = RelativeAttitude(runway, before);
    auto const attitudeAfter = RelativeAttitude(runway, after);
    TouchdownMeasurements result{};
    result.sink = std::max(-velocityBefore.up, -velocityAfter.up);
    result.speed = std::max(std::hypot(velocityBefore.north, velocityBefore.east),
        std::hypot(velocityAfter.north, velocityAfter.east));
    result.roll = std::max(std::abs(attitudeBefore.roll), std::abs(attitudeAfter.roll));
    result.pitchLow = std::min(attitudeBefore.pitch, attitudeAfter.pitch);
    result.pitchHigh = std::max(attitudeBefore.pitch, attitudeAfter.pitch);
    result.heading = std::max(std::abs(attitudeBefore.heading), std::abs(attitudeAfter.heading));
    return result;
}

/** @brief Writes one entry of the diagnostic. */
void SetCrashCondition(CrashDiagnostic& report, CrashReason reason, bool failed, double value = 0,
    double limit = 0) noexcept
{
    report.conditions[static_cast<std::size_t>(reason)] = {failed, value, limit};
}

/** @brief Records the touchdown measurement limits; angles are reported in degrees. */
void DiagnoseTouchdownLimits(CrashDiagnostic& report, MissionSettings const& limits,
    TouchdownMeasurements const& measured) noexcept
{
    SetCrashCondition(report, CrashReason::Sink, measured.sink > limits.maxTouchdownSink, measured.sink,
        limits.maxTouchdownSink);
    SetCrashCondition(report, CrashReason::Speed, measured.speed > limits.maxTouchdownSpeed,
        measured.speed, limits.maxTouchdownSpeed);
    SetCrashCondition(report, CrashReason::Roll,
        measured.roll > limits.maxTouchdownRollDegrees * DegreesToRadians,
        measured.roll / DegreesToRadians, limits.maxTouchdownRollDegrees);
    SetCrashCondition(report, CrashReason::PitchLow,
        measured.pitchLow < limits.minTouchdownPitchDegrees * DegreesToRadians,
        measured.pitchLow / DegreesToRadians, limits.minTouchdownPitchDegrees);
    SetCrashCondition(report, CrashReason::PitchHigh,
        measured.pitchHigh > limits.maxTouchdownPitchDegrees * DegreesToRadians,
        measured.pitchHigh / DegreesToRadians, limits.maxTouchdownPitchDegrees);
    SetCrashCondition(report, CrashReason::Heading,
        measured.heading > limits.maxTouchdownHeadingDegrees * DegreesToRadians,
        measured.heading / DegreesToRadians, limits.maxTouchdownHeadingDegrees);
}

/** @brief Height of a world point above the surface below it: the deck, or the sea off the deck. */
double HeightAboveSurface(Config const& config, Vec3 point) noexcept
{
    auto const local = DeckCoordinates(config.runway, point);
    if (OnLandingSurface(config.runway, local.north, local.east))
    {
        return local.up;
    }
    return point.up - config.runwayRandomization.seaHeightMeters;
}

/**
 * @brief Belly contact of an aircraft whose gear is not down and locked.
 *
 * The pinned models have contact points only at the wheels, and JSBSim applies no ground
 * force through a gear that is not locked down: the airframe would sink through the deck
 * unnoticed. The nominal wheel locations, fixed in the body, stand for the lowest airframe
 * points, so one of them reaching the surface is a contact.
 */
bool BellyContact(Config const& config, AircraftState const& aircraft) noexcept
{
    if (aircraft.gearPosition >= config.mission.gearDownMinimum)
    {
        return false;
    }
    for (auto const& wheel : aircraft.wheels)
    {
        if (HeightAboveSurface(config, wheel.point) <= 0)
        {
            return true;
        }
    }
    return false;
}
} // namespace

bool ContactDetected(Config const& config, AircraftState const& aircraft) noexcept
{
    if (aircraft.weightOnWheels || aircraft.structuralContact)
    {
        return true;
    }
    // Native JSBSim contacts use the finite deck and the sea outside it.
    // A tangent-plane height cannot override a valid physical contact sample.
    if (aircraft.wheelDataValid)
    {
        return BellyContact(config, aircraft);
    }
    // Geometric fallback: height of the CG above the deck, or above the sea off the deck.
    return HeightAboveSurface(config, aircraft.position) <= config.mission.contactHeightMeters;
}

bool WheelsInside(Config const& config, AircraftState const& aircraft) noexcept
{
    if (!aircraft.wheelDataValid)
    {
        return true;
    }
    for (auto const& wheel : aircraft.wheels)
    {
        auto const local = DeckCoordinates(config.runway, wheel.point);
        if (!OnLandingSurface(config.runway, local.north, local.east))
        {
            return false;
        }
    }
    return true;
}

bool AllWheelsDown(AircraftState const& aircraft) noexcept
{
    if (!aircraft.wheelDataValid)
    {
        return aircraft.weightOnWheels;
    }
    for (auto const& wheel : aircraft.wheels)
    {
        if (!wheel.onGround)
        {
            return false;
        }
    }
    return true;
}

CrashDiagnostic DiagnoseCrash(Config const& config, MissionState const& mission, Guidance const& guidance,
    AircraftState const& before, AircraftState const& after, bool contact) noexcept
{
    auto const& limits = config.mission;
    CrashDiagnostic report{};
    bool const finite = IsFinite(before) && IsFinite(after);
    SetCrashCondition(report, CrashReason::InvalidState, !finite);
    if (!finite)
    {
        return report;
    }
    // Episode limits, evaluated in every phase.
    SetCrashCondition(report, CrashReason::Distance, guidance.distance > limits.maxDistanceMeters, guidance.distance,
        limits.maxDistanceMeters);
    SetCrashCondition(report, CrashReason::Altitude, guidance.height > limits.maxAltitudeMeters, guidance.height,
        limits.maxAltitudeMeters);
    // Two ways to be lost, as shares of their limits.
    double const lost = std::max(mission.wrongWaySeconds / MaximumWrongWaySeconds,
        mission.setbackMeters / MaximumSetbackMeters);
    SetCrashCondition(report, CrashReason::Lost, lost > 1.0, lost, 1.0);
    // Surface limits, once on the ground.
    if (contact || mission.phase == Phase::Rollout)
    {
        SetCrashCondition(report, CrashReason::LandingArea,
            !OnLandingSurface(config.runway, guidance.along, guidance.cross));
        SetCrashCondition(report, CrashReason::WheelsOutside, !WheelsInside(config, after));
    }
    if (!contact)
    {
        return report;
    }
    // Touchdown limits, on every contact substep: they guard the ground roll too. Landing before the
    // last route gate is a shortcut, never a completed mission.
    SetCrashCondition(report, CrashReason::Gear, after.gearPosition < limits.gearDownMinimum,
        after.gearPosition, limits.gearDownMinimum);
    SetCrashCondition(report, CrashReason::StructuralContact, after.structuralContact);
    SetCrashCondition(report, CrashReason::NoWheelContact, !after.weightOnWheels);
    SetCrashCondition(report, CrashReason::RouteIncomplete, mission.nextGate < mission.route.count,
        static_cast<double>(mission.nextGate), static_cast<double>(mission.route.count));
    DiagnoseTouchdownLimits(report, limits, Measure(config.runway, before, after));
    return report;
}

bool OutsideLimits(CrashDiagnostic const& report) noexcept
{
    return report.Failed(CrashReason::Distance) || report.Failed(CrashReason::Altitude);
}

bool Crashed(CrashDiagnostic const& report) noexcept
{
    for (std::size_t index = 0; index < CrashReasonCount; ++index)
    {
        auto const reason = static_cast<CrashReason>(index);
        bool const episodeLimit = reason == CrashReason::Distance || reason == CrashReason::Altitude;
        if (!episodeLimit && report.Failed(reason))
        {
            return true;
        }
    }
    return false;
}
} // namespace ppo::examples::flight
