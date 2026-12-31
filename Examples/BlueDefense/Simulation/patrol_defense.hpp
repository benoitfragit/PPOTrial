// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/patrol_defense.hpp
 * @brief How dangerous a red is for the objective.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace ppo::examples::bluedefense::defenders {

/**
 * @brief Configurable, stateless assessment of hostile pressure.
 */
struct DefenseSettings final
{
    float activationRisk{0.25F};
    float deactivationRisk{0.10F};
    float activationDistanceMeters{90000.F};
    float deactivationDistanceMeters{110000.F};
    float protectedRadiusMeters{10000.F};
    float timeToIntrusionSeconds{300.F};
    float teammateThreatDistanceMeters{30000.F};
};

/**
 * @brief Minimal kinematic track consumed by stateless threat assessment.
 */
struct DefenseTrack final
{
    float north{};
    float east{};
    float heading{};
    float speed{};
    bool available{};
};

/**
 * @brief Checks the risk thresholds and the order of the inner and outer distances.
 * @param settings Candidate settings.
 * @return The first invalid field, a key of "patrol.defense" in config/patrol.json, or null.
 */
inline char const* InvalidField(DefenseSettings const& settings) noexcept
{
    auto const positive = [](float const value) { return std::isfinite(value) && value > 0.F; };
    if (!positive(settings.activationRisk) || settings.activationRisk > 1.F) return "activationRisk";
    if (!std::isfinite(settings.deactivationRisk) || settings.deactivationRisk < 0.F
        || settings.deactivationRisk >= settings.activationRisk)
        return "deactivationRisk";
    if (!positive(settings.activationDistanceMeters)) return "activationDistanceMeters";
    if (!positive(settings.deactivationDistanceMeters)
        || settings.deactivationDistanceMeters <= settings.activationDistanceMeters)
        return "deactivationDistanceMeters";
    if (!positive(settings.protectedRadiusMeters)
        || settings.protectedRadiusMeters >= settings.activationDistanceMeters)
        return "protectedRadiusMeters";
    if (!positive(settings.timeToIntrusionSeconds)) return "timeToIntrusionSeconds";
    if (!positive(settings.teammateThreatDistanceMeters)) return "teammateThreatDistanceMeters";
    return nullptr;
}

/** @brief Whether every value can be applied. */
inline bool Valid(DefenseSettings const& settings) noexcept
{
    return InvalidField(settings) == nullptr;
}

namespace patrol_defense_detail {

/** @brief The value brought back into [0, 1]. */
inline float Clamp01(float value) noexcept
{
    return std::max(0.F, std::min(value, 1.F));
}

inline float Distance(DefenseTrack const& first,
                      DefenseTrack const& second) noexcept
{
    return std::hypot(first.north - second.north,
                      first.east - second.east);
}

/** @brief North and east components of the velocity. */
inline std::array<float, 2> Velocity(DefenseTrack const& track) noexcept
{
    return {track.speed * std::cos(track.heading),
            track.speed * std::sin(track.heading)};
}

/** @brief Speed at which the two mobiles come closer; negative when they move apart. */
inline float ClosingSpeed(DefenseTrack const& source,
                          DefenseTrack const& target) noexcept
{
    float const north = target.north - source.north;
    float const east = target.east - source.east;
    float const distance = std::max(std::hypot(north, east), 1.F);
    auto const sourceVelocity = Velocity(source);
    auto const targetVelocity = Velocity(target);
    return ((sourceVelocity[0] - targetVelocity[0]) * north
          + (sourceVelocity[1] - targetVelocity[1]) * east) / distance;
}

} // namespace patrol_defense_detail

/**
 * @brief Scores objective danger from one red mobile without assuming a
 *        fixed number of blue defenders.
 * @return Risk in [0, 1] including distance, closing velocity and
 *         time-to-intrusion inside the configured protection radius.
 */
inline float ObjectiveThreatRisk(DefenseSettings const& settings,
                                 DefenseTrack const& attacker,
                                 DefenseTrack const& objective) noexcept
{
    using namespace patrol_defense_detail;
    if (!attacker.available)
        return 0.F;
    float const objectiveDistance = Distance(attacker, objective);
    float const objectiveClosing = ClosingSpeed(attacker, objective);
    float const penetration = Clamp01(
        (settings.protectedRadiusMeters - objectiveDistance)
            / settings.protectedRadiusMeters);
    float distanceRisk = 0.F;
    if (objectiveDistance <= settings.activationDistanceMeters)
    {
        float const proximity = 1.F - Clamp01(
            (objectiveDistance - settings.protectedRadiusMeters)
                / (settings.activationDistanceMeters
                   - settings.protectedRadiusMeters));
        distanceRisk = settings.activationRisk
            + (1.F - settings.activationRisk) * proximity;
    }
    else if (objectiveDistance < settings.deactivationDistanceMeters)
    {
        float const outerProximity = 1.F - Clamp01(
            (objectiveDistance - settings.activationDistanceMeters)
                / (settings.deactivationDistanceMeters
                   - settings.activationDistanceMeters));
        distanceRisk = settings.deactivationRisk * outerProximity;
    }
    float const approachFactor = objectiveClosing > 0.F ? 1.F : 0.15F;
    float timeRisk = 0.F;
    if (objectiveClosing > 1.F)
    {
        float const timeToIntrusion = std::max(
            objectiveDistance - settings.protectedRadiusMeters, 0.F)
            / objectiveClosing;
        timeRisk = 1.F - Clamp01(
            timeToIntrusion / settings.timeToIntrusionSeconds);
    }
    float const objectiveRisk = std::max(
        penetration, std::max(distanceRisk * approachFactor, timeRisk));
    return objectiveDistance <= settings.protectedRadiusMeters
        ? 1.F : Clamp01(objectiveRisk);
}

} // namespace ppo::examples::bluedefense::defenders
