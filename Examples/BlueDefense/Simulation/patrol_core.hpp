// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/patrol_core.hpp
 * @brief The mobiles, the parameters and the reward channels of config/patrol.json.
 */
#pragma once

// Deterministic 2D patrol and protection domain used by the blue MAPPO team.
// Coordinates: north x / east y, metres; heading 0 towards north.
// No dependencies on EnTT, a renderer, or RLtools in this domain layer.
#include "patrol_geometry.hpp"
#include "patrol_defense.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace ppo::examples::bluedefense::defenders {

constexpr float kPi = 3.14159265358979323846F;

/** @brief What a step of the patrol depends on: world, vehicle, safety distances, defense and racetrack. */
struct Parameters
{
    float halfNorth = 22329.375F;
    float halfEast = 35727.F;
    float dt = 0.2F;
    float cruiseSpeed = 700.F;
    float maxSpeed = 700.F;
    float maxAcceleration = 600.F;
    float maxRotationRate = 0.70000059604645F;
    std::size_t episodeSteps = 4096;
    float collisionDistance = 1000.F;
    float cautionDistance = 2000.F;
    float hardBoundaryScale = 2.F;
    float formationErrorWeight = 0.40F;
    float formationTolerance = 0.10F;
    float controlEffortWeight = 0.002F;
    DefenseSettings defense{};
    PatrolGeometry geometry{};
};

/** @brief Whether every parameter is finite and in its range. */
inline bool Valid(Parameters const& p) noexcept
{
    return std::isfinite(p.halfNorth) && std::isfinite(p.halfEast)
        && std::isfinite(p.dt) && std::isfinite(p.cruiseSpeed)
        && std::isfinite(p.maxSpeed) && std::isfinite(p.maxAcceleration)
        && std::isfinite(p.maxRotationRate)
        && p.halfNorth > 1000.F && p.halfEast > 1000.F
        && p.dt > 0.F && p.dt <= 1.F && p.cruiseSpeed > 0.F
        && p.maxSpeed >= p.cruiseSpeed && p.maxAcceleration > 0.F
        && p.maxRotationRate > 0.F && p.episodeSteps > 0U
        && std::isfinite(p.collisionDistance) && p.collisionDistance > 0.F
        && std::isfinite(p.cautionDistance)
        && p.cautionDistance > p.collisionDistance
        && std::isfinite(p.hardBoundaryScale) && p.hardBoundaryScale > 1.F
        && std::isfinite(p.formationErrorWeight)
        && p.formationErrorWeight >= 0.F
        && std::isfinite(p.formationTolerance)
        && p.formationTolerance >= 0.F
        && std::isfinite(p.controlEffortWeight)
        && p.controlEffortWeight >= 0.F
        && Valid(p.defense)
        && p.geometry.length > p.geometry.width
        && p.geometry.width > 0.F
        && p.geometry.separationDistance > p.collisionDistance
        && p.geometry.separationAngle > 0.F
        && p.geometry.separationAngle < 0.5F * kPi
        && std::abs(p.geometry.direction) == 1;
}

inline float Clamp(float x, float a, float b) noexcept
{
    return std::max(a, std::min(x, b));
}

/** @brief A blue or a red: place, heading, speed and turn rate; not available before its arrival or once lost. */
struct Mobile
{
    float north, east;
    float heading, speed;
    float turnRate;
    bool available;
};

/** @brief A pose on the racetrack and its phase. */
struct Reference
{
    float north = 0.F, east = 0.F;
    float heading = 0.F, phase = 0.F;
};

/**
 * @brief Returns the leader's long-axis racetrack reference.
 * @param p Valid patrol and world parameters.
 * @param distance Team arclength travelled on the circuit in metres.
 * @return Reference pose and progress information.
 */
inline Reference PatrolReference(Parameters const& p, float distance) noexcept
{
    PatrolCurvePose const pose = EvaluatePatrolCurve(
        p.geometry, distance);
    return {pose.north, pose.east, pose.heading, pose.phase};
}

/** @brief A blue that flies on its reference at cruise speed. */
inline Mobile OnReference(Parameters const& p, Reference const& ref) noexcept
{
    return {ref.north, ref.east, ref.heading, p.cruiseSpeed, 0.F, true};
}

/**
 * @brief The channels weighted by rewards.weights in config/patrol.json; the controller gives
 *        these weights to its GeneralizedRewardChannel.
 */
enum class RewardChannel : std::size_t
{
    PatrolTracking,
    FormationSafety,
    ControlEffort,
    ZoneProtection,
    Interception,
    MissionOutcome,
    Timeout,
    Count
};

constexpr std::size_t kRewardChannelCount =
    static_cast<std::size_t>(RewardChannel::Count);

constexpr std::array<char const*, kRewardChannelCount> kRewardChannelNames{
    "Patrol tracking",
    "Formation safety",
    "Control effort",
    "Zone protection",
    "Interception",
    "Mission outcome",
    "Timeout"
};

using RewardValues = std::array<float, kRewardChannelCount>;

} // namespace ppo::examples::bluedefense::defenders
