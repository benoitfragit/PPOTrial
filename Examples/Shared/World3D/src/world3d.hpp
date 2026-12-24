// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World3D/src/world3d.hpp
 * @brief The static 3D world of a two-camp game: camps, arena, zones, ground objectives,
 *        and the ray queries a sensor asks of them.
 * @details World frame of Math3D: (north, east, up) in metres, origin at the centre of the
 * arena, on the ground. The red camp is the image of the blue camp by the half turn about
 * the vertical axis through the origin (math3d::HalfTurn). Nothing here knows an aircraft
 * model, a rule of a game or a learner.
 */
#pragma once

#include "math3d.hpp"

#include <cstdint>

namespace ppo::shared::world3d {

using math3d::Vec3;

/** @brief The two camps. */
enum class Side : std::uint8_t
{
    Blue,
    Red,
};

/** @brief The other camp. */
Side Opponent(Side side) noexcept;

/** @brief A point of the blue camp's layout, placed for `side`: itself for blue, its half turn for red. */
Vec3 PlaceForSide(Vec3 blueLayoutPoint, Side side) noexcept;
/** @brief A heading of the blue camp's layout, turned for `side`. */
double HeadingForSide(double blueLayoutHeading, Side side) noexcept;

/**
 * @brief A box centred on the origin: side walls, a floor and a ceiling. Without walls, only
 *        the floor and the ceiling bound it: free flight, its extents only place things in it.
 */
struct Arena final
{
    /** @brief Half extent along north and along east, in metres. */
    double halfNorth{};
    double halfEast{}; /**< Half extent along east, metres. */
    /** @brief Lowest and highest allowed heights, in metres. */
    double floor{};
    double ceiling{}; /**< Highest allowed height, metres. */
    /** @brief Whether the side walls bound the arena. */
    bool walls = true;
};

/** @brief Whether the arena has positive extents and a ceiling above its floor. */
bool IsValid(Arena const& arena) noexcept;
/** @brief Whether a point is inside the arena (its limits included); the third component is its height. */
bool Contains(Arena const& arena, Vec3 point) noexcept;
/** @brief Distance from a point to the nearest limit (the walls when there are some); negative once outside. */
double Clearance(Arena const& arena, Vec3 point) noexcept;

/** @brief A vertical cylinder over the whole height, hostile to one camp. */
struct CylinderZone final
{
    double north{}; /**< Axis of the cylinder, north, metres. */
    double east{}; /**< Axis of the cylinder, east, metres. */
    double radius{}; /**< Radius, metres. */
    Side hostileTo = Side::Blue; /**< Camp that the zone harms. */
};

/** @brief Whether a point is inside the cylinder, whatever its height. */
bool Contains(CylinderZone const& zone, Vec3 point) noexcept;
/** @brief Depth of a point in the cylinder, 0 on its edge or outside, 1 on its axis. */
double NormalizedDepth(CylinderZone const& zone, Vec3 point) noexcept;
/** @brief The zone of the other camp: its half turn, hostile to the opponent. */
CylinderZone MirroredZone(CylinderZone const& zone) noexcept;

/** @brief A target on the ground, destroyed by hits only. */
struct GroundObjective final
{
    Vec3 position{}; /**< Centre, world frame, metres. */
    /** @brief Radius of the sphere a projectile must cross to hit, in metres. */
    double hitRadius{};
    int hitPoints{}; /**< Hit points left. */
    int maximumHitPoints{}; /**< Hit points when intact. */
};

/** @brief Whether the objective still has hit points. */
bool Alive(GroundObjective const& objective) noexcept;
/** @brief Share of the hit points lost, in [0, 1] (0 for an objective without hit points). */
double DamageShare(GroundObjective const& objective) noexcept;

/**
 * @brief Distance along a ray, from inside the arena, to the limit it leaves by.
 * @param arena Box to leave.
 * @param origin Start of the ray, world frame.
 * @param direction Unit world direction.
 * @param maximumRange Length of the ray, in metres.
 * @return The distance, at most `maximumRange`; 0 when the origin is already outside.
 */
double RayToArenaLimit(Arena const& arena, Vec3 origin, Vec3 direction, double maximumRange) noexcept;
/**
 * @brief Distance along a ray to a vertical cylinder's wall.
 * @return The distance, at most `maximumRange`; 0 when the origin is inside the cylinder.
 */
double RayToCylinder(CylinderZone const& zone, Vec3 origin, Vec3 direction, double maximumRange) noexcept;
/**
 * @brief Distance along a ray to a sphere.
 * @return The distance, at most `maximumRange`; 0 when the origin is inside the sphere.
 */
double RayToSphere(Vec3 center, double radius, Vec3 origin, Vec3 direction, double maximumRange) noexcept;

} // namespace ppo::shared::world3d
