// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World3D/src/world3d.cpp
 * @brief Arena, zone and objective predicates, and the ray queries of the sensors.
 */
#include "world3d.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::shared::world3d {
namespace {

/**
 * @brief Distance along one axis of a ray to the face it moves towards.
 * @param position, direction Coordinate and direction component along the axis.
 * @param low, high The two faces of the axis.
 * @return The distance, or +infinity when the ray does not move along this axis.
 */
double AxisExitDistance(double position, double direction, double low, double high) noexcept
{
    if (direction > 0.0)
    {
        return (high - position) / direction;
    }
    if (direction < 0.0)
    {
        return (low - position) / direction;
    }
    return HUGE_VAL;
}

/**
 * @brief Smallest non-negative root of |offset + t direction|^2 = radius^2.
 * @param offsetSquared Squared length of the ray origin minus the centre (the components the shape constrains).
 * @param quadratic direction . direction over the same components.
 * @param linear offset . direction over the same components.
 * @param radius Radius of the circle or sphere.
 * @return The distance, 0 when the origin is inside, or a negative number without intersection.
 */
double FirstCircleCrossing(double offsetSquared, double quadratic, double linear, double radius) noexcept
{
    constexpr double NoIntersection = -1.0;
    double const constant = offsetSquared - radius * radius;
    if (constant <= 0.0)
    {
        return 0.0;
    }
    if (quadratic <= 0.0)
    {
        return NoIntersection;
    }
    double const discriminant = linear * linear - quadratic * constant;
    if (discriminant < 0.0)
    {
        return NoIntersection;
    }
    // Outside the shape: both roots have the sign of -linear, the nearest is the smaller one.
    double const distance = (-linear - std::sqrt(discriminant)) / quadratic;
    if (distance < 0.0)
    {
        return NoIntersection;
    }
    return distance;
}

/** @brief `distance` when it is a hit within range, else `maximumRange`. */
double WithinRange(double distance, double maximumRange) noexcept
{
    if (distance < 0.0 || distance > maximumRange)
    {
        return maximumRange;
    }
    return distance;
}

} // namespace

Side Opponent(Side side) noexcept
{
    if (side == Side::Blue)
    {
        return Side::Red;
    }
    return Side::Blue;
}

Vec3 PlaceForSide(Vec3 blueLayoutPoint, Side side) noexcept
{
    if (side == Side::Red)
    {
        return math3d::HalfTurn(blueLayoutPoint);
    }
    return blueLayoutPoint;
}

double HeadingForSide(double blueLayoutHeading, Side side) noexcept
{
    if (side == Side::Red)
    {
        return math3d::HalfTurnHeading(blueLayoutHeading);
    }
    return math3d::WrapAngle(blueLayoutHeading);
}

bool IsValid(Arena const& arena) noexcept
{
    return std::isfinite(arena.halfNorth) && std::isfinite(arena.halfEast) && std::isfinite(arena.floor)
        && std::isfinite(arena.ceiling) && arena.halfNorth > 0.0 && arena.halfEast > 0.0
        && arena.ceiling > arena.floor;
}

bool Contains(Arena const& arena, Vec3 point) noexcept
{
    return Clearance(arena, point) >= 0.0;
}

double Clearance(Arena const& arena, Vec3 point) noexcept
{
    double const below = point.z - arena.floor;
    double const above = arena.ceiling - point.z;
    if (!arena.walls)
    {
        return std::min(below, above);
    }
    double const north = arena.halfNorth - std::abs(point.x);
    double const east = arena.halfEast - std::abs(point.y);
    return std::min({north, east, below, above});
}

bool Contains(CylinderZone const& zone, Vec3 point) noexcept
{
    return std::hypot(point.x - zone.north, point.y - zone.east) <= zone.radius;
}

double NormalizedDepth(CylinderZone const& zone, Vec3 point) noexcept
{
    if (zone.radius <= 0.0)
    {
        return 0.0;
    }
    double const fromAxis = std::hypot(point.x - zone.north, point.y - zone.east);
    return std::clamp((zone.radius - fromAxis) / zone.radius, 0.0, 1.0);
}

CylinderZone MirroredZone(CylinderZone const& zone) noexcept
{
    return {-zone.north, -zone.east, zone.radius, Opponent(zone.hostileTo)};
}

bool Alive(GroundObjective const& objective) noexcept
{
    return objective.hitPoints > 0;
}

double DamageShare(GroundObjective const& objective) noexcept
{
    if (objective.maximumHitPoints <= 0)
    {
        return 0.0;
    }
    int const lost = objective.maximumHitPoints - objective.hitPoints;
    return std::clamp(static_cast<double>(lost) / static_cast<double>(objective.maximumHitPoints), 0.0, 1.0);
}

double RayToArenaLimit(Arena const& arena, Vec3 origin, Vec3 direction, double maximumRange) noexcept
{
    if (!Contains(arena, origin))
    {
        return 0.0;
    }
    // From inside a box the ray leaves by the nearest of the faces it moves towards.
    double const vertical = AxisExitDistance(origin.z, direction.z, arena.floor, arena.ceiling);
    if (!arena.walls)
    {
        return std::min(vertical, maximumRange);
    }
    double const north = AxisExitDistance(origin.x, direction.x, -arena.halfNorth, arena.halfNorth);
    double const east = AxisExitDistance(origin.y, direction.y, -arena.halfEast, arena.halfEast);
    return std::min({north, east, vertical, maximumRange});
}

double RayToCylinder(CylinderZone const& zone, Vec3 origin, Vec3 direction, double maximumRange) noexcept
{
    // A vertical cylinder constrains the horizontal components only.
    double const offsetNorth = origin.x - zone.north;
    double const offsetEast = origin.y - zone.east;
    double const distance = FirstCircleCrossing(offsetNorth * offsetNorth + offsetEast * offsetEast,
        direction.x * direction.x + direction.y * direction.y,
        offsetNorth * direction.x + offsetEast * direction.y, zone.radius);
    return WithinRange(distance, maximumRange);
}

double RayToSphere(Vec3 center, double radius, Vec3 origin, Vec3 direction, double maximumRange) noexcept
{
    Vec3 const offset = origin - center;
    double const distance = FirstCircleCrossing(math3d::Dot(offset, offset), math3d::Dot(direction, direction),
        math3d::Dot(offset, direction), radius);
    return WithinRange(distance, maximumRange);
}

} // namespace ppo::shared::world3d
