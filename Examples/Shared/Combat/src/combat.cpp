// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Combat/src/combat.cpp
 * @brief Segment against spheres, with the ray queries of World3D.
 */
#include "combat.hpp"

namespace ppo::shared::combat {

int FirstSphereHit(Vec3 from, Vec3 to, HitSphere const* spheres, std::size_t count) noexcept
{
    Vec3 const path = to - from;
    double const length = math3d::Norm(path);
    if (length <= 0.0)
    {
        return NoHit;
    }
    Vec3 const direction = path * (1.0 / length);
    int first = NoHit;
    double nearest = length;
    for (std::size_t index = 0; index < count; ++index)
    {
        // RayToSphere answers the range it was given when the ray misses: only a strictly
        // nearer distance is a hit, and a nearer one replaces the hit found so far.
        double const distance = world3d::RayToSphere(spheres[index].center, spheres[index].radius, from, direction, nearest);
        if (distance < nearest)
        {
            nearest = distance;
            first = static_cast<int>(index);
        }
    }
    return first;
}

int ZoneHazardDamage(double& exposure, bool inside, double step, double interval) noexcept
{
    if (!inside || interval <= 0.0)
    {
        exposure = 0.0;
        return 0;
    }
    // A step counted in binary may fall a hair short of the interval it adds up to.
    constexpr double Tolerance = 1e-9;
    exposure += step;
    int lost = 0;
    while (exposure + Tolerance >= interval)
    {
        exposure -= interval;
        ++lost;
    }
    return lost;
}

} // namespace ppo::shared::combat
