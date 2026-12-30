// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/threat.cpp
 * @brief Proximity of the two teams and risk to the defended objective.
 */
#include "threat.hpp"

#include <algorithm>
#include <limits>

namespace ppo::examples::cloudbreak {

double EngagementProximity(Team const& team, Team const& enemies, double range) noexcept
{
    if (!(range > 0.0))
    {
        return 0.0;
    }
    // Nearest pair of living opponents; without one it stays infinite and the result is 0.
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t enemy = 0; enemy < enemies.count; ++enemy)
    {
        if (!enemies.units[enemy].alive)
        {
            continue;
        }
        Vec3 const position = enemies.units[enemy].flight.position;
        for (std::size_t ally = 0; ally < team.count; ++ally)
        {
            if (team.units[ally].alive)
            {
                nearest = std::min(nearest, shared::math3d::Distance(position, team.units[ally].flight.position));
            }
        }
    }
    return std::clamp((2.0 * range - nearest) / range, 0.0, 1.0);
}

double ObjectiveThreatRisk(Unit const& enemy, Objective const& objective, double radius) noexcept
{
    if (!enemy.alive || !objective.present || !shared::world3d::Alive(objective.target))
    {
        return 0.0;
    }
    // Horizontal only: the threat radius is a circle on the ground, whatever the height.
    Vec3 toObjective = objective.target.position - enemy.flight.position;
    toObjective.z = 0.0;
    double const distance = shared::math3d::Norm(toObjective);
    if (distance <= radius)
    {
        return 1.0;
    }
    Vec3 velocity = enemy.flight.velocity;
    velocity.z = 0.0;
    // Speed towards the objective: the velocity projected on the direction to it, negative
    // when the enemy recedes.
    double const closing = shared::math3d::Dot(velocity, toObjective) / distance;
    // Outside the radius, combine proximity (attenuated when receding) and time to intrusion.
    double const activation = 2.5 * radius;
    // From 1 at the radius down to 0.25 at 2.5 radii, then nothing.
    double distanceRisk = 0.0;
    if (distance < activation)
    {
        distanceRisk = 0.25 + 0.75 * (1.0 - (distance - radius) / (activation - radius));
    }
    double const approach = closing > 0.0 ? 1.0 : 0.15;
    // Time to reach the radius at the present closing speed, on a horizon of 120 s.
    double timeRisk = 0.0;
    if (closing > 1.0)
    {
        timeRisk = 1.0 - std::clamp((distance - radius) / closing / 120.0, 0.0, 1.0);
    }
    return std::clamp(std::max(distanceRisk * approach, timeRisk), 0.0, 1.0);
}

} // namespace ppo::examples::cloudbreak
