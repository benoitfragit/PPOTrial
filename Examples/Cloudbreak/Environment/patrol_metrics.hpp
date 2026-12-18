/**
 * @file patrol_metrics.hpp
 * @brief What the wingmen actually fly, independent of lap credit and episode outcome.
 */
#pragma once

#include "rewards.hpp"
#include "rules.hpp"

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief Counts per live wingman decision, before movement or leader succession. */
struct PatrolMetrics final
{
    std::size_t decisions = 0;
    std::size_t nearSlot = 0;
    double distanceSum = 0.0;
    std::size_t lowBelowSlot = 0;
    std::size_t descentRequested = 0;
    std::size_t descending = 0;

    /**
     * @brief Sample the same place and distance scale as FormationKeeping.
     * @details Compare the new goal with the vertical motion at decision time.
     * The latter still reflects earlier commands, not the response to this one.
     */
    void Observe(GameState const& state, TeamCommands const& commands, PatrolSettings const& patrol,
        RewardSettings const& rewards) noexcept
    {
        if (state.mission != Mission::Patrol)
        {
            return;
        }
        Team const& team = state.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            auto const place = WedgePlace(team, slot, patrol);
            if (!place)
            {
                continue;
            }
            auto const& flight = team.units[slot].flight;
            double const distance = shared::math3d::Distance(flight.position, *place);
            ++decisions;
            distanceSum += distance;
            nearSlot += distance <= rewards.formationScale ? 1 : 0;
            // The altitude band is absolute. The wedge is in the game world's tangent plane.
            if (flight.altitude < rewards.altitudeBand.minimum && flight.position.z < place->z)
            {
                ++lowBelowSlot;
                descentRequested += commands[slot].goal.climbAngle < 0.0 ? 1 : 0;
                descending += flight.localVelocity.z < 0.0 ? 1 : 0;
            }
        }
    }
};

} // namespace ppo::examples::cloudbreak
