// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/threat.hpp
 * @brief Instantaneous threat measures of the game, read by the observations and the rewards.
 * @details Pure functions of the state at one instant: nothing is remembered. ObjectiveThreatRisk
 * feeds the copilot's `team.pressure` observation and the objective rewards, so that both speak
 * of the same danger; EngagementProximity weighs how much the rewards still ask for formation
 * in a fight (Rewards, CooperationWeight).
 */
#pragma once

#include "state.hpp"

namespace ppo::examples::cloudbreak {

/**
 * @brief How close the nearest pair of living opponents is in three dimensions.
 * @param team Defenders.
 * @param enemies Opposing aircraft.
 * @param range Missile lock range of the observer, in metres.
 * @return 1 within range, decreasing linearly to 0 at twice the range. Zero without a pair.
 */
double EngagementProximity(Team const& team, Team const& enemies, double range) noexcept;

/**
 * @brief BlueDefense risk from one enemy, using horizontal distance and time to intrusion.
 * @details With R = radius, d the horizontal distance to the objective and c the closing speed
 * (the horizontal velocity towards the objective, m/s):
 *
 *     d <= R                 risk = 1
 *     otherwise              risk = max(distanceRisk * approach, timeRisk)
 *     distanceRisk           0.25 + 0.75 * (1 - (d - R) / (1.5 R))   for d < 2.5 R, else 0
 *     approach               1 when c > 0, else 0.15
 *     timeRisk               1 - clamp((d - R) / c / 120 s, 0, 1)    for c > 1 m/s, else 0
 *
 * The distance term sees an enemy that is near but not yet closing fast; the time term sees a
 * fast one while it is still far. The maximum keeps whichever is more urgent. A receding enemy
 * keeps a small part of its distance risk. The distance term steps from 0 to 0.25 at 2.5 R.
 * Height is ignored.
 * @param enemy Attacking aircraft.
 * @param objective Ground objective of the defending camp.
 * @param radius Threat radius in metres.
 * @return Risk in [0, 1], zero without a living attacker or a standing objective.
 */
double ObjectiveThreatRisk(Unit const& enemy, Objective const& objective, double radius) noexcept;

} // namespace ppo::examples::cloudbreak
