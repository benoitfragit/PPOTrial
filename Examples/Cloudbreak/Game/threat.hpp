// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Game/threat.hpp
 * @brief Instantaneous threat measures shared by observations and rewards.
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
 * @param enemy Attacking aircraft.
 * @param objective Ground objective of the defending camp.
 * @param radius Threat radius in metres.
 * @return Risk in [0, 1], zero without a living attacker or a standing objective.
 */
double ObjectiveThreatRisk(Unit const& enemy, Objective const& objective, double radius) noexcept;

} // namespace ppo::examples::cloudbreak
