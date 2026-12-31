// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/spawn_config.hpp
 * @brief Reads "blueDefense" of a scenario (config/scenario.json): the teams and their placement.
 */
#pragma once

#include "spawn.hpp"

#include <nlohmann/json_fwd.hpp>

namespace ppo::examples::bluedefense {

/**
 * @brief Reads the "blueDefense" object of a scenario.
 * @details An unknown key is an error, as a missing one is, except "blueController", "objectiveSpawn" and its
 *          keys, "restrictedZones" and "oppositeObjective" of a zone, which may be left out.
 * @throws std::runtime_error naming the key and its value, such as
 *         `blueDefense.redTeam.activeCount: 11 is not from 0 to 10`.
 */
SpawnSettings ParseSpawnSettings(nlohmann::json const& blueDefense);

} // namespace ppo::examples::bluedefense
