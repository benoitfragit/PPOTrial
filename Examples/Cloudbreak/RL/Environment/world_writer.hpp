// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Environment/world_writer.hpp
 * @brief Writes the world ports of task.json from the game state, for the observers.
 * @details The learner never reads these rows: they are what the Visualiseur shows. The
 * layout is RL/Environment/world_ports.hpp.
 */
#pragma once

#include "lidar3d.hpp"
#include "observation.hpp"
#include "state.hpp"

namespace ppo::examples::cloudbreak {

/**
 * @brief Writes the world rows of every blue slot: the scene in the first, each Blue's lidar in its own.
 * @param state State shown, after the step or the reset.
 * @param observer Scans the lidar of the row's Blue.
 * @param lidar Grid of that lidar, which the rows carry for the Visualiseur.
 * @param world Receives MaximumBlues rows of world::RowValues values.
 */
void WriteWorldRows(GameState const& state, Observer const& observer, shared::sensors3d::LidarSettings const& lidar,
    float* world) noexcept;

} // namespace ppo::examples::cloudbreak
