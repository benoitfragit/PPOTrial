// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Observation/observation.hpp
 * @brief What a pilot observes: the groups of task.json, from the point of view of a camp.
 * @details The observation is a function of the game state, the observing unit and the
 * settings; it reads no reward and no learner. Its layout is the one ppokit-codegen
 * generates from task.json (contract cloudbreak@9): every group exists at every stage, and
 * what a stage does not have (enemies, objectives, zones) is masked, never removed.
 *
 * - Physical quantities are normalized on their domain with a soft saturation (ObsNorm),
 *   never clamped.
 * - Relative positions and velocities, and the lidar's rays, are in the observer's heading
 *   frame: level, forward along its heading, right, up the vertical. The copilot observes no
 *   bank or pitch, so nothing it reads turns with them.
 * - Camp symmetry: absolute quantities (place in the arena, heading) are expressed in the
 *   observer's camp layout, so a Red observes exactly what a Blue observes in the game
 *   turned by half a turn about the vertical axis.
 *
 * An absent or lost unit observes zeros. Observe allocates nothing.
 */
#pragma once

#include "game.hpp"
#include "lidar3d.hpp"
#include "state.hpp"

#include <cstddef>
#include <memory>

namespace ppo::examples::cloudbreak {

/** @brief Values of one unit's observation (task.json). */
std::size_t ObservationSize() noexcept;

class Observer final
{
public:
    /**
     * @param settings Settings of the game (domains, scales, lidar).
     * @throws std::invalid_argument when the lidar of the settings does not have the number of
     *         rays task.json declares.
     */
    explicit Observer(std::shared_ptr<GameSettings const> settings);

    /**
     * @brief Writes the observation of unit `slot` of camp `side`.
     * @param observation Receives ObservationSize() finite values.
     */
    void Observe(GameState const& state, Side side, std::size_t slot, float* observation) const noexcept;

    /**
     * @brief Scans the lidar of unit `slot` of camp `side`: arena limits, the zones hostile
     *        to its camp and the safety spheres of its living teammates.
     * @param ranges Receives one value in [0, 1] per ray.
     */
    void ScanLidar(GameState const& state, Side side, std::size_t slot, float* ranges) const noexcept;

    std::size_t LidarRays() const noexcept { return lidar_.RayCount(); }
    GameSettings const& Settings() const noexcept { return *settings_; }

private:
    std::shared_ptr<GameSettings const> settings_;
    shared::sensors3d::Lidar3D lidar_;
};

} // namespace ppo::examples::cloudbreak
