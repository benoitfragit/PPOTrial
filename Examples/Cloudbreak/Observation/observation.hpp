// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Observation/observation.hpp
 * @brief What a copilot observes: the groups of task.json, from the point of view of a camp.
 *        (What a pilot observes is in FlightControl/pilot_observation.hpp.)
 * @details The observation is a function of the game state, the observing unit and the
 * settings; it reads no reward and no learner. Its layout is the one ppokit-codegen
 * generates from task.json (contract cloudbreak@9): every group exists at every stage, and
 * what a stage does not have (enemies, objectives, zones) is masked, never removed.
 *
 * - Speeds, heights and errors are normalized with a soft saturation (ObsNorm), never clamped.
 *   The place of an object keeps its direction; its distance is compressed, without a limit.
 * - Relative positions and velocities, and the lidar's rays, are in the observer's heading
 *   frame: level, forward along its heading, right, up the vertical. The copilot observes no
 *   bank or pitch, so nothing it reads turns with them.
 * - Camp symmetry: absolute quantities (place in the arena, heading) are expressed in the
 *   observer's camp layout, so a Red observes exactly what a Blue observes in the game
 *   turned by half a turn about the vertical axis.
 *
 * An absent or lost unit observes zeros. Observe allocates nothing.
 *
 * | Group      | Values   | Question it answers                                              |
 * |------------|----------|------------------------------------------------------------------|
 * | flight     | 7        | How fast, how high, climbing or not, which way, where            |
 * | self       | 8        | My damage, the goal my pilot is flying, my missiles, am I chased |
 * | patrol     | 22       | My role, the racetrack, the lap, my place in the wedge           |
 * | clock      | 1        | Share of the time left (reaching the limit is paid for)          |
 * | team       | 3        | Mates and enemies alive, threat to our objective                 |
 * | mates      | 8 x 10   | Each living teammate                                             |
 * | enemies    | 10 x 11  | Each living enemy                                                |
 * | objectives | 2 x 7    | Ours, then theirs                                                |
 * | lidar      | 16 x 8   | Free distance around: limits, hostile zones, teammates           |
 *
 * How the network reads the entity groups (projects/Cloudbreak/network.json): one encoder per
 * kind, shared by all the entities of that kind, then pools over the present ones (mean and
 * maximum, and an attention for the mates and the enemies). The slot an enemy sits in therefore
 * carries no meaning, a lost one only leaves the pools, and one policy serves every team size of
 * the curriculum.
 *
 * The centralised critic of MAPPO has no observation of its own to write here. PPOKit builds
 * its input from the actor's encoded features of every member of the team (network.json
 * "team_critic"): the member's own row, the mean and the maximum over the living members, and
 * how many there are. Its size does not depend on the size of the team or on the order of the
 * slots. It serves in training only: in flight, each actor decides on its own observation.
 *
 * What a reward pays for should be readable here. When the point a leader is paid to fly to was
 * missing, two leaders in the same pose on two racetracks read the same values and were paid
 * for headings 17 degrees apart (decision 179).
 *
 * Read next: observation.cpp (each group), rewards.hpp (what is paid), threat.hpp (pressure).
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

/**
 * @brief Writes observations of any unit of either camp.
 * @details It keeps no memory of the game: the same state gives the same values, whoever asks
 *          and in whatever order. A const object may serve several threads.
 */
class Observer final
{
public:
    /**
     * @brief Prepares the lidar's rays.
     * @param settings Settings of the game (domains, scales, lidar).
     * @throws std::invalid_argument when the lidar of the settings does not have the number of
     *         rays task.json declares.
     */
    explicit Observer(std::shared_ptr<GameSettings const> settings);

    /**
     * @brief Writes the observation of unit `slot` of camp `side`.
     * @param state The game.
     * @param side Camp of the observer; a frozen copy of the Blue policy observes as a Red.
     * @param slot Place of the observer in its team.
     * @param observation Receives ObservationSize() finite values.
     */
    void Observe(GameState const& state, Side side, std::size_t slot, float* observation) const noexcept;

    /**
     * @brief Scans the lidar of unit `slot` of camp `side`: arena limits, the zones hostile
     *        to its camp and the safety spheres of its living teammates.
     * @details Enemies and missiles are not in the scene: enemies have their own group, and a
     *          missile only sets the warning of the unit it chases.
     * @param state The game.
     * @param side Camp of the scanning unit.
     * @param slot Place of the unit in its team; it must be living.
     * @param ranges Receives one value in [0, 1] per ray.
     */
    void ScanLidar(GameState const& state, Side side, std::size_t slot, float* ranges) const noexcept;

    /** @brief Number of rays of the lidar, task.json's `observation.lidar`. */
    std::size_t LidarRays() const noexcept { return lidar_.RayCount(); }
    /** @brief The settings the observations are scaled with. */
    GameSettings const& Settings() const noexcept { return *settings_; }

private:
    /** @brief Domains, scales and rules of the game. */
    std::shared_ptr<GameSettings const> settings_;
    /** @brief The directions of the rays, computed once. */
    shared::sensors3d::Lidar3D lidar_;
};

} // namespace ppo::examples::cloudbreak
