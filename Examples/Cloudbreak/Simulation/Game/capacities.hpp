// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/capacities.hpp
 * @brief Fixed capacities of a Cloudbreak game: every per-step buffer is sized by them.
 * @details AGENTS.md keeps 1..9 Blues and 0..10 Reds. Blues are the learned team; in
 * self-play the Reds are played by a frozen blue policy, which can fly at most MaximumBlues
 * aircraft. Fixed capacities let the state live in plain arrays: it is copied at every step and
 * the rules need no allocation.
 */
#pragma once

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief Largest learned (blue) team: the agent rows of task.json. */
inline constexpr std::size_t MaximumBlues = 9;
/** @brief Largest scripted red team. */
inline constexpr std::size_t MaximumReds = 10;
/** @brief Slots of a team's storage, whatever its camp. */
inline constexpr std::size_t TeamCapacity = MaximumReds;
/** @brief Aircraft of a red patrol: one leader and up to two wingmen. */
inline constexpr std::size_t PatrolSize = 3;
/**
 * @brief Aircraft of a blue patrol: the whole team, as in BlueDefense (one leader, every other
 *        Blue holds a place of the wedge behind it, one racetrack, decision 182). Up to three
 *        Blues this is the patrol of PatrolSize.
 */
inline constexpr std::size_t BluePatrolSize = MaximumBlues;
/** @brief Most patrols a team can have: ceil(TeamCapacity / PatrolSize), the size of every per-patrol array. */
inline constexpr std::size_t MaximumPatrols = (TeamCapacity + PatrolSize - 1) / PatrolSize;
/** @brief Hostile zones a stage can place. */
inline constexpr std::size_t MaximumZonePlaces = 4;
/** @brief Zones of a game: in self-play each placed zone also has its image, hostile to the other camp. */
inline constexpr std::size_t MaximumZones = 2 * MaximumZonePlaces;
/** @brief Bullets one aircraft can have in flight: a weapon's lifetime holds at most that many shots. */
inline constexpr std::size_t BulletsPerAircraft = 16;
/** @brief Bullets in flight in a game, both camps together. */
inline constexpr std::size_t MaximumBullets = (MaximumBlues + MaximumReds) * BulletsPerAircraft;
/** @brief Missiles in flight in a game: an aircraft has at most one of its own in flight. */
inline constexpr std::size_t MaximumMissiles = MaximumBlues + MaximumReds;

} // namespace ppo::examples::cloudbreak
