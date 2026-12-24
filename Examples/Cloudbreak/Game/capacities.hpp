// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Game/capacities.hpp
 * @brief Fixed capacities of a Cloudbreak game: every per-step buffer is sized by them.
 * @details AGENTS.md keeps 1..9 Blues and 0..10 Reds. Blues are the learned team; in
 * self-play the Reds are played by a frozen blue policy and are at most as many as the Blues.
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
/** @brief Patrols of the largest team: ceil(TeamCapacity / PatrolSize). */
inline constexpr std::size_t MaximumPatrols = (TeamCapacity + PatrolSize - 1) / PatrolSize;
/** @brief Hostile zones a stage can place, and zones of a game once each has its image for the other camp. */
inline constexpr std::size_t MaximumZonePlaces = 4;
inline constexpr std::size_t MaximumZones = 2 * MaximumZonePlaces;
/** @brief Bullets one aircraft can have in flight: a weapon's lifetime holds at most that many shots. */
inline constexpr std::size_t BulletsPerAircraft = 16;
/** @brief Bullets in flight in a game, both camps together. */
inline constexpr std::size_t MaximumBullets = (MaximumBlues + MaximumReds) * BulletsPerAircraft;
/** @brief Missiles in flight in a game: an aircraft has at most one of its own in flight. */
inline constexpr std::size_t MaximumMissiles = MaximumBlues + MaximumReds;

} // namespace ppo::examples::cloudbreak
