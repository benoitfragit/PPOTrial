// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/missile_rules.hpp
 * @brief Rules of the missiles: what a launch locks, how a missile flies and what it hits.
 *        Functions of the game state, the same for both camps.
 * @details A missile of the game is an arcade homing round (MissileType), the only weapon of
 * the Cloudbreak project: it locks a single target at launch (LockTarget), flies at a
 * constant speed and turns towards it by at most its turn rate. It
 * loses the target for good when the target leaves its seeker cone, and it is gone at the end
 * of its lifetime. It harms only the target it locked, and destroys it. An aircraft has at
 * most one missile of its own in flight.
 *
 * The rules are deliberately few, so that a shot's outcome can be learned: a shot taken close
 * and behind tends to hit, a far or crossing target can turn out of the seeker cone. It is the
 * only weapon of both camps since decision 145. A launch needs a lock (range and cone of the
 * seeker); the narrower launch distance and cone (ReadyToLaunch) are a reference rule for the
 * scripted pilots and the assisted launcher, not a limit on the copilot.
 */
#pragma once

#include "settings.hpp"
#include "state.hpp"

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief Value returned when no enemy or no missile is found. */
inline constexpr int NoMissileTarget = -1;

/** @brief Target of a missile that names the enemy camp's ground objective (no aircraft slot has it). */
inline constexpr int MissileObjectiveTarget = static_cast<int>(TeamCapacity);

/**
 * @brief Selects a living enemy within the seeker cone and lock range.
 * @details A scripted striker prefers the enemy objective. Every other launcher prefers
 * the aircraft nearest its nose and falls back to the objective if no aircraft qualifies.
 * @param state Game state.
 * @param side Camp of the launcher.
 * @param slot Slot of the launcher.
 * @param settings Settings of the game.
 * @return Aircraft slot, MissileObjectiveTarget for a standing objective, or NoMissileTarget.
 */
int LockTarget(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept;

/** @brief Whether a missile of the unit is in flight. */
bool MissileInFlight(GameState const& state, Side side, std::size_t slot) noexcept;

/**
 * @brief Whether the launch of the unit's missiles is its copilot's to decide at this step:
 *        a living unit that carries missiles, has one left and none in flight, locks an enemy
 *        now (LockTarget), and whose launcher is not assisted.
 */
bool MissileAvailable(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept;

/**
 * @brief The reference rule of a launch: a missile is left and none in flight, and the enemy
 *        a launch would lock is within the launch distance and launch cone of the unit's
 *        missile (MissileType::launchDistance and MissileType::launchCone). The scripted
 *        pilots and the assisted launcher follow it.
 */
bool ReadyToLaunch(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept;

/**
 * @brief Launches a missile of the unit at the enemy it locks now.
 * @details Nothing leaves when the unit has no missile left, has one in flight or locks no
 * enemy: a request is never an error. A missile that leaves marks the unit's step events
 * and starts at the aircraft, along its nose, at the missile's speed (the aircraft's own
 * velocity is not added).
 * @return Whether a missile left.
 */
bool LaunchMissile(GameState& state, Side side, std::size_t slot, GameSettings const& settings) noexcept;

/**
 * @brief Advances every missile by one physics step: its turn towards a target still seen,
 *        its flight, and its hit on that target, which destroys it. A missile is gone after
 *        a hit, at the end of its lifetime, at the ground, or when its target is gone.
 */
void AdvanceMissiles(GameState& state, GameSettings const& settings, double step) noexcept;

/**
 * @brief Index in GameState::missiles of a missile of the other camp locked on the unit, the
 *        nearest one, or NoMissileTarget: what the unit's missile warning tells.
 */
int MissileThreat(GameState const& state, Side side, std::size_t slot) noexcept;

/** @brief Whether a missile of camp `side`, still locked, chases enemy `enemySlot`. */
bool MissileChasing(GameState const& state, Side side, std::size_t enemySlot) noexcept;

/** @brief Number of missiles in flight. */
std::size_t MissilesInFlight(GameState const& state) noexcept;

} // namespace ppo::examples::cloudbreak
