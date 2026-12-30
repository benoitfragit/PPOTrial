// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/combat_rules.hpp
 * @brief Rules of the guns: when a shot leaves, how bullets fly, what they hit and what a
 *        hit costs; also the loadout of a unit and the wear of the hostile zones. Functions of
 *        the game state, the same for both camps.
 * @details A bullet harms any living aircraft but the one that fired it, and any ground
 * objective: friendly fire is real. A hit takes one hit point; the aircraft that loses its
 * last one is out of the game, the objective that loses its last one is destroyed.
 *
 * The Cloudbreak project arms neither camp with a gun since decision 145 (the missile is the
 * only weapon, missile_rules.hpp): the gun rules and their assists remain in the engine for a
 * loadout that names one, and are tested with the weapon of tests/data.
 */
#pragma once

#include "settings.hpp"
#include "state.hpp"

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief What the unit flies and fires: the learned team's loadout, or its red type's. */
Loadout const& LoadoutOf(GameSettings const& settings, Unit const& unit) noexcept;

/**
 * @brief Lets `step` seconds pass for the unit's gun, then takes its pilot's request for a shot.
 * @details The gun, not the pilot, bounds the rate of fire and the rounds: an early request
 * or an empty gun fires nothing. A shot that leaves marks the unit's step events and puts a
 * bullet in flight, along the aircraft's nose and with its velocity.
 * @param state Game state; the shooter's gun, the bullets and the shooter's events change.
 * @param side Camp of the shooter.
 * @param slot Slot of the shooter.
 * @param fireRequested The pilot (or the assisted gun) asks for a shot.
 * @param settings Settings of the game.
 * @param step Time that passes for the gun, in seconds (one decision step).
 * @param line Unit direction the bullet leaves along instead of the nose, seen from the
 *        aircraft: what an aim assist gives (AssistedFiringLine). Null for the nose.
 */
void OperateGun(GameState& state, Side side, std::size_t slot, bool fireRequested, GameSettings const& settings,
    double step, shared::math3d::Vec3 const* line = nullptr) noexcept;

/**
 * @brief Advances every bullet by one physics step and resolves what it hits.
 * @details Each bullet's path of the step is tested against the spheres of the living
 * aircraft (its shooter excepted) and of the standing ground objectives once it is armed.
 * A hit removes the bullet; so does the ground, and a bullet too slow or too old to harm.
 */
void AdvanceBullets(GameState& state, GameSettings const& settings, double step) noexcept;

/**
 * @brief Whether a shot fired now along the nose would meet a living enemy aircraft: the
 *        enemy is between the arming distance and the lethal range of the gun, ahead, and the
 *        bullet passes within its hit radius.
 * @details The bullet is simulated with its drag and gravity and the enemy keeps its velocity.
 * This is AssistedFiringLine without an aim assist (a zero cone).
 */
bool HasFiringSolution(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept;

/**
 * @brief The line an assisted gun fires along now, if it fires: the nose when the nose meets
 *        a living enemy in reach (HasFiringSolution); otherwise, with an aim assist, the line
 *        that leads the first such enemy, by slot, for which it lies within `cone` of the nose.
 * @details The aim assist (StageSettings::aimAssist): the pilot has to bring the enemy in
 * reach and roughly ahead, the gun does the fine aiming. The lead starts from a straight-line
 * guess (the enemy's relative velocity over the flight time at muzzle speed, plus the fall
 * under gravity) and is then corrected a few times by what the simulated bullet, with drag,
 * misses by.
 * @param state Game state.
 * @param side Camp of the shooter.
 * @param slot Slot of the shooter.
 * @param settings Settings of the game.
 * @param cone Half-angle of the aim assist around the nose, in radians; 0 for no aim assist.
 * @param line Receives the unit direction of the shot, seen from the aircraft.
 * @return Whether the assisted gun fires.
 */
bool AssistedFiringLine(GameState const& state, Side side, std::size_t slot, GameSettings const& settings, double cone,
    shared::math3d::Vec3& line) noexcept;

/**
 * @brief Where a point stands in the reach of a unit's gun, on the line from the unit to it:
 *        (distance - shortest range) / (longest range - shortest range).
 * @details 0 at the arming distance, 1 at the lethal range of a shot fired now towards the
 * point, from the range table of the unit's weapon (its airspeed, the elevation of the line,
 * the air density around it). Not bounded: negative too close, above 1 out of reach;
 * infinite for a unit without a gun.
 */
double GunReach(GameSettings const& settings, Unit const& unit, shared::math3d::Vec3 point) noexcept;

/** @brief Whether a point is in a zone hostile to camp `side`. */
bool InHostileZone(GameState const& state, Side side, shared::math3d::Vec3 point) noexcept;

/**
 * @brief Wears down the aircraft of a team that are in a zone hostile to it: one hit point
 *        per `interval` seconds inside; the aircraft that loses its last one is lost to the zone.
 *        The time counted starts again from 0 once the aircraft is outside.
 */
void ApplyZoneHazards(GameState& state, Side side, double interval, double step) noexcept;

/** @brief Number of bullets in flight. */
std::size_t BulletsInFlight(GameState const& state) noexcept;

} // namespace ppo::examples::cloudbreak
