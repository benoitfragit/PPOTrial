// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Game/combat_rules.hpp
 * @brief Rules of the guns: when a shot leaves, how bullets fly, what they hit and what a
 *        hit costs. Functions of the game state, the same for both camps.
 * @details A bullet harms any living aircraft but the one that fired it, and any ground
 * objective: friendly fire is real. A hit takes one hit point; the aircraft that loses its
 * last one is out of the game, the objective that loses its last one is destroyed.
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
 * @brief Whether a shot fired now by a unit would meet a living enemy aircraft: the enemy is
 *        between the arming distance and the lethal range of the gun, and the line of fire
 *        passes within its hit radius of where it will be when the bullet arrives.
 * @details A straight-line guess, as a pilot makes it: the enemy keeps its velocity, the
 * bullet keeps its muzzle speed and falls with gravity; drag is left out. This is what an
 * assisted gun fires on (StageSettings::gunAssist).
 */
bool HasFiringSolution(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept;

/**
 * @brief The line an assisted gun fires along now, if it fires: the nose on a firing solution
 *        (HasFiringSolution); otherwise, with an aim assist, the line that leads the first
 *        living enemy in the gun's reach found within `cone` of the nose.
 * @details The aim assist of the first combat stages (StageSettings::aimAssist): the pilot
 * has to bring the enemy in reach and roughly ahead, the gun does the fine aiming. The lead
 * is the straight-line guess of HasFiringSolution.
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
 */
void ApplyZoneHazards(GameState& state, Side side, double interval, double step) noexcept;

/** @brief Number of bullets in flight. */
std::size_t BulletsInFlight(GameState const& state) noexcept;

} // namespace ppo::examples::cloudbreak
