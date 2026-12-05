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
 */
void OperateGun(GameState& state, Side side, std::size_t slot, bool fireRequested, GameSettings const& settings,
    double step) noexcept;

/**
 * @brief Advances every bullet by one physics step and resolves what it hits.
 * @details Each bullet's path of the step is tested against the spheres of the living
 * aircraft (its shooter excepted) and of the standing ground objectives once it is armed.
 * A hit removes the bullet; so does the ground, and a bullet too slow or too old to harm.
 * A bullet that ends without a hit tells its shooter how near its armed path came to an
 * enemy aircraft (UnitStepEvents::nearMisses).
 */
void AdvanceBullets(GameState& state, GameSettings const& settings, double step) noexcept;

/**
 * @brief Where a point stands in the reach of a unit's gun, on the line from the unit to it:
 *        (distance - shortest range) / (longest range - shortest range).
 * @details 0 at the arming distance, 1 at the lethal range of a shot fired now towards the
 * point, from the range table of the unit's weapon (its airspeed, the elevation of the line,
 * the air density around it). Not bounded: negative too close, above 1 out of reach.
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
