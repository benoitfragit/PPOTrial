// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/rules.hpp
 * @brief The rules of Cloudbreak as functions of the game state: patrols and roles, leader
 *        succession, the wedge, collisions, arena limits, laps, outcome.
 * @details None of these functions flies an aircraft or knows a learner: they read and write
 * a GameState, so each rule is tested on states built by hand. The Game calls them in order
 * (game.cpp). They are the same for both camps.
 *
 * A patrol has one leader, who flies its racetrack, and wingmen who hold a wedge behind it.
 * Only the leader's laps count. LivingCount, PendingCount and LostCount (state.hpp) are
 * defined with these rules. Shots and missiles are in combat_rules.hpp and missile_rules.hpp.
 */
#pragma once

#include "settings.hpp"
#include "state.hpp"

#include <cstddef>
#include <optional>

namespace ppo::examples::cloudbreak {

/**
 * @brief Forms the patrols of a team at the start of an episode.
 * @details Patrol p holds the next Team::patrolSize slots (the last patrol what is left);
 * `leaderDraws[p]` in [0, 1) draws its leader among them, and it flies `racetracks[p]`. The
 * drawn leader may still be pending: the caller then calls PromoteLeaders.
 */
void FormPatrols(Team& team, std::array<Racetrack, MaximumPatrols> const& racetracks,
    std::array<double, MaximumPatrols> const& leaderDraws) noexcept;

/**
 * @brief Replaces the leaders that are not alive: the living wingman of smallest slot takes
 *        over and starts from nothing (no lap progress and no lap is kept from a lost leader,
 *        so that the mission is flown by the aircraft that leads it).
 */
void PromoteLeaders(Team& team) noexcept;

/**
 * @brief A pending Red arrives (Unit::pending): it becomes present and alive, and leads its
 *        patrol when the patrol has no leader. Its flight state is the caller's to set.
 */
void AdmitArrival(Team& team, std::size_t slot) noexcept;

/** @brief Whether the unit's gun is assisted: the episode's guns are, and it has the learned team's loadout. */
bool HasAssistedGun(GameState const& state, Unit const& unit) noexcept;

/**
 * @brief Whether the unit's request for a shot is read and can matter now: its gun is not
 *        assisted, and the episode has enemies (the opposing team is not empty).
 * @details The copilot has no gun to fire (since cloudbreak@5): this rule of the engine's gun
 * is kept for a contract that would give it one.
 */
bool FireAvailable(GameState const& state, Side side, std::size_t slot) noexcept;

/**
 * @brief Place a wingman holds in its patrol's wedge: rows of two behind its leader, at the
 *        leader's height. Nothing for a leader, a lost unit or a patrol without a living leader.
 * @details With r the rank of the wingman among the living wingmen of its patrol (by slot),
 * the row is r / 2 + 1; it stands row * wedgeBack behind and row * wedgeSide to the left for
 * an even r, to the right for an odd r. The places close up when a wingman is lost. The wedge
 * follows the leader's heading, not its roll or pitch.
 */
std::optional<Vec3> WedgePlace(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/**
 * @brief Rate of change of the heading (Euler angle), in radians per second, from the body
 *        rates: (q sin(roll) + r cos(roll)) / cos(pitch). Not the body yaw rate r, which is
 *        only part of it in a banked turn. Zero when the pitch is within 1e-3 of vertical.
 */
double HeadingRate(shared::aircraft3d::AircraftState const& flight) noexcept;

/**
 * @brief Velocity of a wingman's wedge place (world frame): its leader's velocity plus the
 *        rotation of the place's horizontal offset at the leader's heading rate (HeadingRate);
 *        the place keeps the leader's height, so its climb is the leader's. Nothing when
 *        WedgePlace gives nothing.
 */
std::optional<Vec3> WedgePlaceVelocity(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/**
 * @brief The point a wingman aims at: where its wedge place will be after the time its
 *        leader takes to fly settings.lookahead metres (horizontal speed), the leader keeping
 *        its speed, heading rate and climb: on the arc of its turn, the wedge offset turned
 *        with its heading, level. On a straight level leg, the place carried settings.lookahead
 *        along the leader's heading. Nothing when WedgePlace gives nothing.
 */
std::optional<Vec3> AnticipatedWedgePlace(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/**
 * @brief The point a living unit of a patrol aims at: TrackGuidancePoint of its racetrack for
 *        the leader, AnticipatedWedgePlace for a wingman. Nothing for a lost unit or a patrol
 *        without a living leader. The same point is observed (PatrolGuidance) and paid
 *        (PatrolTracking, FormationKeeping).
 */
std::optional<Vec3> PatrolGuidancePoint(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/** @brief Marks a living unit lost for `cause` at this step. */
void LoseUnit(Team& team, std::size_t slot, LossCause cause) noexcept;

/** @brief Two living aircraft closer than `distance` are both lost, whatever their camps. */
void ResolveCollisions(GameState& state, double distance) noexcept;

/**
 * @brief A living aircraft outside the arena, or whose flight state is not finite, is lost,
 *        past a wall (when the stage has walls), under the floor or over the ceiling, measured
 *        on its altitude.
 */
void ResolveArenaLimits(GameState& state) noexcept;

/**
 * @brief Samples each living leader's position on its racetrack; the gates it validates or
 *        forfeits go to its events, and a completed lap to Patrol::laps.
 */
void TrackLaps(Team& team, PatrolSettings const& settings) noexcept;

/** @brief Whether every patrol that still has a leader has validated the laps required. */
bool PatrolMissionAccomplished(Team const& team, PatrolSettings const& settings) noexcept;

/**
 * @brief Sets the outcome of the episode after a step, the first that applies: defeat when
 *        the learned team is entirely lost or its objective destroyed; victory in combat when no
 *        Red is left alive or pending (or the Reds' objective is destroyed); mission success for
 *        a patrol mission; time limit; else running.
 */
void DecideOutcome(GameState& state, PatrolSettings const& settings) noexcept;

} // namespace ppo::examples::cloudbreak
