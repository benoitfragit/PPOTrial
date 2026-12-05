/**
 * @file Examples/Cloudbreak/Game/rules.hpp
 * @brief The rules of Cloudbreak as functions of the game state: patrols and roles, leader
 *        succession, the wedge, the engaged mode, collisions, arena limits, laps, outcome.
 * @details None of these functions flies an aircraft or knows a learner: they read and write
 * a GameState, so each rule is tested on states built by hand. The Game calls them in order
 * (game.cpp). They are the same for both camps.
 */
#pragma once

#include "settings.hpp"
#include "state.hpp"

#include <cstddef>
#include <optional>

namespace ppo::examples::cloudbreak {

/**
 * @brief Forms the patrols of a team at the start of an episode.
 * @details Patrol p holds slots 3p, 3p+1 and 3p+2 that are present; `leaderDraws[p]` in
 * [0, 1) draws its leader among them. Every patrol starts in patrol mode on its racetrack.
 * @param side Camp of the team, for the placement of its racetracks.
 */
void FormPatrols(Team& team, Side side, shared::world3d::Arena const& arena, PatrolSettings const& settings,
    std::array<double, MaximumPatrols> const& leaderDraws) noexcept;

/**
 * @brief Replaces the lost leaders: the living wingman of smallest slot takes over and
 *        starts a new lap from nothing (no lap is validated for a lost leader).
 */
void PromoteLeaders(Team& team) noexcept;

/** @brief Whether the unit's gun is assisted: the episode's guns are, and it has the learned team's loadout. */
bool HasAssistedGun(GameState const& state, Unit const& unit) noexcept;

/**
 * @brief Whether the unit's request for a shot is read and can matter now: its gun is not
 *        assisted, and the episode has enemies (the opposing team is not empty).
 * @details What the policy is told (observation fire_available) and what switches its fire
 * action on: an action the game does not read, or that has no one to aim at, is not learned.
 */
bool FireAvailable(GameState const& state, Side side, std::size_t slot) noexcept;

/**
 * @brief Whether the unit may choose its patrol's mode now: it is the living leader, at
 *        least one enemy is alive, and the patrol has kept its mode for the hysteresis time.
 */
bool EngageAvailable(GameState const& state, Side side, std::size_t slot, PatrolSettings const& settings) noexcept;

/** @brief Time left before the unit's patrol may change mode, in seconds (0 once it may). */
double EngageWait(GameState const& state, Side side, std::size_t slot, PatrolSettings const& settings) noexcept;

/**
 * @brief Applies a leader's choice of mode (`engaged`) when EngageAvailable allows it; a
 *        change restarts the patrol's hysteresis. Changes nothing otherwise.
 */
void ChoosePatrolMode(GameState& state, Side side, std::size_t slot, bool engaged,
    PatrolSettings const& settings) noexcept;

/**
 * @brief Place a wingman holds in its patrol's wedge: behind its leader, on the left for the
 *        first living wingman of the patrol and on the right for the second, at the leader's
 *        height. Nothing for a leader, a lost unit or a patrol without a living leader.
 */
std::optional<Vec3> WedgePlace(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/** @brief Marks a living unit lost for `cause` at this step. */
void LoseUnit(Team& team, std::size_t slot, LossCause cause) noexcept;

/** @brief Two living aircraft closer than `distance` are both lost, whatever their camps. */
void ResolveCollisions(GameState& state, double distance) noexcept;

/** @brief A living aircraft outside the arena, or whose flight state is not finite, is lost. */
void ResolveArenaLimits(GameState& state) noexcept;

/**
 * @brief Samples each living leader's position on its racetrack; a patrol in patrol mode
 *        that completes a lap records it (Unit::events, Patrol::laps). An engaged patrol
 *        validates nothing and its lap starts again from nothing.
 */
void TrackLaps(Team& team, PatrolSettings const& settings) noexcept;

/** @brief Whether every patrol that still has a leader has validated the laps required. */
bool PatrolMissionAccomplished(Team const& team, PatrolSettings const& settings) noexcept;

/**
 * @brief Sets the outcome of the episode after a step: defeat when the learned team is
 *        entirely lost, mission success for a patrol mission, time limit, else running.
 */
void DecideOutcome(GameState& state, PatrolSettings const& settings) noexcept;

} // namespace ppo::examples::cloudbreak
