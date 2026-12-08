/**
 * @file Examples/Cloudbreak/Game/rules.hpp
 * @brief The rules of Cloudbreak as functions of the game state: patrols and roles, leader
 *        succession, the wedge, collisions, arena limits, laps, outcome.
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
 * @brief Place a wingman holds in its patrol's wedge: behind its leader, on the left for the
 *        first living wingman of the patrol and on the right for the second, at the leader's
 *        height. Nothing for a leader, a lost unit or a patrol without a living leader.
 */
std::optional<Vec3> WedgePlace(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/**
 * @brief Line from a unit to the point its patrol asks it to fly towards, in world axes; zero
 *        for a lost unit and for a wingman whose patrol has no living leader.
 * @details A leader flies its racetrack: the point of the track a look-ahead
 * (PatrolSettings::lookahead) further along the lap than the leader's own projection. A
 * wingman holds its wedge place: that place carried a look-ahead along the leader's heading,
 * so that a wingman in place flies the leader's heading. The patrol rewards and the
 * observation read this one line: a copilot observes the direction it is paid to fly.
 */
Vec3 PatrolCourse(Team const& team, std::size_t slot, PatrolSettings const& settings) noexcept;

/** @brief Marks a living unit lost for `cause` at this step. */
void LoseUnit(Team& team, std::size_t slot, LossCause cause) noexcept;

/** @brief Two living aircraft closer than `distance` are both lost, whatever their camps. */
void ResolveCollisions(GameState& state, double distance) noexcept;

/** @brief A living aircraft outside the arena, or whose flight state is not finite, is lost. */
void ResolveArenaLimits(GameState& state) noexcept;

/** @brief A limit of the arena. */
enum class ArenaLimit : std::uint8_t
{
    Floor,
    Ceiling,
    Wall,
};

/**
 * @brief The limit a unit lost at the arena's boundary (LossCause::Boundary) left by: a lost
 *        aircraft keeps the flight state it left with. A flight model that left its valid
 *        domain has no height to compare: it counts with the walls.
 */
ArenaLimit LimitLeft(shared::world3d::Arena const& arena, Unit const& unit) noexcept;

/**
 * @brief Samples each living leader's position on its racetrack; a patrol that completes a
 *        lap records it (Unit::events, Patrol::laps).
 */
void TrackLaps(Team& team, PatrolSettings const& settings) noexcept;

/** @brief Whether every patrol that still has a leader has validated the laps required. */
bool PatrolMissionAccomplished(Team const& team, PatrolSettings const& settings) noexcept;

/**
 * @brief How the leaders of a team flew their racetracks, summed over steps of the game: what
 *        tells why laps are or are not validated (episode metrics, reward audit).
 */
struct PatrolFlight final
{
    /** @brief Steps of a living leader, and those of them inside its racetrack's corridor. */
    int steps = 0;
    int corridorSteps = 0;
    /** @brief Gates validated, and gates of broken laps given back (UnitStepEvents). */
    int gatesValidated = 0;
    int gatesForfeited = 0;
    /** @brief Sum and largest value of the distance to the racetrack, height included, in metres. */
    double distanceSum = 0.0;
    double distanceMaximum = 0.0;
    /** @brief Sum of the height above the racetrack (negative below it), in metres. */
    double heightSum = 0.0;
};

/**
 * @brief Adds the step that just ended to a team's patrol flight: for each patrol's living
 *        leader, where it is relative to its racetrack (the measures TrackLaps judges a lap
 *        on) and the gates it validated or gave back in the step.
 */
void RecordPatrolFlight(Team const& team, PatrolSettings const& settings, PatrolFlight& flight) noexcept;

/**
 * @brief Sets the outcome of the episode after a step: defeat when the learned team is
 *        entirely lost, mission success for a patrol mission, time limit, else running.
 */
void DecideOutcome(GameState& state, PatrolSettings const& settings) noexcept;

} // namespace ppo::examples::cloudbreak
