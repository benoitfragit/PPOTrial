// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/pilot_course.hpp
 * @brief The pilot's training course: one aircraft of the game, a sequence of flight goals to
 *        hold, and what a pilot is measured on. No enemy, no patrol, no game knowledge.
 * @details The course flies the blue aircraft of the Cloudbreak project (the same JSBSim
 * model, trim and control filter as in a match, read from the game project the pilot project
 * names), in a fly mission of the game in free flight ("walls": false): the floor and the
 * ceiling bound it, no side wall. Every episode starts at the centre of the game's arena, at
 * the game's start heights and headings. A pilot gives the four control actions of the game at
 * every decision step of the game (10 Hz). The goals are FlightGoal, the interface a copilot
 * (MissionControl) gives a pilot: heading, climb angle, airspeed, all read in the aircraft's
 * local horizon (Aircraft3D), so that a goal means the same wherever the aircraft is.
 *
 * Goals: a stage (curriculum.json payload) says which axes change (heading, climb, airspeed),
 * how far, and how long each goal is held; or the goals follow random 3D waypoints. The
 * course keeps the aircraft safe whatever the stage: under or above the safe altitudes the
 * climb goal is turned back towards the safe band. Nothing turns it back towards a place: the
 * pilot never needs to know where it is over the ground. The tracking of a goal is measured
 * once the aircraft could physically have reached it: after `settle_s`, plus the turn at the
 * feasible turn rate, plus the change of airspeed at the feasible acceleration
 * (config/pilot.json "feasibility"); the goal is then held for the stage's `hold_s`. A stage
 * with `"hold_after_settling": false` gives its goals at the rhythm of `hold_s` instead, as a
 * copilot does: it measures that the flight is kept, not the tracking.
 *
 * Why a course of its own: one network used to learn the tactics and the flying of a JSBSim
 * aircraft from one signal, and a fault of one hid the other. Apart, each is trained and
 * qualified alone (decision 120). The pilot trained here is then frozen and flown in a match by
 * GoalPilot (goal_pilot.hpp).
 *
 * Rewards (PilotChannel; weights in the pilot project's task.json): for each axis
 *
 *     r = tolerance / (tolerance + |error|) * decision step
 *
 * that is 1 per second on the goal, one half at the tolerance, and still a slope far from it.
 * A cosine of the error is flat near 0 and left the heading 40 degrees off; a potential alone
 * sets no aim to hold a goal, only a value for getting nearer (decision 136, which measured
 * both). Losing the aircraft costs -1 once, and above all everything it would still have earned.
 *
 * Why no side wall and no position: with a margin to the wall in the observation, the throttle
 * of the learned pilot had come to follow the place over the ground instead of the airspeed
 * (decision 171).
 *
 * The course is deterministic: the same settings, stage, random generator and actions give
 * the same episode. Nothing is allocated by Step.
 *
 * Read next: pilot_course.cpp (goals and measures), pilot_observation.hpp (what the pilot
 * sees), pilot_environment.cpp (the link with PPO), flight_laws.hpp (the reference pilot).
 */
#pragma once

#include "game.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>

namespace ppo::examples::cloudbreak {

/** @brief config/pilot.json of a pilot project. */
struct PilotSettings final
{
    /** @brief The Cloudbreak project whose blue aircraft the pilot flies (relative to the pilot project). */
    std::filesystem::path game;
    /**
     * @brief The learner's discount per decision step, "gamma", in [0.5, 1].
     * @details No reward of the course uses it (there is no potential); the audits discount
     *          their returns with it. The environment refuses a training.json with another value.
     */
    double gamma{};
    /**
     * @brief Heading error within which a goal counts as held, in radians ("tolerance").
     * @details Each tolerance has two uses: it is the error at which its reward falls to one
     *          half, and the limit the measures (PilotEpisode) count a step as held within.
     */
    double headingTolerance{};
    /** @brief Climb-angle error within which a goal counts as held, in radians. */
    double climbTolerance{};
    /** @brief Airspeed error within which a goal counts as held, in m/s. */
    double airspeedTolerance{};
    /** @brief Climb-angle error observed as 1, in radians; a climb angle itself is observed over twice that. */
    double climbScale{};
    /** @brief Airspeed error observed as 1, in m/s. */
    double airspeedScale{};
    /**
     * @brief Share of the yaw action that reaches the game, in [0, 1] (FlightControl3D: 0.4).
     * @details PilotControls applies it, on the course and in a match alike; the game applies
     *          its own yaw authority after it (arena.json "control").
     */
    double rudderAuthority{};
    /** @brief Time a new goal is given before its tracking is measured, beyond the time to reach it, in seconds. */
    double settle{};
    /** @brief Turn rate a pilot can be asked to achieve, in rad/s: it sets the time a turn is given. */
    double turnRate{};
    /** @brief Change of airspeed a pilot can be asked to achieve, in m/s^2: it sets the time that change is given. */
    double acceleration{};
    /** @brief Altitudes above sea level the course keeps the aircraft between, in metres. */
    shared::obsnorm::Domain safeAltitude{};
    /** @brief Margin to the floor and to the ceiling that fills their observation, in metres. */
    double heightMarginScale{};
};

/** @brief One stage of the pilot's curriculum: the goals it gives. */
struct PilotStage final
{
    /** @brief Name of the stage in curriculum.json, for messages and the saved state. */
    std::string name;
    /** @brief The heading goal changes; otherwise it stays the heading of the start. */
    bool heading = false;
    /** @brief The climb goal is drawn for each goal; otherwise it is 0, level flight. */
    bool climb = false;
    /** @brief The airspeed goal is drawn for each goal; otherwise it stays the airspeed of the start. */
    bool airspeed = false;
    /**
     * @brief Goals follow random waypoints: at every step the heading goal is the bearing of a
     *        point ahead and the climb goal the slope to its altitude, whatever `heading` and `climb` say.
     */
    bool waypoints = false;
    /** @brief How long a goal (or a waypoint) is held, in seconds; drawn in this range for each goal. */
    shared::obsnorm::Domain hold{};
    /**
     * @brief The hold starts once the goal could have been reached (true), or when the goal is
     *        given (false): goals then follow each other at the rhythm of `hold`, as a copilot's
     *        do, and most are replaced before they can be reached.
     */
    bool holdAfterSettling = true;
    /** @brief Largest heading change of a new goal, to either side, in radians. */
    double headingChange{};
    /** @brief Largest climb angle asked, up or down, in radians; also the angle of the safety goal. */
    double climbAngle{};
    /** @brief Range the airspeed goals are drawn in, in m/s. */
    shared::obsnorm::Domain airspeedGoals{};
    /** @brief Time limit of an episode, in seconds: it truncates the episode, it does not terminate it. */
    double maximumSeconds{};
    /** @brief Share of the settled time within tolerance an episode needs to succeed. */
    double trackingRequired{};
};

/**
 * @brief Reads config/pilot.json.
 * @param project Folder of the pilot project.
 * @return The settings, angles in radians; the game's path is resolved from the project's.
 * @throws ConfigError naming the file and the field.
 */
PilotSettings LoadPilotSettings(std::filesystem::path const& project);

/**
 * @brief Parses a stage payload.
 * @param name Name of the stage, for the messages.
 * @param payload The "payload" object of the stage in curriculum.json, as JSON text.
 * @return The stage, angles in radians.
 * @throws ConfigError naming the stage and the field; an unknown field is refused.
 */
PilotStage ParsePilotStage(std::string const& name, std::string const& payload);

/**
 * @brief Seed of the generator that draws an evaluation episode of the course.
 * @details ppokit-run numbers the episodes of an evaluation suite from 0 across all its seeds
 *          and hands that index to the environment with the seed: the pilot environment and
 *          cloudbreak_pilot_audit both draw an episode from this seed, so that they fly the same
 *          scenarios. The seed is spread by the golden ratio (unsigned arithmetic wraps).
 * @param seed The suite's seed of the episode.
 * @param episode The episode's index in the evaluation campaign.
 * @return The seed of the episode's generator.
 */
constexpr std::uint32_t EvaluationSeed(std::uint32_t seed, std::uint32_t episode) noexcept
{
    return seed * 0x9e3779b9U + episode;
}

/** @brief Raw values of the pilot's reward channels, in task.json order. */
enum class PilotChannel : std::size_t
{
    /** @brief Nearness of the heading to the goal's, paid per second. */
    Direction,
    /** @brief Nearness of the climb angle to the goal's, paid per second. */
    Climb,
    /** @brief Nearness of the airspeed to the goal's, paid per second. */
    Speed,
    /** @brief -1 at the step that loses the aircraft. */
    Loss,
    /** @brief Number of channels, not a channel. */
    Count
};

/** @brief Number of reward channels of the pilot. */
inline constexpr std::size_t PilotChannelCount = static_cast<std::size_t>(PilotChannel::Count);
/** @brief One raw (unweighted) value per channel, indexed by PilotChannel. */
using PilotChannelValues = std::array<double, PilotChannelCount>;

/** @brief Index of the yaw action among the control actions of the game (pitch, roll, yaw, power). */
inline constexpr std::size_t YawAction = 2;

/** @brief Index of the roll action among the control actions of the game. */
inline constexpr std::size_t RollAction = 1;

/**
 * @brief The control actions a pilot's actions become: the yaw action keeps its airborne
 *        authority, and the bank stays within the aircraft's maximum bank (the limit of its
 *        flight laws): beyond it the roll action rolls back at least as the laws would.
 * @details The course and the match call the same function, so a frozen pilot meets in a match
 *          the limits it learned with.
 * @param actions Pitch, roll, yaw and power of the policy, in [-1, 1].
 * @param settings The pilot's settings (rudderAuthority).
 * @param flight Current flight of the aircraft (its bank).
 * @param laws Limits and gains of the aircraft type.
 * @return The actions given to the game.
 */
std::array<double, ControlActions> PilotControls(std::array<double, ControlActions> actions, PilotSettings const& settings,
    shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept;

/** @brief Unit vector of a goal's heading and climb angle, in the local horizon (north, east, up). */
shared::math3d::Vec3 GoalDirection(FlightGoal const& goal) noexcept;

/** @brief Errors of a flight on a goal, goal minus flight: positive when it must turn right, climb or accelerate. */
struct GoalErrors final
{
    /** @brief Heading error by the shorter turn, in radians, within [-pi, pi]. */
    double heading{};
    /** @brief Climb-angle error, in radians. */
    double climb{};
    /** @brief Airspeed error, in m/s. */
    double airspeed{};
};

/**
 * @brief The errors the rewards, the measures and the observation all read.
 * @details The heading is the nose's, not the track's; the climb angle is the flight path's.
 *          Both are read in the aircraft's local horizon.
 */
GoalErrors ErrorsOf(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight) noexcept;

/**
 * @brief What an episode of the course measured: the source of its metrics and of its success.
 * @details Steps are decision steps. "Settled" ones come after the time their goal could be
 *          reached in, so that a pilot is not blamed for an error no pilot could have closed.
 */
struct PilotEpisode final
{
    /** @brief Goals given, the course's safety goals included. */
    int goals = 0;
    /** @brief Settled steps: those the errors are measured on. */
    int settledSteps = 0;
    /** @brief Settled steps with the three errors within tolerance together. */
    int heldSteps = 0;
    /** @brief Sum of the absolute heading errors over the settled steps, in radians. */
    double headingError = 0.0;
    /** @brief Sum of the absolute climb-angle errors over the settled steps, in radians. */
    double climbError = 0.0;
    /** @brief Sum of the absolute airspeed errors over the settled steps, in m/s. */
    double airspeedError = 0.0;
    /** @brief Settled steps within the heading tolerance, whatever the other axes. */
    int headingHeldSteps = 0;
    /** @brief Settled steps within the climb tolerance, whatever the other axes. */
    int climbHeldSteps = 0;
    /** @brief Settled steps within the airspeed tolerance, whatever the other axes. */
    int airspeedHeldSteps = 0;
    /** @brief Steps flown without losing the aircraft. */
    int steps = 0;
    /** @brief Those whose climb goal the course's safety steered. */
    int safetySteps = 0;
    /** @brief Goals held within tolerance at least once, settled or not. */
    int goalsReached = 0;
    /** @brief Sum over those goals of the time from the goal to its first held step, in seconds. */
    double reachSeconds = 0.0;
    /** @brief The aircraft was lost. */
    bool lost = false;
    /** @brief The aircraft was lost at the floor. */
    bool lostAtFloor = false;
    /** @brief The aircraft was lost at the ceiling. */
    bool lostAtCeiling = false;
    /** @brief Lost elsewhere in an arena with walls (a flight no longer finite included); never on this course. */
    bool lostAtWall = false;

    /** @brief Share of the settled steps held on the three axes together, in [0, 1]; what success is judged on. */
    double Tracking() const noexcept { return Share(heldSteps); }
    /** @brief `count` settled steps as a share of all the settled steps; 0 without a settled step. */
    double Share(int count) const noexcept { return settledSteps > 0 ? static_cast<double>(count) / settledSteps : 0.0; }
};

/**
 * @brief The course: a one-aircraft game, the goals it gives, and the measures of the flight.
 * @details Use: Configure a stage, Reset, then Step until Ended. Between two steps, State and
 *          Goal are what the pilot must observe for its next action. One object, one episode
 *          at a time; not thread-safe.
 */
class PilotCourse final
{
public:
    /**
     * @brief Loads the pilot's settings and the game project they name.
     * @param project The pilot project (config/pilot.json names the game project).
     * @param jsbsimDataRoot Folder of the JSBSim data (aircraft, engines).
     * @throws ConfigError naming the file and the field.
     */
    PilotCourse(std::filesystem::path const& project, std::filesystem::path jsbsimDataRoot);

    /** @brief Sets the stage of the next episodes; the next call must be Reset. */
    void Configure(PilotStage const& stage);
    /** @brief The stage in progress. */
    PilotStage const& Stage() const noexcept { return stage_; }
    /**
     * @brief Starts an episode: draws the aircraft's start, then the first goal.
     * @param random Generator of the whole episode; it must outlive it (later goals draw from it too).
     */
    void Reset(std::mt19937& random);
    /**
     * @brief Flies one decision step of the game with the pilot's control actions.
     * @param actions Pitch, roll, yaw and power, in [-1, 1].
     * @return The raw reward channels of the step.
     */
    PilotChannelValues Step(std::array<double, ControlActions> const& actions);

    /** @brief The state of the game. */
    GameState const& State() const noexcept { return game_.State(); }
    /** @brief The aircraft the pilot flies. */
    Unit const& Aircraft() const noexcept { return game_.State().TeamOf(Side::Blue).units[0]; }
    /** @brief The goal to fly at the next step, safety and waypoint included. */
    FlightGoal const& Goal() const noexcept { return goal_; }
    /** @brief The measures of the episode so far. */
    PilotEpisode const& Episode() const noexcept { return episode_; }
    /** @brief The pilot's settings. */
    PilotSettings const& Settings() const noexcept { return pilot_; }
    /** @brief The settings of the game project the course flies in. */
    GameSettings const& Game() const noexcept { return *settings_; }
    /** @brief The episode is over, by a loss or by its time limit. */
    bool Ended() const noexcept { return game_.State().outcome != Outcome::Running; }
    /** @brief The episode ended by the loss of the aircraft (a terminal state), not by its time limit. */
    bool Terminated() const noexcept { return Ended() && Aircraft().loss != LossCause::None; }
    /** @brief The aircraft is not lost and its tracking reaches the stage's `tracking_required`. */
    bool Succeeded() const noexcept { return !episode_.lost && episode_.Tracking() >= stage_.trackingRequired; }

private:
    /** @brief The goal of this step: a new one when the hold ended, the course's safety, the waypoint's bearing. */
    void UpdateGoal();
    /** @brief Draws a new goal (or waypoint) and the times it is measured from and held until. */
    void DrawGoal();
    /**
     * @brief Time a pilot is given to reach a goal.
     * @param turn Heading change, in radians; its sign does not count.
     * @param speed Change of airspeed, in m/s; its sign does not count.
     * @return settle + |turn| / turnRate + |speed| / acceleration, in seconds.
     */
    double TimeToReach(double turn, double speed) const noexcept;

    /** @brief config/pilot.json. */
    PilotSettings pilot_;
    /** @brief The game project's settings, shared with the game. */
    std::shared_ptr<GameSettings const> settings_;
    /** @brief The game the course is flown in: one Blue, no Red. */
    cloudbreak::Game game_;
    /** @brief The stage in progress. */
    PilotStage stage_{};
    /** @brief Generator of the episode in progress (the environment's or an evaluation's). */
    std::mt19937* random_ = nullptr;
    /** @brief The goal of the next step, as the pilot sees it. */
    FlightGoal goal_{};
    /** @brief The goal the axes hold, before the course's safety corrections. */
    FlightGoal drawn_{};
    /** @brief The waypoint's place in the world frame, in metres. */
    shared::math3d::Vec3 waypoint_{};
    /** @brief The waypoint's altitude above sea level, in metres. */
    double waypointAltitude_ = 0.0;
    /** @brief Game time from which the current goal is measured, in seconds. */
    double settledAt_ = 0.0;
    /** @brief Game time until which the current goal is held, in seconds. */
    double holdUntil_ = 0.0;
    /** @brief A safety correction of the course steered the goal at the previous step. */
    bool safety_ = false;
    /** @brief Game time the current goal was given at, in seconds. */
    double givenAt_ = 0.0;
    /** @brief The current goal has been held within tolerance at least once. */
    bool reached_ = false;
    /** @brief Measures of the episode in progress. */
    PilotEpisode episode_{};
};

} // namespace ppo::examples::cloudbreak
