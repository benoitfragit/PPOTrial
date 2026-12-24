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
 * pilot never needs to know where it is over the ground. The tracking of a goal is measured once the aircraft could physically have reached
 * it: after `settle_s`, plus the turn at the feasible turn rate, plus the change of airspeed at
 * the feasible acceleration (config/pilot.json "feasibility"); the goal is then held for the
 * stage's `hold_s`. A stage with `"hold_after_settling": false` gives its goals at the rhythm
 * of `hold_s` instead, as a copilot does: it measures that the flight is kept, not the tracking.
 *
 * The course is deterministic: the same settings, stage, random generator and actions give
 * the same episode. Nothing is allocated by Step.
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
    /** @brief The learner's discount (training.json "gamma"): the one the audits discount returns with. */
    double gamma{};
    /** @brief Errors within which a goal counts as held: heading and climb in radians, airspeed in m/s. */
    double headingTolerance{};
    double climbTolerance{};
    double airspeedTolerance{};
    /** @brief Climb angle (radians) and airspeed error (m/s) that count for a full deviation in the observation. */
    double climbScale{};
    double airspeedScale{};
    /** @brief Share of the yaw action that reaches the rudder in flight (FlightControl3D: 0.4). */
    double rudderAuthority{};
    /** @brief Time a new goal is given before its tracking is measured, beyond the time to reach it, in seconds. */
    double settle{};
    /** @brief Turn rate (rad/s) and change of airspeed (m/s^2) a pilot can be asked to achieve. */
    double turnRate{};
    double acceleration{};
    /** @brief Altitudes the course keeps the aircraft between, in metres. */
    shared::obsnorm::Domain safeAltitude{};
    /** @brief Margin to the floor and to the ceiling that fills their observation, in metres. */
    double heightMarginScale{};
};

/** @brief One stage of the pilot's curriculum: the goals it gives. */
struct PilotStage final
{
    std::string name;
    /** @brief Axes whose goal changes; the others hold their value (heading, airspeed) or 0 (climb). */
    bool heading = false;
    bool climb = false;
    bool airspeed = false;
    /** @brief Goals follow random waypoints (bearing and height of a point ahead). */
    bool waypoints = false;
    /** @brief How long a goal (or a waypoint) is held, in seconds. */
    shared::obsnorm::Domain hold{};
    /**
     * @brief The hold starts once the goal could have been reached (true), or when the goal is
     *        given (false): goals then follow each other at the rhythm of `hold`, as a copilot's
     *        do, and most are replaced before they can be reached.
     */
    bool holdAfterSettling = true;
    /** @brief Largest heading change of a new goal, and largest climb angle, in radians. */
    double headingChange{};
    double climbAngle{};
    /** @brief Airspeed goals, in m/s. */
    shared::obsnorm::Domain airspeedGoals{};
    double maximumSeconds{};
    /** @brief Share of the settled time within tolerance an episode needs to succeed. */
    double trackingRequired{};
};

/** @brief Reads config/pilot.json. @throws ConfigError naming the file and the field. */
PilotSettings LoadPilotSettings(std::filesystem::path const& project);

/** @brief Parses a stage payload. @throws ConfigError naming the stage and the field. */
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
    Direction,
    Climb,
    Speed,
    Loss,
    Count
};

inline constexpr std::size_t PilotChannelCount = static_cast<std::size_t>(PilotChannel::Count);
using PilotChannelValues = std::array<double, PilotChannelCount>;

/** @brief Index of the yaw action among the control actions of the game (pitch, roll, yaw, power). */
inline constexpr std::size_t YawAction = 2;

/** @brief Index of the roll action among the control actions of the game. */
inline constexpr std::size_t RollAction = 1;

/**
 * @brief The control actions a pilot's actions become: the yaw action keeps its airborne
 *        authority, and the bank stays within the aircraft's maximum bank (the limit of its
 *        flight laws): beyond it the roll action rolls back at least as the laws would.
 */
std::array<double, ControlActions> PilotControls(std::array<double, ControlActions> actions, PilotSettings const& settings,
    shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept;

/** @brief Unit vector of a goal's heading and climb angle, in the local horizon (north, east, up). */
shared::math3d::Vec3 GoalDirection(FlightGoal const& goal) noexcept;

/** @brief Errors of a flight on a goal: heading (wrapped) and climb in radians, airspeed in m/s. */
struct GoalErrors final
{
    double heading{};
    double climb{};
    double airspeed{};
};

GoalErrors ErrorsOf(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight) noexcept;

/** @brief What an episode of the course measured. */
struct PilotEpisode final
{
    int goals = 0;
    /** @brief Decision steps after the settling time of their goal, and those within tolerance. */
    int settledSteps = 0;
    int heldSteps = 0;
    /** @brief Sums of the absolute settled errors. */
    double headingError = 0.0;
    double climbError = 0.0;
    double airspeedError = 0.0;
    /** @brief Settled steps within tolerance on each axis alone. */
    int headingHeldSteps = 0;
    int climbHeldSteps = 0;
    int airspeedHeldSteps = 0;
    /** @brief Decision steps of the episode, and those whose goal the course's safety steered. */
    int steps = 0;
    int safetySteps = 0;
    /** @brief Goals first held within tolerance, and the sum of the seconds each took since it was given. */
    int goalsReached = 0;
    double reachSeconds = 0.0;
    bool lost = false;
    /** @brief Where a lost aircraft left the arena (with walls, a flight that is no longer finite counts as a wall). */
    bool lostAtFloor = false;
    bool lostAtCeiling = false;
    bool lostAtWall = false;

    double Tracking() const noexcept { return Share(heldSteps); }
    /** @brief `count` settled steps as a share of all the settled steps; 0 without a settled step. */
    double Share(int count) const noexcept { return settledSteps > 0 ? static_cast<double>(count) / settledSteps : 0.0; }
};

class PilotCourse final
{
public:
    /**
     * @param project The pilot project (config/pilot.json names the game project).
     */
    PilotCourse(std::filesystem::path const& project, std::filesystem::path jsbsimDataRoot);

    void Configure(PilotStage const& stage);
    PilotStage const& Stage() const noexcept { return stage_; }
    void Reset(std::mt19937& random);
    /**
     * @brief Flies one decision step of the game with the pilot's control actions.
     * @return The raw reward channels of the step.
     */
    PilotChannelValues Step(std::array<double, ControlActions> const& actions);

    GameState const& State() const noexcept { return game_.State(); }
    Unit const& Aircraft() const noexcept { return game_.State().TeamOf(Side::Blue).units[0]; }
    FlightGoal const& Goal() const noexcept { return goal_; }
    PilotEpisode const& Episode() const noexcept { return episode_; }
    PilotSettings const& Settings() const noexcept { return pilot_; }
    GameSettings const& Game() const noexcept { return *settings_; }
    bool Ended() const noexcept { return game_.State().outcome != Outcome::Running; }
    /** @brief The episode ended by the loss of the aircraft (a terminal state), not by its time limit. */
    bool Terminated() const noexcept { return Ended() && Aircraft().loss != LossCause::None; }
    bool Succeeded() const noexcept { return !episode_.lost && episode_.Tracking() >= stage_.trackingRequired; }

private:
    /** @brief The goal of this step: a new one when the hold ended, the course's safety, the waypoint's bearing. */
    void UpdateGoal();
    void DrawGoal();
    /** @brief Seconds a pilot needs to reach a goal that turns by `turn` radians and changes the airspeed by `speed` m/s. */
    double TimeToReach(double turn, double speed) const noexcept;

    PilotSettings pilot_;
    std::shared_ptr<GameSettings const> settings_;
    cloudbreak::Game game_;
    PilotStage stage_{};
    /** @brief Generator of the episode in progress (the environment's or an evaluation's). */
    std::mt19937* random_ = nullptr;
    FlightGoal goal_{};
    /** @brief The goal the axes hold, before the course's safety corrections. */
    FlightGoal drawn_{};
    /** @brief The waypoint: its place in the world frame, and its altitude, in metres. */
    shared::math3d::Vec3 waypoint_{};
    double waypointAltitude_ = 0.0;
    /** @brief Game time from which the current goal is measured, and until which it is held, in seconds. */
    double settledAt_ = 0.0;
    double holdUntil_ = 0.0;
    /** @brief A safety correction of the course steered the goal at the previous step. */
    bool safety_ = false;
    /** @brief Game time the current goal was given at, and whether it has been held since. */
    double givenAt_ = 0.0;
    bool reached_ = false;
    PilotEpisode episode_{};
};

} // namespace ppo::examples::cloudbreak
