// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/MissionControl/mission_control.hpp
 * @brief The copilot's side of the interface with the pilot: what a copilot action asks, how
 *        often a copilot decides, and the macro step that flies its goals.
 * @details A copilot (the learned MAPPO team, a frozen copy of it, or a reference copilot of
 * the audit) decides every `pilot_steps` decision steps of the game. Its action holds three
 * goal values in [-1, 1], turned into a FlightGoal at the decision and held until the next:
 *
 * - heading: current heading + a0 * heading_offset (the offset is relative, the goal absolute);
 * - climb angle: a1 * maximum climb above 0, a1 * maximum dive below (the aircraft's laws);
 * - airspeed: the airspeed range, a2 = -1 at its minimum, +1 at its maximum.
 *
 * Its missile launch is held as well. During the macro step the pilot
 * (goal_pilot.hpp) flies the goals at every step of the game, the scripted Reds decide at
 * every step as they always did, and the rewards of the steps are summed with the discount of
 * one game step, gs = rewards.json "gamma": a potential channel then telescopes over the macro
 * step to gs^k Phi_k - Phi_0, the shaping of the copilot's own discount gs^k (training.json
 * "gamma" must be gs^k; the environment refuses to load otherwise).
 *
 * What the slower rhythm changes: a goal lasts long enough for the pilot to begin to fly it,
 * and the copilot learns over fewer decisions for the same seconds of game. The discount per
 * decision follows the rhythm, so that a second of game is discounted the same whatever
 * `pilot_steps` is (decision 169 changed the rhythm and kept the horizon).
 *
 * Why the heading goal is an offset: with a heading of the compass, the same number would mean
 * another turn for each aircraft. With an offset the zero action keeps the present heading, and
 * a turn is the same action everywhere. The offset must be wide enough to ask the bank of the
 * tightest turn: at 45 degrees the leader turned wider than the racetrack (decision 168).
 *
 * Read next: rewards.hpp (what a step pays), RL/Environment/environment.cpp (the MAPPO environment
 * that calls FlyMacroStep), goal_pilot.hpp (who flies the goals).
 */
#pragma once

#include "goal_pilot.hpp"
#include "rewards.hpp"

#include <array>
#include <filesystem>

namespace ppo::examples::cloudbreak {

/** @brief Values of a copilot's goal action. */
inline constexpr std::size_t GoalActions = 3;
/** @brief A copilot's goal action: heading, climb angle and airspeed, in that order, each in [-1, 1]. */
using GoalAction = std::array<double, GoalActions>;

/** @brief config/mission_control.json of a Cloudbreak project. */
struct MissionControlSettings final
{
    /** @brief Decision steps of the game flown per copilot decision, "pilot_steps" (k >= 1). */
    int pilotSteps = 1;
    /** @brief Largest heading change one goal asks, to either side, in radians ("heading_offset_deg"). */
    double headingOffset{};
    /** @brief Range of the airspeed goals, in m/s ("airspeed_mps"). */
    shared::obsnorm::Domain airspeed{};
    /** @brief The pilot that flies the goals, for the Blues and for a frozen Red team alike. */
    PilotChoice pilot{};
};

/** @brief Reads config/mission_control.json. @throws ConfigError naming the file and the field. */
MissionControlSettings LoadMissionControlSettings(std::filesystem::path const& project);

/** @brief The discount of one copilot decision: gs^k, the one its learner must use (training.json). */
double CopilotDiscount(RewardSettings const& rewards, MissionControlSettings const& settings) noexcept;

/**
 * @brief The goal an action asks of an aircraft in its current flight.
 * @param action The copilot's action; values outside [-1, 1] are brought back to it.
 * @param flight Flight at the decision: the heading the offset is added to.
 * @param laws The climb and dive limits of the aircraft type.
 * @param settings The heading offset and the airspeed range.
 * @return An absolute goal: it stays the same while the aircraft turns towards it.
 */
FlightGoal GoalOfAction(GoalAction const& action, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws, MissionControlSettings const& settings) noexcept;

/**
 * @brief The action that asks a goal (bounded to what an action can ask): the inverse of GoalOfAction.
 * @details It puts a scripted copilot through the same interface as the learned one: what the
 *          audits measure of the script is then within reach of the network.
 */
GoalAction ActionOfGoal(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws, MissionControlSettings const& settings) noexcept;

/** @brief Who decides for the other camp during a macro step (scripted pilots, a frozen policy). */
class OpponentPilot
{
public:
    virtual ~OpponentPilot() = default;
    /**
     * @brief The commands of the other camp at one step of the game.
     * @param state The game before the step, the same the Blues are flown from.
     * @param substep Step of the game within the macro step, from 0: a policy that decides at
     *                the copilot's rhythm does so at 0 and holds its goals after.
     * @param commands Receives the commands of the camp, by slot; empty at the call.
     */
    virtual void Command(GameState const& state, int substep, TeamCommands& commands) = 0;
};

/**
 * @brief What a macro step gave each blue slot: the discounted sums of its weighted reward and channels.
 * @details The channels are for reading only. The clamp of rewards.json "step_clamp" acts on
 *          the reward of each game step and not on them: they add up to the reward only as long
 *          as no step reached the clamp.
 */
struct MacroStepRewards final
{
    /** @brief The reward each slot learns from. */
    std::array<double, TeamCapacity> reward{};
    /** @brief The weighted channels of each slot, by Channel. */
    std::array<std::array<double, ChannelCount>, TeamCapacity> channels{};
};

/**
 * @brief Called after every step of the game of a macro step, with the state it produced.
 * @details What happens between two decisions (a launch, a hit, a gate) would otherwise be
 *          invisible to whoever counts it.
 */
class StepWatcher
{
public:
    virtual ~StepWatcher() = default;
    /** @brief One step of the game was flown. @param state The state after it. */
    virtual void Stepped(GameState const& state) = 0;
};

/**
 * @brief Flies one copilot decision of the blue team: `pilotSteps` steps of the game, or
 *        fewer when the episode ends.
 * @param game The game, moved forward.
 * @param blue The blue commands of the decision: goals and missile launches.
 * @param pilot Turns the goals into control actions, at every step.
 * @param red Decides for the other camp, at every step.
 * @param watcher Told of every step; may be null.
 * @param settings The number of steps of a decision.
 * @param rewards The settings of the rewards, among them the discount of one game step.
 * @param weights The weights of the channels.
 * @param before Scratch state of the step before (no allocation).
 * @param result Receives the discounted sums; what it held is erased.
 */
void FlyMacroStep(Game& game, TeamCommands blue, GoalPilot& pilot, OpponentPilot& red, StepWatcher* watcher,
    MissionControlSettings const& settings, RewardSettings const& rewards, std::array<double, ChannelCount> const& weights,
    GameState& before, MacroStepRewards& result);

} // namespace ppo::examples::cloudbreak
