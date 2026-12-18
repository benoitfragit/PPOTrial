/**
 * @file Examples/Cloudbreak/MissionControl/mission_control.hpp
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
 */
#pragma once

#include "goal_pilot.hpp"
#include "rewards.hpp"

#include <array>
#include <filesystem>

namespace ppo::examples::cloudbreak {

/** @brief Values of a copilot's goal action. */
inline constexpr std::size_t GoalActions = 3;
using GoalAction = std::array<double, GoalActions>;

/** @brief config/mission_control.json of a Cloudbreak project. */
struct MissionControlSettings final
{
    /** @brief Decision steps of the game flown per copilot decision (k >= 1). */
    int pilotSteps = 1;
    /** @brief Largest heading change one goal asks, in radians. */
    double headingOffset{};
    /** @brief Airspeed goals, in m/s. */
    shared::obsnorm::Domain airspeed{};
    PilotChoice pilot{};
};

/** @brief Reads config/mission_control.json. @throws ConfigError naming the file and the field. */
MissionControlSettings LoadMissionControlSettings(std::filesystem::path const& project);

/** @brief The discount of one copilot decision: gs^k, the one its learner must use (training.json). */
double CopilotDiscount(RewardSettings const& rewards, MissionControlSettings const& settings) noexcept;

/** @brief The goal an action asks of an aircraft in its current flight. */
FlightGoal GoalOfAction(GoalAction const& action, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws, MissionControlSettings const& settings) noexcept;

/** @brief The action that asks a goal (bounded to what an action can ask): the inverse of GoalOfAction. */
GoalAction ActionOfGoal(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws, MissionControlSettings const& settings) noexcept;

/** @brief Who decides for the other camp during a macro step (scripted pilots, a frozen policy). */
class OpponentPilot
{
public:
    virtual ~OpponentPilot() = default;
    /**
     * @brief The commands of the other camp at one step of the game.
     * @param substep Step of the game within the macro step, from 0.
     */
    virtual void Command(GameState const& state, int substep, TeamCommands& commands) = 0;
};

/** @brief What a macro step gave each controlled slot: the discounted sums of its weighted reward and channels. */
struct MacroStepRewards final
{
    std::array<double, TeamCapacity> reward{};
    std::array<std::array<double, ChannelCount>, TeamCapacity> channels{};
};

/** @brief Called after every step of the game of a macro step, with the state it produced. */
class StepWatcher
{
public:
    virtual ~StepWatcher() = default;
    virtual void Stepped(GameState const& state) = 0;
};

/**
 * @brief Flies one copilot decision of the controlled team: `pilotSteps` steps of the game, or
 *        fewer when the episode ends.
 * @param side Camp controlled by the policy. Only a return leg evaluates from Red.
 * @param commands The commands of the decision: goals and missile launches.
 * @param weights The weights of the channels.
 * @param before Scratch state of the step before (no allocation).
 */
void FlyMacroStep(Game& game, TeamCommands commands, GoalPilot& pilot, OpponentPilot& opponent, StepWatcher* watcher,
    MissionControlSettings const& settings, RewardSettings const& rewards, std::array<double, ChannelCount> const& weights,
    GameState& before, MacroStepRewards& result, Side side = Side::Blue);

} // namespace ppo::examples::cloudbreak
