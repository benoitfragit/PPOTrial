// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/MissionControl/mission_control.cpp
 * @brief Goal actions and the macro step of a copilot decision.
 */
#include "mission_control.hpp"

#include "config_reader.hpp"
#include "math3d.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief "schema" of config/mission_control.json. */
constexpr char MissionControlSchema[] = "cloudbreak.mission_control/1";
/** @brief Place of the heading offset in a GoalAction. */
constexpr std::size_t HeadingAxis = 0;
/** @brief Place of the climb angle in a GoalAction. */
constexpr std::size_t ClimbAxis = 1;
/** @brief Place of the airspeed in a GoalAction. */
constexpr std::size_t AirspeedAxis = 2;

/** @brief Reads the "pilot" object: the reference laws, or a neural pilot project and its policy. */
PilotChoice ReadPilotChoice(ConfigNode pilot, std::filesystem::path const& project)
{
    PilotChoice choice{};
    std::string const kind = pilot.Text("kind");
    if (kind == "neural")
    {
        choice.neural = true;
        choice.project = std::filesystem::absolute(project / pilot.Text("project")).lexically_normal();
        choice.policy = std::filesystem::absolute(choice.project / pilot.Text("policy")).lexically_normal();
    }
    else if (kind != ReferencePilotName)
    {
        pilot.Fail("kind", "'" + kind + "' is neither 'reference' nor 'neural'");
    }
    if (pilot.Has("replaces"))
    {
        choice.replaces = pilot.Text("replaces");
    }
    pilot.Finish();
    return choice;
}

} // namespace

MissionControlSettings LoadMissionControlSettings(std::filesystem::path const& project)
{
    std::filesystem::path const file = project / "config" / "mission_control.json";
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    std::string const schema = root.Text("schema");
    if (schema != MissionControlSchema)
    {
        root.Fail("schema", "'" + schema + "' is not '" + MissionControlSchema + "'");
    }
    MissionControlSettings settings{};
    settings.pilotSteps = root.Integer("pilot_steps", 1, 50);
    ConfigNode goal = root.Object("goal");
    settings.headingOffset = goal.Number("heading_offset_deg", 1.0, 180.0) * shared::math3d::DegreesToRadians;
    settings.airspeed = goal.Domain("airspeed_mps", 30.0, 500.0);
    goal.Finish();
    settings.pilot = ReadPilotChoice(root.Object("pilot"), project);
    root.Finish();
    return settings;
}

double CopilotDiscount(RewardSettings const& rewards, MissionControlSettings const& settings) noexcept
{
    return std::pow(rewards.gamma, settings.pilotSteps);
}

FlightGoal GoalOfAction(GoalAction const& action, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws, MissionControlSettings const& settings) noexcept
{
    double const heading = std::clamp(action[HeadingAxis], -1.0, 1.0);
    double const climb = std::clamp(action[ClimbAxis], -1.0, 1.0);
    double const airspeed = std::clamp(action[AirspeedAxis], -1.0, 1.0);
    FlightGoal goal{};
    goal.heading = shared::math3d::WrapAngle(flight.attitude.heading + heading * settings.headingOffset);
    // Two scales, one for each sign: zero is level flight even where an aircraft may dive
    // steeper than it climbs.
    goal.climbAngle = climb >= 0.0 ? climb * laws.maximumClimb : climb * laws.maximumDive;
    goal.airspeed = settings.airspeed.minimum + 0.5 * (airspeed + 1.0) * (settings.airspeed.maximum - settings.airspeed.minimum);
    return goal;
}

GoalAction ActionOfGoal(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight,
    FlightLaws const& laws, MissionControlSettings const& settings) noexcept
{
    GoalAction action{};
    double const turn = shared::math3d::WrapAngle(goal.heading - flight.attitude.heading);
    action[HeadingAxis] = std::clamp(turn / settings.headingOffset, -1.0, 1.0);
    action[ClimbAxis] = goal.climbAngle >= 0.0 ? std::min(goal.climbAngle / laws.maximumClimb, 1.0)
                                               : std::max(goal.climbAngle / laws.maximumDive, -1.0);
    action[AirspeedAxis] = std::clamp(shared::obsnorm::Centre(goal.airspeed, settings.airspeed), -1.0, 1.0);
    return action;
}

void FlyMacroStep(Game& game, TeamCommands blue, GoalPilot& pilot, OpponentPilot& red, StepWatcher* watcher,
    MissionControlSettings const& settings, RewardSettings const& rewards, std::array<double, ChannelCount> const& weights,
    GameState& before, MacroStepRewards& result)
{
    // The learner sees one decision where the game flew k steps. Its reward is their discounted sum
    //
    //     R = r_0 + gs r_1 + ... + gs^(k-1) r_(k-1),   and it discounts the next decision by gs^k:
    //
    // the return is then the same as if every game step were a decision. A shaping channel pays
    // gs Phi(after) - Phi(before) at each step; in R the terms cancel two by two and leave
    //
    //     gs^k Phi_k - Phi_0,
    //
    // which is the shaping of the learner's own discount. It therefore changes no optimal
    // policy, which would not hold with one discount here and another in training.json
    // (decision 133). An episode that ends on the way ends with a potential of 0, and the sum
    // is -Phi_0.
    result = MacroStepRewards{};
    std::size_t const blues = game.State().TeamOf(Side::Blue).count;
    double discount = 1.0;
    for (int substep = 0; substep < settings.pilotSteps && game.State().outcome == Outcome::Running; ++substep)
    {
        // The snapshot before the step: rewards compare it with the state after the step.
        before = game.State();
        TeamCommands reds{};
        red.Command(before, substep, reds);
        // Both camps act on this same state: neither sees what the other does at this step.
        // The pilot flies the held goals from the current flight, at the rate of the game.
        pilot.Fly(before, Side::Blue, blue);
        game.Step(blue, reds);
        if (watcher != nullptr)
        {
            watcher->Stepped(game.State());
        }
        for (std::size_t slot = 0; slot < blues; ++slot)
        {
            RewardContext const context{before, game.State(), Side::Blue, slot, game.Settings(), rewards};
            ChannelValues const raw = AllChannels(context);
            result.reward[slot] += discount * WeightedReward(raw, weights, rewards);
            for (std::size_t channel = 0; channel < ChannelCount; ++channel)
            {
                result.channels[slot][channel] += discount * weights[channel] * raw[channel];
            }
        }
        discount *= rewards.gamma;
    }
}

} // namespace ppo::examples::cloudbreak
