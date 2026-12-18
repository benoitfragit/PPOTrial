/**
 * @file Examples/Cloudbreak/MissionControl/mission_control.cpp
 * @brief Goal actions and the macro step of a copilot decision.
 */
#include "mission_control.hpp"

#include "config_reader.hpp"
#include "math3d.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

constexpr char MissionControlSchema[] = "cloudbreak.mission_control/1";
constexpr std::size_t HeadingAxis = 0;
constexpr std::size_t ClimbAxis = 1;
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

void FlyMacroStep(Game& game, TeamCommands commands, GoalPilot& pilot, OpponentPilot& opponent, StepWatcher* watcher,
    MissionControlSettings const& settings, RewardSettings const& rewards, std::array<double, ChannelCount> const& weights,
    GameState& before, MacroStepRewards& result, Side side)
{
    result = MacroStepRewards{};
    std::size_t const agents = game.State().TeamOf(side).count;
    double discount = 1.0;
    for (int substep = 0; substep < settings.pilotSteps && game.State().outcome == Outcome::Running; ++substep)
    {
        // The snapshot before the step: rewards compare it with the state after the step.
        before = game.State();
        TeamCommands other{};
        opponent.Command(before, substep, other);
        // The pilot flies the held goals from the current flight, at the rate of the game.
        pilot.Fly(before, side, commands);
        if (side == Side::Blue)
        {
            game.Step(commands, other);
        }
        else
        {
            game.Step(other, commands);
        }
        if (watcher != nullptr)
        {
            watcher->Stepped(game.State());
        }
        for (std::size_t slot = 0; slot < agents; ++slot)
        {
            RewardContext const context{before, game.State(), side, slot, game.Settings(), rewards};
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
