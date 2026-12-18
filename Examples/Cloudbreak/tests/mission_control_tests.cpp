/**
 * @file Examples/Cloudbreak/tests/mission_control_tests.cpp
 * @brief The copilot's interface: goal actions, the macro step of a decision and its rewards.
 */
#include "mission_control.hpp"
#include "../Environment/patrol_metrics.hpp"

#include "check.hpp"
#include "flight_laws.hpp"
#include "scripted_pilot.hpp"
#include "test_project.hpp"
#include "test_state.hpp"

#include <cmath>
#include <filesystem>
#include <random>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();
MissionControlSettings const Mission = LoadMissionControlSettings(RepositoryProject());
RewardSettings const Rewards = LoadRewardSettings(RepositoryProject());

/** @brief The Reds of a stage without Reds: nobody to command. */
class NoReds final : public OpponentPilot
{
public:
    void Command(GameState const& /*state*/, int /*substep*/, TeamCommands& /*commands*/) override {}
};

/** @brief Counts the steps of the game a macro step played. */
class StepCounter final : public StepWatcher
{
public:
    void Stepped(GameState const& /*state*/) override { ++steps; }
    int steps = 0;
};

/** @brief Distinguish a dive requested below the slot from a climb not yet achieved. */
void PatrolDecisions()
{
    PatrolMetrics metrics;
    TeamCommands commands{};
    auto const& patrol = Settings->arena.patrol;
    metrics.Observe(StateWithTeam(*Settings, Side::Blue, 1), commands, patrol, Rewards);
    metrics.Observe(CombatState(*Settings, 3, 1), commands, patrol, Rewards);
    Check(metrics.decisions == 0, "no formation samples for a lone leader or combat");
    GameState state = StateWithTeam(*Settings, Side::Blue, 6);
    Team& team = state.TeamOf(Side::Blue);
    team.units[1].flight.position = *WedgePlace(team, 1, patrol);
    team.units[2].flight.altitude = Rewards.altitudeBand.minimum - 1.0;
    team.units[2].flight.position.z = team.units[2].flight.altitude;
    team.units[2].flight.localVelocity.z = -5.0;
    commands[2].goal.climbAngle = 0.1;
    LoseUnit(team, 4, LossCause::Boundary);
    LoseUnit(team, 5, LossCause::Boundary);
    metrics.Observe(state, commands, patrol, Rewards);
    Check(metrics.decisions == 2 && metrics.nearSlot == 1 && metrics.distanceSum > Rewards.formationScale,
        "only live wingmen count and a wingman in place contributes zero distance");
    Check(metrics.lowBelowSlot == 1 && metrics.descending == 1 && metrics.descentRequested == 0,
        "a climb request is distinct from the current vertical velocity");
    commands[2].goal.climbAngle = -0.1;
    team.units[2].flight.localVelocity.z = 5.0;
    metrics.Observe(state, commands, patrol, Rewards);
    team.units[0].flight.position.z = team.units[2].flight.position.z - 1.0;
    metrics.Observe(state, commands, patrol, Rewards);
    Check(metrics.lowBelowSlot == 2 && metrics.descending == 1 && metrics.descentRequested == 1,
        "a descent towards a lower slot is excluded from the low-below-slot counts");
}

/** @brief An action asks a goal relative to the current flight; the inverse gives the action back. */
void GoalActionsAskGoals()
{
    FlightLaws const& laws = Settings->blue.aircraft.laws;
    Unit const unit = FlyingUnit({0.0, 0.0, 1500.0}, 1.0, 95.0);
    FlightGoal const held = GoalOfAction(GoalAction{}, unit.flight, laws, Mission);
    Check(Near(held.heading, 1.0) && Near(held.climbAngle, 0.0)
            && Near(held.airspeed, 0.5 * (Mission.airspeed.minimum + Mission.airspeed.maximum)),
        "the zero action holds the heading, level, at mid-range airspeed");
    FlightGoal const full = GoalOfAction(GoalAction{1.0, 1.0, 1.0}, unit.flight, laws, Mission);
    Check(Near(ppo::shared::math3d::WrapAngle(full.heading - 1.0), ppo::shared::math3d::WrapAngle(Mission.headingOffset), 1e-9)
            && Near(full.climbAngle, laws.maximumClimb) && Near(full.airspeed, Mission.airspeed.maximum),
        "a full action turns by the largest offset, climbs at the laws' limit, at the fastest airspeed");
    FlightGoal const dive = GoalOfAction(GoalAction{0.0, -1.0, -1.0}, unit.flight, laws, Mission);
    Check(Near(dive.climbAngle, -laws.maximumDive) && Near(dive.airspeed, Mission.airspeed.minimum),
        "a full dive is the laws' dive, the slowest airspeed");
    FlightGoal const beyond = GoalOfAction(GoalAction{3.0, -7.0, 9.0}, unit.flight, laws, Mission);
    Check(Near(beyond.climbAngle, -laws.maximumDive) && Near(beyond.airspeed, Mission.airspeed.maximum),
        "an action beyond its bounds asks what its bound asks");
    for (GoalAction const action : {GoalAction{0.3, -0.4, 0.8}, GoalAction{-0.9, 0.7, -0.2}, GoalAction{0.0, 0.0, 0.0}})
    {
        GoalAction const back = ActionOfGoal(GoalOfAction(action, unit.flight, laws, Mission), unit.flight, laws, Mission);
        Check(Near(back[0], action[0], 1e-12) && Near(back[1], action[1], 1e-12) && Near(back[2], action[2], 1e-12),
            "ActionOfGoal is the inverse of GoalOfAction");
    }
}

/**
 * @brief A macro step flies the goals for the configured steps of the game with the reference
 *        pilot, exactly as the game flown step by step with the flight laws.
 */
void MacroStepFliesTheGoals()
{
    Game macro(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    Game manual(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    StageSettings const stage = ParseStage("macro", R"({"blue":2,"mission":"patrol","arena_km":70,"max_seconds":60})");
    macro.Configure(stage);
    manual.Configure(stage);
    std::mt19937 first(3);
    std::mt19937 second(3);
    macro.Reset(first);
    manual.Reset(second);
    GoalPilot pilot(Settings, PilotChoice{}, CLOUDBREAK_PROGRAM_REGISTRY);
    NoReds reds;
    StepCounter counter;
    TeamCommands blue{};
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        Unit const& unit = macro.State().TeamOf(Side::Blue).units[slot];
        blue[slot].goal = GoalOfAction(GoalAction{0.4, 0.5, 0.2}, unit.flight, Settings->blue.aircraft.laws, Mission);
    }
    GameState scratch{};
    MacroStepRewards rewards{};
    FlyMacroStep(macro, blue, pilot, reds, &counter, Mission, Rewards, task::TaskLayout::Reward::DefaultWeights, scratch, rewards);
    Check(counter.steps == Mission.pilotSteps, "a decision is flown for the configured steps of the game");
    for (int step = 0; step < Mission.pilotSteps; ++step)
    {
        TeamCommands commands = blue;
        for (std::size_t slot = 0; slot < 2; ++slot)
        {
            Unit const& unit = manual.State().TeamOf(Side::Blue).units[slot];
            commands[slot].controls = FlyTowards(commands[slot].goal, unit.flight, Settings->blue.aircraft.laws);
        }
        manual.Step(commands, TeamCommands{});
    }
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        Unit const& flown = macro.State().TeamOf(Side::Blue).units[slot];
        Unit const& reference = manual.State().TeamOf(Side::Blue).units[slot];
        Check(flown.flight.position.x == reference.flight.position.x && flown.flight.attitude.roll == reference.flight.attitude.roll,
            "the reference pilot flies the goal at every step of the game, bit for bit");
        Check(flown.goal.heading == blue[slot].goal.heading, "the goal is recorded on the unit");
    }
}

/**
 * @brief The rewards of a decision are the steps' rewards summed with the step's discount.
 */
void MacroStepDiscountsTheSteps()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(ParseStage("macro", R"({"blue":1,"mission":"patrol","arena_km":70,"max_seconds":60})"));
    std::mt19937 random(9);
    game.Reset(random);
    GoalPilot pilot(Settings, PilotChoice{}, CLOUDBREAK_PROGRAM_REGISTRY);
    NoReds reds;
    std::array<double, ChannelCount> weights{};
    weights[static_cast<std::size_t>(Channel::PatrolTracking)] = 1.0;
    GameState const start = game.State();
    TeamCommands blue{};
    Unit const& unit = start.TeamOf(Side::Blue).units[0];
    blue[0].goal = GoalOfAction(GoalAction{0.8, 0.6, 0.0}, unit.flight, Settings->blue.aircraft.laws, Mission);
    GameState scratch{};
    MacroStepRewards rewards{};
    FlyMacroStep(game, blue, pilot, reds, nullptr, Mission, Rewards, weights, scratch, rewards);
    // PatrolTracking is paid per second: over a decision of k steps it sums r_0 + gs r_1 + ...
    double const paid = rewards.channels[0][static_cast<std::size_t>(Channel::PatrolTracking)];
    double const step = Settings->arena.timing.DecisionStep();
    double whole = 0.0;
    for (int substep = 0; substep < Mission.pilotSteps; ++substep)
    {
        whole += std::pow(Rewards.gamma, substep) * step;
    }
    Check(Near(rewards.reward[0], paid, 1e-12), "the reward of a decision is the weighted sum of its channels");
    Check(paid > 0.0 && paid <= whole + 1e-12, "a decision earns at most its steps, discounted by the step's discount");
}

/** @brief config/mission_control.json is checked field by field. */
void SettingsAreChecked()
{
    // The game flies the pilot versioned beside the copilot (README, decision 144), or the
    // reference while the pilot project holds none: a new observation contract (decision 171).
    bool const versioned = std::filesystem::exists(
        std::filesystem::path(CLOUDBREAK_PILOT_PROJECT) / "checkpoints" / "latest" / "policy.ppokit");
    Check(Mission.pilotSteps >= 1 && Mission.pilot.neural == versioned && Mission.pilot.replaces.empty(),
        "the repository's copilots decide every few steps, flown by the versioned pilot if there is one, the reference otherwise");
    GoalPilot const flying(Settings, Mission.pilot, CLOUDBREAK_PROGRAM_REGISTRY);
    Check(flying.Neural() == versioned && flying.Digest().empty() == !versioned,
        "the pilot of config/mission_control.json loads, the neural one with the digest of its policy");
    TemporaryProject const project;
    project.Edit("config/mission_control.json", [](nlohmann::json& document) { document["pilot"]["kind"] = "autopilot"; });
    RejectsNaming([&] { LoadMissionControlSettings(project.Path()); }, "is neither 'reference' nor 'neural'",
        "an unknown kind of pilot is refused");
    project.Edit("config/mission_control.json", [](nlohmann::json& document) {
        document["pilot"] = {{"kind", "neural"}, {"project", "../CloudbreakPilot"}, {"policy", "checkpoints/missing.ppokit"}};
    });
    MissionControlSettings const neural = LoadMissionControlSettings(project.Path());
    Check(neural.pilot.neural && neural.pilot.policy.filename() == "missing.ppokit", "a neural pilot names its project and policy");
    Check(neural.pilot.replaces.empty(), "a pilot replaces no other unless it says so");
    project.Edit("config/mission_control.json", [](nlohmann::json& document) { document["pilot"]["replaces"] = "reference"; });
    Check(LoadMissionControlSettings(project.Path()).pilot.replaces == ReferencePilotName,
        "a pilot may name the pilot of the checkpoints it accepts to fly");
    RejectsNaming([&] { GoalPilot(Settings, neural.pilot, CLOUDBREAK_PROGRAM_REGISTRY); }, "",
        "a neural pilot that cannot be loaded is refused at once");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakMissionControlTests", [] {
        PatrolDecisions();
        GoalActionsAskGoals();
        MacroStepFliesTheGoals();
        MacroStepDiscountsTheSteps();
        SettingsAreChecked();
    });
}
