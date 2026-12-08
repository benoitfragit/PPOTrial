/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_reward_audit.cpp
 * @brief Qualifies a stage of the copilots' curriculum before any training: what reference and
 *        faulty copilots achieve and earn there, channel by channel, through the copilot's own
 *        interface, so that the gate is shown reachable and the reward shown to rank them as
 *        intended (success above failure).
 * @details Each behaviour is a copilot of the blue team. Its decisions go through the same
 * path as a learned copilot's: a goal action in [-1, 1] (ActionOfGoal, bounded as an action
 * is), turned back into a goal (GoalOfAction), held for config/mission_control.json
 * "pilot_steps" steps of the game and flown by the project's pilot (FlyMacroStep, the
 * environment's own macro step), against the stage's scripted Reds. The weights are those of
 * the project's task.json, read when the tool runs (a copy of the project with other weights
 * is audited without a build), the discount of a decision training.json's "gamma", the
 * episodes those of the validation suite (eval/validation.json seeds, the evaluation's generator).
 *
 * Behaviours: ace (the reference of the combat stages: the `fighter` tactic with the Blues'
 * loadout, pursuing an enemy wherever it is), the name of any red type of the project (the
 * scripted pilot of that type flies the Blues: `sentinel` flies the patrol's racetrack, `wolf`
 * a pincer), and rules: holdfire (the ace without firing), spray (the ace that keeps the trigger
 * pulled), flee (away from the nearest enemy), cruise (start heading and altitude), idle (the
 * zero action: hold the heading, level, mid-range airspeed), sharp (the ace asking three times
 * its heading and climb errors: what a copilot can do with the interface to aim finer), noisy
 * (the ace under the exploration of a new policy: each value of its goal action plus a normal
 * draw of standard deviation exp(training.json "initial_log_std")), orbit (the largest heading
 * change asked at every decision: a circle flown in place), above (the ace's course flown
 * AboveCorridor metres over its racetrack's corridor: along the patrol without a valid gate).
 *
 * For the patrol stages the leaders' flight on their racetracks is reported (PatrolFlight):
 * gates validated and given back, share of the time inside the corridor, distance and height.
 * The Blues lost at the limits of the arena are counted by limit (LimitLeft).
 *
 * With --observations, the blue observations of the first behaviour are checked: per feature
 * of task.json, the range seen and the share of values beyond 1 in magnitude (saturation).
 *
 * @verbatim
 * cloudbreak_reward_audit --project DIR --stage NAME [--episodes N] [--behaviours a,b,c] [--observations]
 * @endverbatim
 */
#include "cloudbreak_layout.hpp"
#include "combat_rules.hpp"
#include "flight_laws.hpp"
#include "game.hpp"
#include "goal_pilot.hpp"
#include "mission_control.hpp"
#include "observation.hpp"
#include "rewards.hpp"
#include "rules.hpp"
#include "scripted_pilot.hpp"
#include "stage.hpp"
#include "task_weights.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using Weights = std::array<double, ChannelCount>;
using Layout = task::TaskLayout;

/** @brief The rule behaviours; any other name is a red type. */
enum class Rule
{
    Scripted,
    HoldFire,
    Spray,
    Flee,
    Cruise,
    Idle,
    Sharp,
    Noisy,
    Orbit,
    Above
};

/** @brief Whether a rule starts from the decision of a scripted pilot (the ace's, or a red type's). */
constexpr bool StartsFromScripted(Rule rule) noexcept
{
    return rule != Rule::Flee && rule != Rule::Cruise && rule != Rule::Idle && rule != Rule::Orbit;
}

/** @brief Height of the `above` behaviour over the top of its racetrack's corridor, in metres. */
constexpr double AboveCorridor = 100.0;

/** @brief The reference copilot of the combat stages (WithAce). */
constexpr char AceName[] = "ace";

/**
 * @brief The project's settings with one more red type, the ace: the `fighter` tactic with the
 *        learned team's loadout, that pursues an enemy wherever it is (a copilot observes
 *        every enemy). It flies Blues only, in this tool; the game's red types are unchanged.
 */
std::shared_ptr<GameSettings const> WithAce(GameSettings settings)
{
    int const fighter = RedTypeIndex(settings, "fighter");
    if (fighter < 0)
    {
        throw std::runtime_error("the project has no red type 'fighter' to make the ace of");
    }
    RedType ace = settings.redTypes[static_cast<std::size_t>(fighter)];
    ace.name = AceName;
    ace.loadout = settings.blue;
    ace.behaviour.pursuitRange = std::numeric_limits<double>::max();
    settings.redTypes.push_back(ace);
    return std::make_shared<GameSettings const>(std::move(settings));
}

/** @brief A behaviour asked on the command line: its rule and, for a scripted one, its red type. */
struct Behaviour final
{
    std::string name;
    Rule rule = Rule::Scripted;
    int redType = -1;
    /** @brief Standard deviation of the noise added to each value of a goal action (noisy), else 0. */
    double actionNoise = 0.0;
};

/**
 * @param explorationNoise Standard deviation of a new policy's actions (training.json
 *        "initial_log_std"), for the noisy behaviour.
 */
Behaviour BehaviourOf(std::string const& name, GameSettings const& settings, double explorationNoise)
{
    Behaviour behaviour{name, Rule::Scripted, -1, 0.0};
    if (name == "holdfire") behaviour.rule = Rule::HoldFire;
    else if (name == "spray") behaviour.rule = Rule::Spray;
    else if (name == "flee") behaviour.rule = Rule::Flee;
    else if (name == "cruise") behaviour.rule = Rule::Cruise;
    else if (name == "idle") behaviour.rule = Rule::Idle;
    else if (name == "sharp") behaviour.rule = Rule::Sharp;
    else if (name == "noisy") behaviour.rule = Rule::Noisy;
    else if (name == "orbit") behaviour.rule = Rule::Orbit;
    else if (name == "above") behaviour.rule = Rule::Above;
    std::string const type = behaviour.rule == Rule::Scripted ? name : AceName;
    behaviour.redType = RedTypeIndex(settings, type);
    if (behaviour.redType < 0 && StartsFromScripted(behaviour.rule))
    {
        throw std::runtime_error("no red type '" + type + "' in the project");
    }
    behaviour.actionNoise = behaviour.rule == Rule::Noisy ? explorationNoise : 0.0;
    return behaviour;
}

/** @brief A draw of the standard normal law (Box-Muller on the game's uniform draws: the same on every platform). */
double NormalDraw(std::mt19937& random)
{
    double const radius = std::sqrt(-2.0 * std::log(1.0 - UniformDraw(random, 0.0, 1.0)));
    return radius * std::cos(2.0 * ppo::shared::math3d::Pi * UniformDraw(random, 0.0, 1.0));
}

/** @brief What a behaviour achieved and earned over the episodes. */
struct Tally final
{
    int episodes = 0;
    int successes = 0;
    int victories = 0;
    int draws = 0;
    int defeats = 0;
    int losses = 0;
    /** @brief Blues lost at the floor, at the ceiling and at a wall of the arena (LimitLeft). */
    int floorLosses = 0;
    int ceilingLosses = 0;
    int wallLosses = 0;
    int laps = 0;
    double hits = 0.0;
    double shots = 0.0;
    double seconds = 0.0;
    double inReach = 0.0;
    double onNose = 0.0;
    double blueDecisions = 0.0;
    double total = 0.0;
    double discounted = 0.0;
    Weights channels{};
    /** @brief How the blue leaders flew their racetracks, over all the episodes. */
    PatrolFlight patrol{};
};

/** @brief The payload of a stage of the project's curriculum.json. */
StageSettings StageOf(std::string const& project, std::string const& name)
{
    std::ifstream file(project + "/curriculum.json");
    nlohmann::json const curriculum = nlohmann::json::parse(file);
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        if (stage.at("name") == name)
        {
            return ParseStage(name, stage.at("payload").dump());
        }
    }
    throw std::runtime_error("no stage '" + name + "' in " + project + "/curriculum.json");
}

nlohmann::json ReadJson(std::string const& file)
{
    std::ifstream input(file);
    return nlohmann::json::parse(input);
}

/** @brief The copilots of the blue team for one behaviour. */
class Copilots final
{
public:
    Copilots(std::shared_ptr<GameSettings const> settings, MissionControlSettings const& mission, Behaviour behaviour)
        : settings_(std::move(settings)), mission_(mission), behaviour_(std::move(behaviour)), scripted_(settings_)
    {
    }

    void Reset(GameState const& state, std::mt19937& random)
    {
        scripted_.Reset(Typed(state), Side::Blue, random);
        for (std::size_t slot = 0; slot < state.TeamOf(Side::Blue).count; ++slot)
        {
            Unit const& unit = state.TeamOf(Side::Blue).units[slot];
            course_[slot] = unit.flight.attitude.heading;
            altitude_[slot] = unit.flight.position.z;
        }
        // The noise of an episode follows its seed, after the draws of the scripted pilots.
        noise_.seed(random());
    }

    /** @brief The blue commands of a decision, after the round trip through the action space. */
    TeamCommands Decide(GameState const& state)
    {
        TeamCommands commands{};
        Team const& blues = state.TeamOf(Side::Blue);
        if (behaviour_.redType >= 0 && StartsFromScripted(behaviour_.rule))
        {
            scripted_.Decide(Typed(state), Side::Blue, commands);
        }
        for (std::size_t slot = 0; slot < blues.count; ++slot)
        {
            Unit const& unit = blues.units[slot];
            if (!unit.alive)
            {
                continue;
            }
            FlightLaws const& laws = LoadoutOf(*settings_, unit).aircraft.laws;
            AircraftCommand& command = commands[slot];
            switch (behaviour_.rule)
            {
            case Rule::HoldFire: command.fire = false; break;
            case Rule::Spray: command.fire = true; break;
            case Rule::Flee: command.goal = Wander(state, unit, slot, AwayFromNearest(state, unit), laws); break;
            case Rule::Cruise: command.goal = Wander(state, unit, slot, course_[slot], laws); break;
            case Rule::Idle: command.goal = GoalOfAction(GoalAction{}, unit.flight, laws, mission_); break;
            case Rule::Sharp: command.goal = Sharpened(command.goal, unit.flight); break;
            case Rule::Orbit:
                command.goal = GoalOfAction(GoalAction{1.0, 0.0, 0.0}, unit.flight, laws, mission_);
                break;
            case Rule::Above:
                command.goal.climbAngle = ClimbTowards(blues.patrols[unit.patrol].track.center.z
                        + settings_->arena.patrol.lap.corridorHalfWidth + AboveCorridor,
                    unit.flight, laws);
                break;
            case Rule::Noisy:
            case Rule::Scripted: break;
            }
            GoalAction action = ActionOfGoal(command.goal, unit.flight, laws, mission_);
            for (double& value : action)
            {
                // A policy's action is its mean plus its noise, bounded as an action is.
                value = std::clamp(value + behaviour_.actionNoise * NormalDraw(noise_), -1.0, 1.0);
            }
            command.goal = GoalOfAction(action, unit.flight, laws, mission_);
            command.controls = {};
        }
        return commands;
    }

private:
    /** @brief The state with the Blues carrying the behaviour's red type, for the scripted pilot only. */
    GameState Typed(GameState const& state) const
    {
        GameState typed = state;
        Team& blues = typed.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < blues.count; ++slot)
        {
            blues.units[slot].redType = behaviour_.redType;
        }
        return typed;
    }

    /**
     * @brief The ace's goal asked with a gain: the heading and climb errors of the goal, times
     *        SharpGain, from the current flight. The pilot's laws are proportional: a copilot
     *        that asks more than it wants closes the last degrees of its aim faster.
     */
    static FlightGoal Sharpened(FlightGoal goal, ppo::shared::aircraft3d::AircraftState const& flight)
    {
        constexpr double SharpGain = 3.0;
        goal.heading = ppo::shared::math3d::WrapAngle(
            flight.attitude.heading + SharpGain * ppo::shared::math3d::WrapAngle(goal.heading - flight.attitude.heading));
        double const climb = ClimbAngle(flight);
        goal.climbAngle = climb + SharpGain * (goal.climbAngle - climb);
        return goal;
    }

    /** @brief A goal on a heading at the start's altitude, back towards the centre near a wall. */
    FlightGoal Wander(GameState const& state, Unit const& unit, std::size_t slot, double heading, FlightLaws const& laws)
    {
        if (std::abs(unit.flight.position.x) > 0.8 * state.arena.halfNorth
            || std::abs(unit.flight.position.y) > 0.8 * state.arena.halfEast)
        {
            heading = std::atan2(-unit.flight.position.y, -unit.flight.position.x);
            course_[slot] = heading;
        }
        return FlightGoal{heading, ClimbTowards(altitude_[slot], unit.flight, laws), 100.0};
    }

    static double AwayFromNearest(GameState const& state, Unit const& unit)
    {
        Team const& reds = state.TeamOf(Side::Red);
        double nearest = std::numeric_limits<double>::infinity();
        double heading = unit.flight.attitude.heading;
        for (std::size_t slot = 0; slot < reds.count; ++slot)
        {
            Unit const& red = reds.units[slot];
            if (!red.alive)
            {
                continue;
            }
            Vec3 const away = unit.flight.position - red.flight.position;
            double const distance = std::hypot(away.x, away.y);
            if (distance < nearest)
            {
                nearest = distance;
                heading = std::atan2(away.y, away.x);
            }
        }
        return heading;
    }

    std::shared_ptr<GameSettings const> settings_;
    MissionControlSettings mission_;
    Behaviour behaviour_;
    ScriptedPilot scripted_;
    std::array<double, TeamCapacity> course_{};
    std::array<double, TeamCapacity> altitude_{};
    /** @brief Generator of the noisy behaviour's draws, seeded at each episode. */
    std::mt19937 noise_{};
};

/** @brief The stage's scripted Reds, deciding at every step of the game. */
class ScriptedReds final : public OpponentPilot
{
public:
    explicit ScriptedReds(ScriptedPilot& pilot) : pilot_(pilot) {}
    void Command(GameState const& state, int /*substep*/, TeamCommands& commands) override
    {
        pilot_.Decide(state, Side::Red, commands);
    }

private:
    ScriptedPilot& pilot_;
};

/** @brief Counts the blue team's shots and hits, and records its patrol flight, at every step of the game. */
class StepCounter final : public StepWatcher
{
public:
    StepCounter(Tally& tally, PatrolSettings const& patrol) : tally_(tally), patrol_(patrol) {}
    void Stepped(GameState const& state) override
    {
        Team const& blues = state.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < blues.count; ++slot)
        {
            tally_.hits += blues.units[slot].events.hitsDealt;
            tally_.shots += blues.units[slot].events.fired ? 1.0 : 0.0;
        }
        RecordPatrolFlight(blues, patrol_, tally_.patrol);
    }

private:
    Tally& tally_;
    PatrolSettings const& patrol_;
};

/** @brief Whether a living Red is in a Blue's gun reach, and within 10 degrees of its nose besides. */
void Geometry(GameState const& state, Unit const& blue, GameSettings const& settings, bool& inReach, bool& onNose)
{
    constexpr double NoseCone = 10.0 * ppo::shared::math3d::DegreesToRadians;
    Team const& reds = state.TeamOf(Side::Red);
    Vec3 const nose = ppo::shared::math3d::Rotation(blue.flight.attitude).Forward();
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Unit const& red = reds.units[slot];
        if (!red.alive)
        {
            continue;
        }
        Vec3 const line = red.flight.position - blue.flight.position;
        double const distance = ppo::shared::math3d::Norm(line);
        double const reach = GunReach(settings, blue, red.flight.position);
        bool const near = reach >= 0.0 && reach <= 1.0;
        double const cosine = ppo::shared::math3d::Dot(nose, line) / std::max(distance, 1e-9);
        inReach = inReach || near;
        onNose = onNose || (near && std::acos(std::clamp(cosine, -1.0, 1.0)) <= NoseCone);
    }
}

/** @brief Ranges of the blue observations, per value of task.json's observation. */
struct ObservationRanges final
{
    std::vector<double> minimum = std::vector<double>(Layout::Observation::Size, std::numeric_limits<double>::infinity());
    std::vector<double> maximum = std::vector<double>(Layout::Observation::Size, -std::numeric_limits<double>::infinity());
    std::vector<double> beyond = std::vector<double>(Layout::Observation::Size, 0.0);
    std::vector<double> nonFinite = std::vector<double>(Layout::Observation::Size, 0.0);
    double rows = 0.0;

    void Add(float const* row)
    {
        rows += 1.0;
        for (std::size_t index = 0; index < minimum.size(); ++index)
        {
            double const value = row[index];
            if (!std::isfinite(value))
            {
                nonFinite[index] += 1.0;
                continue;
            }
            minimum[index] = std::min(minimum[index], value);
            maximum[index] = std::max(maximum[index], value);
            beyond[index] += std::abs(value) > 1.0 ? 1.0 : 0.0;
        }
    }
};

/** @brief Whether the episode succeeded, as the environment's "success" metric says. */
bool Succeeded(GameState const& state)
{
    Team const& blue = state.TeamOf(Side::Blue);
    if (state.mission == Mission::Fly)
    {
        return LivingCount(blue) == blue.count;
    }
    return state.outcome == Outcome::MissionSuccess || state.outcome == Outcome::Victory;
}

Tally Audit(std::shared_ptr<GameSettings const> const& settings, MissionControlSettings const& mission,
    RewardSettings const& rewards, Weights const& weights, double gamma, StageSettings const& stage,
    Behaviour const& behaviour, std::vector<std::uint32_t> const& seeds, ObservationRanges* ranges)
{
    Tally tally;
    Game game(settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(stage);
    GoalPilot pilot(settings, mission.pilot, CLOUDBREAK_PROGRAM_REGISTRY);
    ScriptedPilot redPilot(settings);
    ScriptedReds reds(redPilot);
    StepCounter counter(tally, settings->arena.patrol);
    Copilots copilots(settings, mission, behaviour);
    Observer const observer(settings);
    std::vector<float> row(Layout::Observation::Size);
    GameState scratch{};
    MacroStepRewards macro{};
    for (std::uint32_t const seed : seeds)
    {
        // The generator of an evaluation episode of the environment (first episode of its seed).
        std::mt19937 random(seed * 0x9e3779b9U);
        game.Reset(random);
        redPilot.Reset(game.State(), Side::Red, random);
        copilots.Reset(game.State(), random);
        std::size_t const count = game.State().TeamOf(Side::Blue).count;
        double discount = 1.0;
        while (game.State().outcome == Outcome::Running)
        {
            GameState const decision = game.State();
            for (std::size_t slot = 0; slot < count; ++slot)
            {
                Unit const& unit = decision.TeamOf(Side::Blue).units[slot];
                if (!unit.alive)
                {
                    continue;
                }
                bool inReach = false;
                bool onNose = false;
                Geometry(decision, unit, *settings, inReach, onNose);
                tally.blueDecisions += 1.0;
                tally.inReach += inReach ? 1.0 : 0.0;
                tally.onNose += onNose ? 1.0 : 0.0;
                if (ranges != nullptr)
                {
                    observer.Observe(decision, Side::Blue, slot, row.data());
                    ranges->Add(row.data());
                }
            }
            FlyMacroStep(game, copilots.Decide(decision), pilot, reds, &counter, mission, rewards, weights, scratch, macro);
            for (std::size_t slot = 0; slot < count; ++slot)
            {
                double const share = 1.0 / static_cast<double>(count);
                tally.total += share * macro.reward[slot];
                tally.discounted += share * discount * macro.reward[slot];
                for (std::size_t channel = 0; channel < ChannelCount; ++channel)
                {
                    tally.channels[channel] += share * macro.channels[slot][channel];
                }
            }
            discount *= gamma;
        }
        GameState const& end = game.State();
        ++tally.episodes;
        tally.successes += Succeeded(end) ? 1 : 0;
        tally.victories += end.outcome == Outcome::Victory || end.outcome == Outcome::MissionSuccess ? 1 : 0;
        tally.draws += end.outcome == Outcome::TimeLimit ? 1 : 0;
        tally.defeats += end.outcome == Outcome::Defeat ? 1 : 0;
        tally.losses += static_cast<int>(count - LivingCount(end.TeamOf(Side::Blue)));
        for (std::size_t slot = 0; slot < count; ++slot)
        {
            Unit const& unit = end.TeamOf(Side::Blue).units[slot];
            if (unit.loss == LossCause::Boundary)
            {
                ArenaLimit const limit = LimitLeft(end.arena, unit);
                tally.floorLosses += limit == ArenaLimit::Floor ? 1 : 0;
                tally.ceilingLosses += limit == ArenaLimit::Ceiling ? 1 : 0;
                tally.wallLosses += limit == ArenaLimit::Wall ? 1 : 0;
            }
        }
        tally.seconds += end.seconds;
        for (Patrol const& patrol : end.TeamOf(Side::Blue).patrols)
        {
            tally.laps += patrol.laps;
        }
    }
    return tally;
}

/** @brief The validation suite's seeds (eval/validation.json), or the first `episodes` of them. */
std::vector<std::uint32_t> ValidationSeeds(std::string const& project, int episodes)
{
    nlohmann::json const suite = ReadJson(project + "/eval/validation.json");
    std::uint32_t const first = suite.at("seeds").at("first").get<std::uint32_t>();
    int count = suite.at("seeds").at("count").get<int>();
    if (episodes > 0)
    {
        count = episodes;
    }
    std::vector<std::uint32_t> seeds;
    for (int index = 0; index < count; ++index)
    {
        seeds.push_back(first + static_cast<std::uint32_t>(index));
    }
    return seeds;
}

/** @brief Whether a value of the observation is the first entity of its set (the others repeat its features). */
bool FirstOfSet(std::size_t index)
{
    using Observation = Layout::Observation;
    auto const first = [index](std::size_t offset, std::size_t features) { return index >= offset && index < offset + features; };
    return first(Observation::Mates::Offset, Observation::Mates::Features)
        || first(Observation::Enemies::Offset, Observation::Enemies::Features)
        || first(Observation::Objectives::Offset, Observation::Objectives::Features);
}

/** @brief The plain groups, the first entity of each set and every value seen beyond 1 or not finite (index in task.json order). */
void PrintRanges(ObservationRanges const& ranges)
{
    std::printf("\nobservations (%.0f rows): index, min, max, share beyond 1, non-finite\n", ranges.rows);
    for (std::size_t index = 0; index < ranges.minimum.size(); ++index)
    {
        bool const flagged = ranges.beyond[index] > 0.0 || ranges.nonFinite[index] > 0.0;
        bool const plain = index < Layout::Observation::Mates::Offset;
        if (!flagged && !plain && !FirstOfSet(index))
        {
            continue;
        }
        std::printf("%4zu %10.3f %10.3f %8.4f %6.0f\n", index, ranges.minimum[index], ranges.maximum[index],
            ranges.beyond[index] / std::max(ranges.rows, 1.0), ranges.nonFinite[index]);
    }
}

std::vector<std::string> Split(std::string const& text)
{
    std::vector<std::string> names;
    std::stringstream stream(text);
    std::string name;
    while (std::getline(stream, name, ','))
    {
        names.push_back(name);
    }
    return names;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        std::string project;
        std::string stageName;
        int episodes = 0;
        std::string behaviourList = "ace,holdfire,spray,flee,cruise,idle";
        bool observations = false;
        for (int index = 1; index < argc; ++index)
        {
            std::string const option = argv[index];
            if (option == "--observations")
            {
                observations = true;
                continue;
            }
            if (index + 1 >= argc) throw std::runtime_error("missing value of " + option);
            std::string const value = argv[++index];
            if (option == "--project") project = value;
            else if (option == "--stage") stageName = value;
            else if (option == "--episodes") episodes = std::stoi(value);
            else if (option == "--behaviours") behaviourList = value;
            else throw std::runtime_error("unknown option " + option);
        }
        if (project.empty() || stageName.empty())
        {
            std::cerr << "cloudbreak_reward_audit --project DIR --stage NAME [--episodes N] [--behaviours a,b] [--observations]\n";
            return 2;
        }
        auto const settings = WithAce(LoadGameSettings(project));
        MissionControlSettings const mission = LoadMissionControlSettings(project);
        RewardSettings const rewards = LoadRewardSettings(project);
        nlohmann::json const ppo = ReadJson(project + "/training.json").at("ppo");
        double const gamma = ppo.at("gamma").get<double>();
        double const explorationNoise = std::exp(ppo.at("initial_log_std").get<double>());
        Weights const weights = TaskWeights<ChannelCount>(project);
        StageSettings const stage = StageOf(project, stageName);
        std::vector<std::uint32_t> const seeds = ValidationSeeds(project, episodes);
        std::vector<Behaviour> behaviours;
        for (std::string const& name : Split(behaviourList))
        {
            behaviours.push_back(BehaviourOf(name, *settings, explorationNoise));
        }
        ObservationRanges ranges;
        std::vector<Tally> tallies;
        for (std::size_t index = 0; index < behaviours.size(); ++index)
        {
            ObservationRanges* const watched = observations && index == 0 ? &ranges : nullptr;
            tallies.push_back(Audit(settings, mission, rewards, weights, gamma, stage, behaviours[index], seeds, watched));
        }
        std::printf("stage %s, %zu validation episodes per behaviour, copilot decision every %d steps of the game, "
                    "gamma %.6f per decision; per Blue and per episode\n\n",
            stageName.c_str(), seeds.size(), mission.pilotSteps, gamma);
        std::printf("%-22s", "");
        for (Behaviour const& behaviour : behaviours) std::printf("%10s", behaviour.name.c_str());
        std::printf("\n");
        auto const row = [&](char const* name, auto value) {
            std::printf("%-22s", name);
            for (Tally const& tally : tallies) std::printf("%10.2f", value(tally));
            std::printf("\n");
        };
        auto const per = [](Tally const& tally, double value) { return value / std::max(tally.episodes, 1); };
        row("SUCCESS %", [&](Tally const& t) { return 100.0 * t.successes / t.episodes; });
        row("victory %", [&](Tally const& t) { return 100.0 * t.victories / t.episodes; });
        row("draw %", [&](Tally const& t) { return 100.0 * t.draws / t.episodes; });
        row("defeat %", [&](Tally const& t) { return 100.0 * t.defeats / t.episodes; });
        row("blue losses", [&](Tally const& t) { return per(t, t.losses); });
        row("  at the floor", [&](Tally const& t) { return per(t, t.floorLosses); });
        row("  at the ceiling", [&](Tally const& t) { return per(t, t.ceilingLosses); });
        row("  at a wall", [&](Tally const& t) { return per(t, t.wallLosses); });
        row("laps", [&](Tally const& t) { return per(t, t.laps); });
        if (stage.mission == Mission::Patrol)
        {
            auto const leaderSteps = [](Tally const& t) { return std::max(t.patrol.steps, 1); };
            row("gates validated", [&](Tally const& t) { return per(t, t.patrol.gatesValidated); });
            row("gates given back", [&](Tally const& t) { return per(t, t.patrol.gatesForfeited); });
            row("in corridor %", [&](Tally const& t) { return 100.0 * t.patrol.corridorSteps / leaderSteps(t); });
            row("track distance (m)", [&](Tally const& t) { return t.patrol.distanceSum / leaderSteps(t); });
            row("track height (m)", [&](Tally const& t) { return t.patrol.heightSum / leaderSteps(t); });
        }
        row("hits (team)", [&](Tally const& t) { return per(t, t.hits); });
        row("shots (team)", [&](Tally const& t) { return per(t, t.shots); });
        row("length (s)", [&](Tally const& t) { return per(t, t.seconds); });
        row("in reach %", [&](Tally const& t) { return 100.0 * t.inReach / std::max(t.blueDecisions, 1.0); });
        row("in reach+nose %", [&](Tally const& t) { return 100.0 * t.onNose / std::max(t.blueDecisions, 1.0); });
        row("RETURN", [&](Tally const& t) { return per(t, t.total); });
        row("RETURN discounted", [&](Tally const& t) { return per(t, t.discounted); });
        std::printf("\n");
        for (std::size_t channel = 0; channel < ChannelCount; ++channel)
        {
            bool used = false;
            for (Tally const& tally : tallies) used = used || std::abs(tally.channels[channel]) > 1e-9;
            if (used)
            {
                row(Layout::Reward::Names[channel], [&](Tally const& t) { return per(t, t.channels[channel]); });
            }
        }
        if (observations)
        {
            PrintRanges(ranges);
        }
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "cloudbreak_reward_audit: " << error.what() << '\n';
        return 1;
    }
}
