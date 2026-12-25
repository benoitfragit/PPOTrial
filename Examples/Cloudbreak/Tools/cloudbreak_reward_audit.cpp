// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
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
 * environment's own macro step), against the stage's scripted Reds. The weights are
 * task.json's, the discount of a decision training.json's "gamma", the seeds those of the
 * validation suite (eval/validation.json). Every seed is drawn as the first episode of a
 * campaign (seed times the spread, no episode index), so beyond the first seed the scenarios are
 * not the ones ppokit-run's evaluation plays.
 *
 * Behaviours: ace (the reference of the combat stages: the `fighter` tactic with the Blues'
 * loadout, pursuing an enemy wherever it is), the name of any red type of the project (the
 * scripted pilot of that type flies the Blues: `sentinel` flies the patrol's racetrack, `wolf`
 * a pincer), and rules: holdfire (the ace that never launches), spray (the ace that launches
 * at the first lock, whatever the distance), flee (away from the nearest enemy), cruise (start
 * heading and altitude), idle (the zero action: hold the heading, level, mid-range airspeed).
 *
 * With --observations, the blue observations of the first behaviour are checked: per feature
 * of task.json, the range seen and the share of values beyond 1 in magnitude (saturation).
 *
 * Output: one column per behaviour. SUCCESS, victory, draw (time limit) and defeat are shares of
 * the episodes; losses, laps, hits, missiles and length are means per episode for the team; "in
 * launch distance" is the share of living Blue decisions with a Red within the missile's
 * "launchDistance", "+cone" also inside its seeker cone. RETURN and the channel rows are the
 * weighted rewards averaged over the team's Blues; channels no behaviour earned are left out.
 * A sound stage shows the ace succeeding often enough to pass the gate and earning more than the
 * faulty behaviours; a faulty one earning more means the reward teaches that fault.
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
#include "scripted_pilot.hpp"
#include "stage.hpp"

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
/** @brief One weight per reward channel. */
using Weights = std::array<double, ChannelCount>;
/** @brief Layout generated from the copilots' task.json. */
using Layout = task::TaskLayout;

/** @brief The rule behaviours; any other name is a red type. */
enum class Rule
{
    Scripted, ///< The scripted pilot of a red type (or the ace) as it is.
    HoldFire, ///< The ace with the launch always off.
    Spray,    ///< The ace with the launch always asked.
    Flee,     ///< Heading away from the nearest Red.
    Cruise,   ///< Start heading and altitude.
    Idle      ///< Zero action.
};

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
    std::string name;            ///< Column title.
    Rule rule = Rule::Scripted;  ///< What it overrides.
    int redType = -1;            ///< Red type whose tactic the Blues fly; -1 when there is none.
};

/** @brief The behaviour a command line name asks. @throws std::runtime_error on an unknown red type. */
Behaviour BehaviourOf(std::string const& name, GameSettings const& settings)
{
    Behaviour behaviour{name, Rule::Scripted, -1};
    if (name == "holdfire") behaviour.rule = Rule::HoldFire;
    else if (name == "spray") behaviour.rule = Rule::Spray;
    else if (name == "flee") behaviour.rule = Rule::Flee;
    else if (name == "cruise") behaviour.rule = Rule::Cruise;
    else if (name == "idle") behaviour.rule = Rule::Idle;
    std::string const type = behaviour.rule == Rule::Scripted ? name : AceName;
    behaviour.redType = RedTypeIndex(settings, type);
    if (behaviour.redType < 0 && behaviour.rule != Rule::Cruise && behaviour.rule != Rule::Flee && behaviour.rule != Rule::Idle)
    {
        throw std::runtime_error("no red type '" + type + "' in the project");
    }
    return behaviour;
}

/** @brief What a behaviour achieved and earned over the episodes. */
struct Tally final
{
    int episodes = 0; ///< Episodes played.
    int successes = 0; ///< As the "success" metric of the environment.
    int victories = 0; ///< Victories and accomplished missions.
    int draws = 0; ///< Ended at the time limit.
    int defeats = 0; ///< Defeats.
    int losses = 0; ///< Blues lost.
    int laps = 0; ///< Patrol laps of the team.
    double hits = 0.0; ///< Hits dealt by the team.
    double missiles = 0.0; ///< Launches.
    double missileHits = 0.0; ///< Destroyed by missiles.
    double seconds = 0.0; ///< Episode time, s.
    double inReach = 0.0; ///< Blue decisions with a Red in launch distance.
    double onNose = 0.0; ///< Of those, also in the seeker cone.
    double blueDecisions = 0.0; ///< Living Blue decisions.
    double total = 0.0; ///< Mean reward per Blue.
    double discounted = 0.0; ///< The same, discounted per decision.
    Weights channels{}; ///< Mean per Blue, per channel, weighted.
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

/** @brief Parses a JSON file of the project. @throws nlohmann::json::parse_error. */
nlohmann::json ReadJson(std::string const& file)
{
    std::ifstream input(file);
    return nlohmann::json::parse(input);
}

/** @brief The copilots of the blue team for one behaviour. */
class Copilots final
{
public:
    /** @brief Copies what it needs; one object serves all the episodes of a behaviour. */
    Copilots(std::shared_ptr<GameSettings const> settings, MissionControlSettings const& mission, Behaviour behaviour)
        : settings_(std::move(settings)), mission_(mission), behaviour_(std::move(behaviour)), scripted_(settings_)
    {
    }

    /** @brief Starts the scripted pilot and notes each Blue's start heading and altitude. */
    void Reset(GameState const& state, std::mt19937& random)
    {
        scripted_.Reset(Typed(state), Side::Blue, random);
        for (std::size_t slot = 0; slot < state.TeamOf(Side::Blue).count; ++slot)
        {
            Unit const& unit = state.TeamOf(Side::Blue).units[slot];
            course_[slot] = unit.flight.attitude.heading;
            altitude_[slot] = unit.flight.altitude;
        }
    }

    /** @brief The blue commands of a decision, after the round trip through the action space. */
    TeamCommands Decide(GameState const& state)
    {
        // The scripted tactic first; the rule then overrides what it differs in.
        TeamCommands commands{};
        Team const& blues = state.TeamOf(Side::Blue);
        if (behaviour_.redType >= 0 && behaviour_.rule != Rule::Flee && behaviour_.rule != Rule::Cruise
            && behaviour_.rule != Rule::Idle)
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
            case Rule::HoldFire: command.launch = false; break;
            case Rule::Spray: command.launch = true; break;
            case Rule::Flee: command.goal = Wander(state, unit, slot, AwayFromNearest(state, unit), laws); break;
            case Rule::Cruise: command.goal = Wander(state, unit, slot, course_[slot], laws); break;
            case Rule::Idle: command.goal = GoalOfAction(GoalAction{}, unit.flight, laws, mission_); break;
            case Rule::Scripted: break;
            }
            // Round trip through the action: a behaviour can ask nothing a learned copilot cannot.
            GoalAction const action = ActionOfGoal(command.goal, unit.flight, laws, mission_);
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
     * @brief A goal on a heading at the start's altitude, back towards the centre past 80 % of the
     *        arena's half size. It asks 100 m/s, which the action bounds to the project's range.
     */
    FlightGoal Wander(GameState const& state, Unit const& unit, std::size_t slot, double heading, FlightLaws const& laws)
    {
        if (std::abs(unit.flight.position.x) > 0.8 * state.arena.halfNorth
            || std::abs(unit.flight.position.y) > 0.8 * state.arena.halfEast)
        {
            // In the local horizon, where the heading goal is read.
            heading = ppo::shared::math3d::HeadingOf(
                ppo::shared::aircraft3d::ToLocal(unit.flight.localAxes, Vec3{-unit.flight.position.x, -unit.flight.position.y, 0.0}));
            course_[slot] = heading;
        }
        return FlightGoal{heading, ClimbTowards(altitude_[slot], unit.flight, laws), 100.0};
    }

    /** @brief Heading (in the unit's local horizon) away from the nearest living Red; its own heading without one. */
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
                heading = ppo::shared::math3d::HeadingOf(ppo::shared::aircraft3d::ToLocal(unit.flight.localAxes, away));
            }
        }
        return heading;
    }

    std::shared_ptr<GameSettings const> settings_;  ///< Settings holding the ace.
    MissionControlSettings mission_;                ///< Action ranges of the copilot.
    Behaviour behaviour_;                           ///< What this team does.
    ScriptedPilot scripted_;                        ///< Tactic of the scripted behaviours.
    std::array<double, TeamCapacity> course_{};     ///< Heading held by cruise, rad.
    std::array<double, TeamCapacity> altitude_{};   ///< Altitude held by flee and cruise, m.
};

/** @brief The stage's scripted Reds, deciding at every step of the game. */
class ScriptedReds final : public OpponentPilot
{
public:
    /** @brief Keeps a reference to the Reds' pilot. */
    explicit ScriptedReds(ScriptedPilot& pilot) : pilot_(pilot) {}
    void Command(GameState const& state, int /*substep*/, TeamCommands& commands) override
    {
        pilot_.Decide(state, Side::Red, commands);
    }

private:
    ScriptedPilot& pilot_; ///< Reds' pilot.
};

/** @brief Counts the blue team's launches and hits at every step of the game. */
class FireCounter final : public StepWatcher
{
public:
    /** @brief Adds into the behaviour's tally. */
    explicit FireCounter(Tally& tally) : tally_(tally) {}
    /** @brief Reads the step's events of each Blue. */
    void Stepped(GameState const& state) override
    {
        Team const& blues = state.TeamOf(Side::Blue);
        for (std::size_t slot = 0; slot < blues.count; ++slot)
        {
            tally_.hits += blues.units[slot].events.hitsDealt;
            tally_.missiles += blues.units[slot].events.launched ? 1.0 : 0.0;
            tally_.missileHits += blues.units[slot].events.missileHits;
        }
    }

private:
    Tally& tally_; ///< Where the counts go.
};

/**
 * @brief Whether a living Red is within the launch distance of a Blue's missile, and within
 *        its seeker cone besides (a launch would lock it). Both flags are only ever set, never
 *        cleared, and stay as they are for an aircraft without missile.
 */
void Geometry(GameState const& state, Unit const& blue, GameSettings const& settings, bool& inReach, bool& onNose)
{
    MissileType const& missile = LoadoutOf(settings, blue).missile;
    if (!missile.Carried())
    {
        return;
    }
    Team const& reds = state.TeamOf(Side::Red);
    Vec3 const nose = ppo::shared::aircraft3d::WorldNose(blue.flight);
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Unit const& red = reds.units[slot];
        if (!red.alive)
        {
            continue;
        }
        Vec3 const line = red.flight.position - blue.flight.position;
        double const distance = ppo::shared::math3d::Norm(line);
        bool const near = distance <= missile.launchDistance;
        double const cosine = ppo::shared::math3d::Dot(nose, line) / std::max(distance, 1e-9);
        inReach = inReach || near;
        onNose = onNose || (near && std::acos(std::clamp(cosine, -1.0, 1.0)) <= missile.seekerCone);
    }
}

/** @brief Ranges of the blue observations, per value of task.json's observation. */
struct ObservationRanges final
{
    /** @brief Per value of the observation: extremes seen, rows beyond 1 in magnitude, rows not finite. */
    std::vector<double> minimum = std::vector<double>(Layout::Observation::Size, std::numeric_limits<double>::infinity());
    /** @brief Largest value seen. */
    std::vector<double> maximum = std::vector<double>(Layout::Observation::Size, -std::numeric_limits<double>::infinity());
    std::vector<double> beyond = std::vector<double>(Layout::Observation::Size, 0.0); ///< Rows beyond 1 in magnitude.
    std::vector<double> nonFinite = std::vector<double>(Layout::Observation::Size, 0.0); ///< Rows not finite.
    double rows = 0.0; ///< Observations added.

    /** @brief Adds one observation row. */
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

/**
 * @brief Plays one behaviour over the seeds, through the environment's own FlyMacroStep.
 * @param settings Game settings, the ace included.
 * @param mission Decision rate, goal ranges and pilot.
 * @param rewards config/rewards.json.
 * @param weights Weights of the channels.
 * @param stage Stage flown.
 * @param behaviour What the Blues do.
 * @param seeds One episode per seed.
 * @param gamma Discount of one copilot decision (training.json), for the discounted return.
 * @param ranges When not null, receives the Blues' observations at each decision.
 */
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
    FireCounter counter(tally);
    Copilots copilots(settings, mission, behaviour);
    Observer const observer(settings);
    std::vector<float> row(Layout::Observation::Size);
    GameState scratch{};
    MacroStepRewards macro{};
    for (std::uint32_t const seed : seeds)
    {
        // The environment's evaluation generator with episode index 0 (see the file header).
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

/** @brief Splits the comma separated list of behaviours. */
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

/** @brief Audits each behaviour on the stage and prints the table described above. */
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
        double const gamma = ReadJson(project + "/training.json").at("ppo").at("gamma").get<double>();
        Weights const& weights = Layout::Reward::DefaultWeights;
        StageSettings const stage = StageOf(project, stageName);
        std::vector<std::uint32_t> const seeds = ValidationSeeds(project, episodes);
        std::vector<Behaviour> behaviours;
        for (std::string const& name : Split(behaviourList))
        {
            behaviours.push_back(BehaviourOf(name, *settings));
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
        row("laps", [&](Tally const& t) { return per(t, t.laps); });
        row("hits (team)", [&](Tally const& t) { return per(t, t.hits); });
        row("missiles (team)", [&](Tally const& t) { return per(t, t.missiles); });
        row("missile hits (team)", [&](Tally const& t) { return per(t, t.missileHits); });
        row("length (s)", [&](Tally const& t) { return per(t, t.seconds); });
        row("in launch distance %", [&](Tally const& t) { return 100.0 * t.inReach / std::max(t.blueDecisions, 1.0); });
        row("in launch distance+cone %", [&](Tally const& t) { return 100.0 * t.onNose / std::max(t.blueDecisions, 1.0); });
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
