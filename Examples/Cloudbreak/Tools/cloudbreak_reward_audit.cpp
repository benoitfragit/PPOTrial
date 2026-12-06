/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_reward_audit.cpp
 * @brief Audits the rewards of a combat stage: what typical Blue behaviours earn, channel by
 *        channel, against the stage's scripted Reds, so that the reward can be checked to
 *        rank them as intended (a skilled fight above a passive one, above fleeing) before
 *        hours of training are spent on it.
 * @details Each behaviour flies every Blue with a scripted pilot of the project
 * (Pilots/ScriptedPilot) on a copy of the state where the Blues carry a red type, or with a
 * simple rule. The game, the Reds and the rewards are those of an environment of ppokit-run:
 * the same Game, the same ScriptedPilot for the Reds, and every Blue's channels weighted by
 * task.json's default weights (WeightedReward). Returns are summed per Blue, undiscounted
 * and discounted by the training's gamma, then averaged over the Blues and the episodes.
 *
 * Behaviours: ace (the `fighter` red type: pursues, leads and fires when aimed), holdfire
 * (ace without firing), spray (ace that keeps the trigger
 * pulled), flee (turns away from the nearest enemy and holds its altitude), cruise (holds its
 * start heading and altitude, never fires).
 *
 * @verbatim
 * cloudbreak_reward_audit --project DIR --stage NAME [--episodes N] [--gamma G]
 * @endverbatim
 */
#include "flight_laws.hpp"
#include "combat_rules.hpp"
#include "game.hpp"
#include "rewards.hpp"
#include "rules.hpp"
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
#include <string>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using Weights = std::array<double, ChannelCount>;

/** @brief How the Blues are flown. */
enum class Behaviour
{
    Ace,
    HoldFire,
    Spray,
    Flee,
    Cruise
};

constexpr std::array<Behaviour, 5> Behaviours{
    Behaviour::Ace, Behaviour::HoldFire, Behaviour::Spray, Behaviour::Flee, Behaviour::Cruise};

char const* NameOf(Behaviour behaviour)
{
    switch (behaviour)
    {
    case Behaviour::Ace: return "ace";
    case Behaviour::HoldFire: return "holdfire";
    case Behaviour::Spray: return "spray";
    case Behaviour::Flee: return "flee";
    case Behaviour::Cruise: return "cruise";
    }
    return "?";
}

/** @brief What a behaviour earned over the episodes. */
struct Tally final
{
    int episodes = 0;
    int victories = 0;
    int draws = 0;
    int defeats = 0;
    double hits = 0.0;
    double shots = 0.0;
    double steps = 0.0;
    /** @brief Closest a Blue came to a Red, in metres, summed over the episodes. */
    double closest = 0.0;
    /** @brief Blue steps with a living Red within the reach of its gun, and with it within 10 degrees of its nose besides. */
    double inReach = 0.0;
    double onNose = 0.0;
    double blueSteps = 0.0;
    double total = 0.0;
    double discounted = 0.0;
    std::array<double, ChannelCount> channels{};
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

/** @brief The Blues' commands of a behaviour. */
class BluePilots final
{
public:
    BluePilots(std::shared_ptr<GameSettings const> settings, Behaviour behaviour)
        : settings_(std::move(settings)), behaviour_(behaviour), pilot_(settings_)
    {
        type_ = RedTypeIndex(*settings_, "fighter");
        if (type_ < 0)
        {
            throw std::runtime_error("the project has no red type for the behaviour");
        }
    }

    void Reset(GameState const& state, std::mt19937& random)
    {
        GameState typed = Typed(state);
        pilot_.Reset(typed, Side::Blue, random);
        for (std::size_t slot = 0; slot < state.TeamOf(Side::Blue).count; ++slot)
        {
            Unit const& unit = state.TeamOf(Side::Blue).units[slot];
            course_[slot] = unit.flight.attitude.heading;
            altitude_[slot] = unit.flight.position.z;
        }
    }

    TeamCommands Decide(GameState const& state)
    {
        TeamCommands commands{};
        Team const& blues = state.TeamOf(Side::Blue);
        if (behaviour_ == Behaviour::Flee || behaviour_ == Behaviour::Cruise)
        {
            for (std::size_t slot = 0; slot < blues.count; ++slot)
            {
                Unit const& unit = blues.units[slot];
                if (!unit.alive)
                {
                    continue;
                }
                FlightLaws const& laws = settings_->blue.aircraft.laws;
                double heading = course_[slot];
                if (behaviour_ == Behaviour::Flee)
                {
                    heading = AwayFromNearest(state, unit);
                }
                // Back towards the centre near a wall, as every scripted pilot does.
                if (std::abs(unit.flight.position.x) > 0.8 * state.arena.halfNorth
                    || std::abs(unit.flight.position.y) > 0.8 * state.arena.halfEast)
                {
                    heading = std::atan2(-unit.flight.position.y, -unit.flight.position.x);
                    course_[slot] = heading;
                }
                FlightGoal const goal{heading, ClimbTowards(altitude_[slot], unit.flight, laws), 100.0};
                commands[slot].controls = FlyTowards(goal, unit.flight, laws);
            }
            return commands;
        }
        pilot_.Decide(Typed(state), Side::Blue, commands);
        for (std::size_t slot = 0; slot < blues.count; ++slot)
        {
            if (behaviour_ == Behaviour::HoldFire)
            {
                commands[slot].fire = false;
            }
            if (behaviour_ == Behaviour::Spray)
            {
                commands[slot].fire = true;
            }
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
            blues.units[slot].redType = type_;
        }
        return typed;
    }

    static double AwayFromNearest(GameState const& state, Unit const& unit)
    {
        Team const& reds = state.TeamOf(Side::Red);
        double nearest = 1e300;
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
    Behaviour behaviour_;
    ScriptedPilot pilot_;
    int type_ = -1;
    std::array<double, TeamCapacity> course_{};
    std::array<double, TeamCapacity> altitude_{};
};

/** @brief Where a Blue stands on the living Reds: the nearest one's distance, and whether one is in its gun's reach, and near its nose there. */
struct Geometry final
{
    double distance = std::numeric_limits<double>::infinity();
    bool inReach = false;
    bool onNose = false;
};

Geometry BestGeometry(GameState const& state, Unit const& blue, GameSettings const& settings)
{
    constexpr double NoseCone = 10.0 * ppo::shared::math3d::Pi / 180.0;
    Geometry geometry;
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
        geometry.distance = std::min(geometry.distance, distance);
        double const reach = GunReach(settings, blue, red.flight.position);
        bool const inReach = reach >= 0.0 && reach <= 1.0;
        geometry.inReach = geometry.inReach || inReach;
        double const cosine = ppo::shared::math3d::Dot(nose, line) / std::max(distance, 1e-9);
        geometry.onNose = geometry.onNose || (inReach && std::acos(std::clamp(cosine, -1.0, 1.0)) <= NoseCone);
    }
    return geometry;
}

Tally Audit(std::shared_ptr<GameSettings const> const& settings, RewardSettings const& rewards, Weights const& weights,
    StageSettings const& stage, Behaviour behaviour, int episodes, double gamma)
{
    Tally tally;
    Game game(settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(stage);
    ScriptedPilot reds(settings);
    BluePilots blues(settings, behaviour);
    for (int episode = 0; episode < episodes; ++episode)
    {
        std::mt19937 random(1000u + static_cast<unsigned>(episode));
        game.Reset(random);
        reds.Reset(game.State(), Side::Red, random);
        blues.Reset(game.State(), random);
        std::size_t const count = game.State().TeamOf(Side::Blue).count;
        double discount = 1.0;
        int steps = 0;
        double closest = std::numeric_limits<double>::infinity();
        while (game.State().outcome == Outcome::Running)
        {
            GameState const before = game.State();
            TeamCommands red{};
            reds.Decide(before, Side::Red, red);
            TeamCommands const blue = blues.Decide(before);
            game.Step(blue, red);
            GameState const& after = game.State();
            for (std::size_t slot = 0; slot < count; ++slot)
            {
                RewardContext const context{before, after, Side::Blue, slot, *settings, rewards};
                ChannelValues const raw = AllChannels(context);
                double const reward = WeightedReward(raw, weights, rewards) / static_cast<double>(count);
                tally.total += reward;
                tally.discounted += discount * reward;
                for (std::size_t channel = 0; channel < ChannelCount; ++channel)
                {
                    tally.channels[channel] += weights[channel] * raw[channel] / static_cast<double>(count);
                }
                Unit const& unit = after.TeamOf(Side::Blue).units[slot];
                tally.hits += unit.events.hitsDealt;
                tally.shots += unit.events.fired ? 1.0 : 0.0;
                Unit const& flown = before.TeamOf(Side::Blue).units[slot];
                if (flown.alive)
                {
                    Geometry const geometry = BestGeometry(before, flown, *settings);
                    closest = std::min(closest, geometry.distance);
                    tally.blueSteps += 1.0;
                    tally.inReach += geometry.inReach ? 1.0 : 0.0;
                    tally.onNose += geometry.onNose ? 1.0 : 0.0;
                }
            }
            discount *= gamma;
            ++steps;
        }
        tally.steps += steps;
        tally.closest += std::isfinite(closest) ? closest : 0.0;
        ++tally.episodes;
        Outcome const outcome = game.State().outcome;
        tally.victories += outcome == Outcome::Victory ? 1 : 0;
        tally.draws += outcome == Outcome::TimeLimit ? 1 : 0;
        tally.defeats += outcome == Outcome::Defeat ? 1 : 0;
    }
    return tally;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        std::string project;
        std::string stageName;
        int episodes = 40;
        double gamma = 0.99;
        for (int index = 1; index + 1 < argc; index += 2)
        {
            std::string const option = argv[index];
            std::string const value = argv[index + 1];
            if (option == "--project") project = value;
            else if (option == "--stage") stageName = value;
            else if (option == "--episodes") episodes = std::stoi(value);
            else if (option == "--gamma") gamma = std::stod(value);
            else throw std::runtime_error("unknown option " + option);
        }
        if (project.empty() || stageName.empty())
        {
            std::cerr << "cloudbreak_reward_audit --project DIR --stage NAME [--episodes N] [--gamma G]\n";
            return 2;
        }
        auto const settings = std::make_shared<GameSettings const>(LoadGameSettings(project));
        RewardSettings const rewards = LoadRewardSettings(project);
        Weights const& weights = task::TaskLayout::Reward::DefaultWeights;
        StageSettings const stage = StageOf(project, stageName);
        std::vector<Tally> tallies;
        for (Behaviour behaviour : Behaviours)
        {
            tallies.push_back(Audit(settings, rewards, weights, stage, behaviour, episodes, gamma));
        }
        std::printf("stage %s, %d episodes per behaviour, per Blue and per episode\n\n", stageName.c_str(), episodes);
        std::printf("%-20s", "");
        for (Behaviour behaviour : Behaviours) std::printf("%10s", NameOf(behaviour));
        std::printf("\n");
        auto const row = [&](char const* name, auto value) {
            std::printf("%-20s", name);
            for (Tally const& tally : tallies) std::printf("%10.2f", value(tally));
            std::printf("\n");
        };
        auto const per = [](Tally const& tally, double value) { return value / tally.episodes; };
        row("victory %", [&](Tally const& t) { return 100.0 * t.victories / t.episodes; });
        row("draw %", [&](Tally const& t) { return 100.0 * t.draws / t.episodes; });
        row("defeat %", [&](Tally const& t) { return 100.0 * t.defeats / t.episodes; });
        row("hits (team)", [&](Tally const& t) { return per(t, t.hits); });
        row("shots (team)", [&](Tally const& t) { return per(t, t.shots); });
        row("length (s)", [&](Tally const& t) { return per(t, t.steps) * settings->arena.timing.DecisionStep(); });
        row("closest (m)", [&](Tally const& t) { return per(t, t.closest); });
        row("in reach %", [&](Tally const& t) { return 100.0 * t.inReach / std::max(t.blueSteps, 1.0); });
        row("in reach+nose %", [&](Tally const& t) { return 100.0 * t.onNose / std::max(t.blueSteps, 1.0); });
        row("RETURN", [&](Tally const& t) { return per(t, t.total); });
        row("RETURN discounted", [&](Tally const& t) { return per(t, t.discounted); });
        std::printf("\n");
        for (std::size_t channel = 0; channel < ChannelCount; ++channel)
        {
            bool used = false;
            for (Tally const& tally : tallies) used = used || std::abs(tally.channels[channel]) > 1e-9;
            if (used)
            {
                row(task::TaskLayout::Reward::Names[channel], [&](Tally const& t) { return per(t, t.channels[channel]); });
            }
        }
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "cloudbreak_reward_audit: " << error.what() << '\n';
        return 1;
    }
}
