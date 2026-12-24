// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_pilot_audit.cpp
 * @brief Qualifies a stage of the pilot's curriculum before any training: what reference and
 *        faulty pilots achieve and earn on the pilot's course, channel by channel, so that the
 *        gate is shown reachable (the reference flight laws pass it) and the reward shown to
 *        rank them as intended.
 * @details The course, the rewards and the weights are those of the CloudbreakPilot
 * environment (PilotCourse, task.json default weights), the discount config/pilot.json's
 * "gamma" (which training.json repeats), the episodes those of an evaluation suite of the
 * project (`eval/<suite>.json`: validation by default, confirmation for the 100 seeds of the
 * retention rule).
 *
 * Pilots: reference (the flight laws, FlyTowards), neutral (the zero action: the trim of the
 * start), sluggish (the reference's actions times 0.3), bang (full deflection in the
 * reference's direction), jittery (the reference plus a uniform noise of 0.5).
 *
 * The episodes are those ppokit-run plays for the suite: the same seeds, numbered from 0
 * across the suite as its evaluation numbers them (EvaluationSeed), so a stage's audit and the
 * evaluation of a learned pilot fly the same scenarios. --episodes N plays the suite's first N
 * seeds only. The measured time of an episode is the time after the settling of its goals, the
 * only time tracking counts: a stage must leave enough of it for a success to mean something.
 * The course flies free from the centre of the arena: the distance an episode reaches from it
 * (horizontal, in the world plane) tells how far from the tangent point its flights go.
 *
 * Output: one column per pilot, values per episode. SUCCESS % is the share of episodes not lost
 * whose tracking (share of the settled steps within tolerance) reaches the stage's
 * "tracking_required"; "tracking at 92 %" is the tracking that 92 % of the episodes reach, a lost
 * one counting as 0; "safety share" is the share of steps under the course's safety goal; the
 * errors are means over the settled steps; RETURN is the sum of the weighted channels, listed
 * below it one by one. Read it as: the reference must pass the gate, and RETURN must rank it
 * above the faulty pilots. If it does not, the stage or the reward is wrong, not the learner.
 *
 * @verbatim
 * cloudbreak_pilot_audit --project DIR --stage NAME [--suite NAME] [--episodes N]
 * @endverbatim
 */
#include "cloudbreak_pilot_layout.hpp"
#include "combat_rules.hpp"
#include "flight_laws.hpp"
#include "pilot_course.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
/** @brief Layout generated from the pilot project's task.json. */
using Layout = pilot_task::TaskLayout;

/** @brief The pilots compared: the flight laws and four ways of being worse than them. */
enum class Pilot
{
    Reference,
    Neutral,
    Sluggish,
    Bang,
    Jittery
};

/** @brief Columns of the report, in order. */
constexpr std::array<Pilot, 5> Pilots{Pilot::Reference, Pilot::Neutral, Pilot::Sluggish, Pilot::Bang, Pilot::Jittery};

/** @brief Column title of a pilot. */
char const* NameOf(Pilot pilot)
{
    switch (pilot)
    {
    case Pilot::Reference: return "reference";
    case Pilot::Neutral: return "neutral";
    case Pilot::Sluggish: return "sluggish";
    case Pilot::Bang: return "bang";
    case Pilot::Jittery: return "jittery";
    }
    return "?";
}

/** @brief Sums over the episodes of one pilot. */
struct Tally final
{
    int episodes = 0; ///< Episodes flown.
    int successes = 0; ///< Episodes succeeded (PilotCourse::Succeeded).
    int losses = 0; ///< Episodes with the aircraft lost.
    double tracking = 0.0; ///< Sum of the tracking shares.
    /** @brief Tracking of each episode, for the share a gate can ask. */
    std::vector<double> trackings;
    double headingError = 0.0; ///< Sum of the mean heading errors, degrees.
    double climbError = 0.0; ///< Sum of the mean climb angle errors, degrees.
    double airspeedError = 0.0; ///< Sum of the mean airspeed errors, m/s.
    /** @brief Sums over the episodes of the share held on each axis, of the mean time to hold a goal, of the safety share. */
    double headingHeld = 0.0; ///< Heading axis.
    double climbHeld = 0.0; ///< Climb axis.
    double airspeedHeld = 0.0; ///< Airspeed axis.
    double reachSeconds = 0.0; ///< Seconds.
    double safetyShare = 0.0; ///< Share of steps.
    /** @brief Losses by the limit crossed. */
    int floorLosses = 0;
    int ceilingLosses = 0; ///< At the ceiling.
    int wallLosses = 0; ///< At a wall (not finite counts too).
    /** @brief Goals given, and seconds measured (after the settling of their goal), summed over the episodes. */
    double goals = 0.0;
    double measuredSeconds = 0.0; ///< Seconds after settling.
    /** @brief The shortest measured time of an episode. */
    double shortestMeasuredSeconds = 0.0;
    /** @brief The farthest the aircraft went from the centre, horizontally, in metres: over all episodes, and summed. */
    double farthest = 0.0;
    double farthestSum = 0.0; ///< Sum of each episode's farthest distance, m.
    /** @brief Sum of the weighted rewards, undiscounted and discounted by the pilot's gamma, and per channel. */
    double total = 0.0;
    double discounted = 0.0; ///< Discounted from the episode's start.
    std::array<double, PilotChannelCount> channels{}; ///< Undiscounted, per channel.
};

/** @brief Parses a JSON file of the project. @throws nlohmann::json::parse_error. */
nlohmann::json ReadJson(std::string const& file)
{
    std::ifstream input(file);
    return nlohmann::json::parse(input);
}

/** @brief The control actions of a pilot for the course's aircraft and goal. */
std::array<double, ControlActions> ActionsOf(Pilot pilot, PilotCourse const& course, std::mt19937& noise)
{
    Unit const& unit = course.Aircraft();
    std::array<double, ControlActions> actions =
        FlyTowards(course.Goal(), unit.flight, LoadoutOf(course.Game(), unit).aircraft.laws);
    for (double& action : actions)
    {
        switch (pilot)
        {
        case Pilot::Reference: break;
        case Pilot::Neutral: action = 0.0; break;
        case Pilot::Sluggish: action *= 0.3; break;
        case Pilot::Bang: action = action > 0.0 ? 1.0 : (action < 0.0 ? -1.0 : 0.0); break;
        case Pilot::Jittery: action = std::clamp(action + UniformDraw(noise, -0.5, 0.5), -1.0, 1.0); break;
        }
    }
    return actions;
}

/** @brief An episode of an evaluation suite: its seed, and its index in the evaluation campaign. */
struct SuiteEpisode final
{
    std::uint32_t seed = 0; ///< Seed of the suite.
    std::uint32_t index = 0; ///< Position in the campaign, part of the generator's seed.
};

/**
 * @brief The episodes ppokit-run plays for a suite: each seed in turn, its "episodes" episodes
 *        each, numbered from 0 across the suite.
 * @param suite The suite (`eval/<suite>.json`).
 * @param seedCount The number of its seeds to play from the first; 0: all of them.
 * @return The episodes, in the evaluation's order.
 */
std::vector<SuiteEpisode> SuiteEpisodes(nlohmann::json const& suite, int seedCount)
{
    std::uint32_t const first = suite.at("seeds").at("first").get<std::uint32_t>();
    int const count = seedCount > 0 ? seedCount : suite.at("seeds").at("count").get<int>();
    int const perSeed = suite.value("episodes", 1);
    std::vector<SuiteEpisode> episodes;
    for (int seed = 0; seed < count; ++seed)
    {
        for (int repeat = 0; repeat < perSeed; ++repeat)
        {
            episodes.push_back({first + static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(episodes.size())});
        }
    }
    return episodes;
}

/**
 * @brief Flies one pilot over the same episodes as the others and sums what it did and earned.
 * @details The noise generator of the jittery pilot has a fixed seed, so a run is repeatable.
 */
Tally Audit(std::string const& project, PilotStage const& stage, Pilot pilot, std::vector<SuiteEpisode> const& episodes)
{
    PilotCourse course(project, CLOUDBREAK_JSBSIM_DATA_ROOT);
    course.Configure(stage);
    double const gamma = course.Settings().gamma;
    Tally tally;
    std::mt19937 noise(17);
    tally.shortestMeasuredSeconds = stage.maximumSeconds;
    for (SuiteEpisode const& suiteEpisode : episodes)
    {
        std::mt19937 random(EvaluationSeed(suiteEpisode.seed, suiteEpisode.index));
        course.Reset(random);
        double discount = 1.0;
        double farthest = 0.0;
        while (!course.Ended())
        {
            PilotChannelValues const raw = course.Step(ActionsOf(pilot, course, noise));
            ppo::shared::math3d::Vec3 const& position = course.Aircraft().flight.position;
            farthest = std::max(farthest, std::hypot(position.x, position.y));
            for (std::size_t channel = 0; channel < PilotChannelCount; ++channel)
            {
                double const weighted = Layout::Reward::DefaultWeights[channel] * raw[channel];
                tally.channels[channel] += weighted;
                tally.total += weighted;
                tally.discounted += discount * weighted;
            }
            discount *= gamma;
        }
        PilotEpisode const& episode = course.Episode();
        ++tally.episodes;
        tally.successes += course.Succeeded() ? 1 : 0;
        tally.losses += episode.lost ? 1 : 0;
        tally.tracking += episode.Tracking();
        tally.trackings.push_back(episode.lost ? 0.0 : episode.Tracking());
        double const settled = std::max(episode.settledSteps, 1);
        tally.headingError += episode.headingError / settled / ppo::shared::math3d::DegreesToRadians;
        tally.climbError += episode.climbError / settled / ppo::shared::math3d::DegreesToRadians;
        tally.airspeedError += episode.airspeedError / settled;
        tally.headingHeld += episode.Share(episode.headingHeldSteps);
        tally.climbHeld += episode.Share(episode.climbHeldSteps);
        tally.airspeedHeld += episode.Share(episode.airspeedHeldSteps);
        tally.reachSeconds += episode.goalsReached > 0 ? episode.reachSeconds / episode.goalsReached : 0.0;
        tally.safetyShare += static_cast<double>(episode.safetySteps) / std::max(episode.steps, 1);
        tally.floorLosses += episode.lostAtFloor ? 1 : 0;
        tally.ceilingLosses += episode.lostAtCeiling ? 1 : 0;
        tally.wallLosses += episode.lostAtWall ? 1 : 0;
        double const measured = episode.settledSteps * course.Game().arena.timing.DecisionStep();
        tally.goals += episode.goals;
        tally.measuredSeconds += measured;
        tally.shortestMeasuredSeconds = std::min(tally.shortestMeasuredSeconds, measured);
        tally.farthest = std::max(tally.farthest, farthest);
        tally.farthestSum += farthest;
    }
    return tally;
}

} // namespace

/** @brief Audits every pilot on the stage and prints the table described above. */
int main(int argc, char** argv)
{
    try
    {
        std::string project;
        std::string stageName;
        std::string suite = "validation";
        int seeds = 0;
        for (int index = 1; index + 1 < argc; index += 2)
        {
            std::string const option = argv[index];
            std::string const value = argv[index + 1];
            if (option == "--project") project = value;
            else if (option == "--stage") stageName = value;
            else if (option == "--suite") suite = value;
            else if (option == "--episodes") seeds = std::stoi(value);
            else throw std::runtime_error("unknown option " + option);
        }
        if (project.empty() || stageName.empty())
        {
            std::cerr << "cloudbreak_pilot_audit --project DIR --stage NAME [--suite NAME] [--episodes N]\n";
            return 2;
        }
        PilotStage stage{};
        bool found = false;
        nlohmann::json const curriculum = ReadJson(project + "/curriculum.json");
        for (nlohmann::json const& entry : curriculum.at("stages"))
        {
            if (entry.at("name") == stageName)
            {
                stage = ParsePilotStage(stageName, entry.at("payload").dump());
                found = true;
            }
        }
        if (!found)
        {
            throw std::runtime_error("no stage '" + stageName + "' in the pilot's curriculum.json");
        }
        std::vector<SuiteEpisode> const suiteEpisodes = SuiteEpisodes(ReadJson(project + "/eval/" + suite + ".json"), seeds);
        std::vector<Tally> tallies;
        for (Pilot pilot : Pilots)
        {
            tallies.push_back(Audit(project, stage, pilot, suiteEpisodes));
        }
        std::printf("pilot stage %s, %zu %s episodes per pilot, per episode (tracking required %.2f)\n\n",
            stageName.c_str(), suiteEpisodes.size(), suite.c_str(), stage.trackingRequired);
        std::printf("%-22s", "");
        for (Pilot pilot : Pilots) std::printf("%11s", NameOf(pilot));
        std::printf("\n");
        auto const row = [&](char const* name, auto value) {
            std::printf("%-22s", name);
            for (Tally const& tally : tallies) std::printf("%11.3f", value(tally));
            std::printf("\n");
        };
        auto const per = [](Tally const& tally, double value) { return value / std::max(tally.episodes, 1); };
        row("SUCCESS %", [&](Tally const& t) { return 100.0 * t.successes / t.episodes; });
        row("lost %", [&](Tally const& t) { return 100.0 * t.losses / t.episodes; });
        row("tracking", [&](Tally const& t) { return per(t, t.tracking); });
        // The tracking 92 % of the episodes reach: the most a gate at 0.92 can ask of this pilot.
        row("tracking at 92 %", [&](Tally const& t) {
            std::vector<double> sorted = t.trackings;
            std::sort(sorted.begin(), sorted.end());
            return sorted[static_cast<std::size_t>(std::floor(0.08 * static_cast<double>(sorted.size())))];
        });
        row("lost at floor %", [&](Tally const& t) { return 100.0 * t.floorLosses / t.episodes; });
        row("lost at ceiling %", [&](Tally const& t) { return 100.0 * t.ceilingLosses / t.episodes; });
        row("lost at wall %", [&](Tally const& t) { return 100.0 * t.wallLosses / t.episodes; });
        row("heading held", [&](Tally const& t) { return per(t, t.headingHeld); });
        row("climb held", [&](Tally const& t) { return per(t, t.climbHeld); });
        row("airspeed held", [&](Tally const& t) { return per(t, t.airspeedHeld); });
        row("time to hold (s)", [&](Tally const& t) { return per(t, t.reachSeconds); });
        row("safety share", [&](Tally const& t) { return per(t, t.safetyShare); });
        row("goals", [&](Tally const& t) { return per(t, t.goals); });
        row("measured time (s)", [&](Tally const& t) { return per(t, t.measuredSeconds); });
        row("shortest measured (s)", [&](Tally const& t) { return t.shortestMeasuredSeconds; });
        row("from centre, mean (km)", [&](Tally const& t) { return per(t, t.farthestSum) / 1000.0; });
        row("from centre, farthest (km)", [&](Tally const& t) { return t.farthest / 1000.0; });
        row("heading error (deg)", [&](Tally const& t) { return per(t, t.headingError); });
        row("climb error (deg)", [&](Tally const& t) { return per(t, t.climbError); });
        row("airspeed error (m/s)", [&](Tally const& t) { return per(t, t.airspeedError); });
        row("RETURN", [&](Tally const& t) { return per(t, t.total); });
        row("RETURN discounted", [&](Tally const& t) { return per(t, t.discounted); });
        std::printf("\n");
        for (std::size_t channel = 0; channel < PilotChannelCount; ++channel)
        {
            row(Layout::Reward::Names[channel], [&](Tally const& t) { return per(t, t.channels[channel]); });
        }
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "cloudbreak_pilot_audit: " << error.what() << '\n';
        return 1;
    }
}
