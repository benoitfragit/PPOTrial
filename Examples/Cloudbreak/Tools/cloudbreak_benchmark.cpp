// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_benchmark.cpp
 * @brief Measures how fast Cloudbreak environments step: decision steps per second, with
 *        one environment per thread, and the ratio to real time.
 * @details Each thread owns a Game, an Observer and the rewards' settings, like an
 * environment of ppokit-run, and plays episodes of a stage with small random commands. A
 * step is one step of the game: the snapshot, the decisions of the Reds, the game step (JSBSim
 * at its physics rate), every Blue's observation and every Blue's reward channels. The Reds are
 * scripted pilots, or with `--opponent frozen` the project's frozen policy (its BEST, else its
 * LATEST) whose goals the project's pilot flies, as in a self-play stage.
 *
 * The figure is a measure of the game's cost, not of a training run: a copilot decision of the
 * environment spans config/mission_control.json "pilot_steps" steps, observes once per decision,
 * queries the frozen policy once per decision and flies the Blues with the pilot. Here the Blues
 * take raw controls, the observation and the frozen policy run at every step, and the learner,
 * the lidar of the world rows and the world rows themselves are absent. The arena size and the
 * time limit of the stage are fixed in the code.
 *
 * @verbatim
 * cloudbreak_benchmark --project DIR [--blue N] [--red N [--red-type NAME] [--opponent scripted|frozen]]
 *                      [--threads N] [--seconds S]
 * @endverbatim
 */
#include "frozen_policy_pilot.hpp"
#include "game.hpp"
#include "goal_pilot.hpp"
#include "mission_control.hpp"
#include "observation.hpp"
#include "rewards.hpp"
#include "scripted_pilot.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;

/** @brief Command line of the tool. */
struct Options final
{
    std::string project; ///< Project folder.
    std::size_t blue = 1; ///< Blue aircraft.
    /** @brief Scripted Reds; with some, the stage is a combat against the red type `redType`. */
    std::size_t red = 0;
    std::string redType = "fighter"; ///< Type of the scripted Reds.
    /** @brief The Reds are flown by the project's frozen policy, with the rules of self-play. */
    bool frozen = false;
    std::size_t threads = 1; ///< One environment per thread.
    double seconds = 3.0; ///< Wall-clock duration of the measure, s.
};

/** @brief Reads the "--name value" pairs. @throws std::invalid_argument on an unknown or inconsistent option. */
Options ParseOptions(int argc, char** argv)
{
    Options options;
    for (int index = 1; index + 1 < argc; index += 2)
    {
        std::string const option = argv[index];
        std::string const value = argv[index + 1];
        if (option == "--project")
        {
            options.project = value;
        }
        else if (option == "--blue")
        {
            options.blue = std::stoul(value);
        }
        else if (option == "--red")
        {
            options.red = std::stoul(value);
        }
        else if (option == "--red-type")
        {
            options.redType = value;
        }
        else if (option == "--opponent" && (value == "scripted" || value == "frozen"))
        {
            options.frozen = value == "frozen";
        }
        else if (option == "--threads")
        {
            options.threads = std::stoul(value);
        }
        else if (option == "--seconds")
        {
            options.seconds = std::stod(value);
        }
        else
        {
            throw std::invalid_argument("unknown option '" + option + "'");
        }
    }
    if (options.project.empty() || options.blue == 0 || options.threads == 0 || options.seconds <= 0.0
        || (options.frozen && options.red == 0))
    {
        throw std::invalid_argument("usage: cloudbreak_benchmark --project DIR [--blue N] [--red N [--red-type NAME] "
            "[--opponent scripted|frozen]] [--threads N] [--seconds S]");
    }
    return options;
}

/** @brief One environment stepping for `seconds`; returns the decision steps it played. */
std::uint64_t StepFor(Options const& options, std::uint32_t seed)
{
    auto const settings = std::make_shared<GameSettings const>(LoadGameSettings(options.project));
    RewardSettings const rewards = LoadRewardSettings(options.project);
    Game game(settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    Observer const observer(settings);
    ScriptedPilot redPilot(settings);
    FrozenPolicyPilot frozenPilot(options.project, CLOUDBREAK_PROGRAM_REGISTRY);
    MissionControlSettings const mission = LoadMissionControlSettings(options.project);
    GoalPilot pilot(settings, mission.pilot, CLOUDBREAK_PROGRAM_REGISTRY);
    if (options.frozen && !frozenPilot.Adopt())
    {
        throw std::runtime_error("the project has no BEST and no LATEST to fly the Reds");
    }
    std::string stage = "{\"blue\":" + std::to_string(options.blue) + ",\"arena_km\":15,\"max_seconds\":300,";
    if (options.red > 0)
    {
        stage += "\"mission\":\"combat\",\"red\":" + std::to_string(options.red) + ",\"red_types\":{\""
            + options.redType + "\":1},\"opponent\":\"" + (options.frozen ? "frozen" : "scripted") + "\"}";
    }
    else
    {
        stage += "\"mission\":\"patrol\"}";
    }
    // A synthetic stage of the asked size, so that any N against M can be measured.
    game.Configure(ParseStage("benchmark", stage));
    std::mt19937 random(seed);
    auto const startEpisode = [&] {
        game.Reset(random, options.frozen);
        if (options.frozen)
        {
            frozenPilot.StartEpisode();
        }
        else
        {
            redPilot.Reset(game.State(), Side::Red, random);
        }
    };
    startEpisode();
    std::vector<float> observation(ObservationSize());
    std::uint64_t steps = 0;
    double sink = 0.0;
    auto const start = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < options.seconds)
    {
        GameState const before = game.State();
        TeamCommands commands{};
        for (std::size_t slot = 0; slot < options.blue; ++slot)
        {
            for (double& control : commands[slot].controls)
            {
                control = UniformDraw(random, -0.2, 0.2);
            }
            // Blues that fire whenever their gun allows: the bullets in flight are part of the work.
            commands[slot].fire = options.red > 0;
        }
        TeamCommands red{};
        if (options.frozen)
        {
            frozenPilot.Decide(before, Side::Red, observer, mission, red);
            pilot.Fly(before, Side::Red, red);
        }
        else
        {
            redPilot.Decide(before, Side::Red, red);
        }
        game.Step(commands, red);
        for (std::size_t slot = 0; slot < options.blue; ++slot)
        {
            observer.Observe(game.State(), Side::Blue, slot, observation.data());
            RewardContext const context{before, game.State(), Side::Blue, slot, *settings, rewards};
            sink += AllChannels(context)[0] + observation[0];
        }
        ++steps;
        if (game.State().outcome != Outcome::Running)
        {
            startEpisode();
        }
    }
    // The sum keeps the compiler from dropping the observation and the rewards.
    if (sink != sink)
    {
        throw std::runtime_error("non-finite observation or reward");
    }
    return steps;
}

} // namespace

/** @brief Runs the threads and prints total steps/s, per environment and the ratio to real time. */
int main(int argc, char** argv)
{
    try
    {
        Options const options = ParseOptions(argc, argv);
        std::vector<std::uint64_t> steps(options.threads, 0);
        // What a thread throws is thrown again here, once every thread has ended.
        std::vector<std::exception_ptr> failures(options.threads);
        std::vector<std::thread> workers;
        for (std::size_t thread = 0; thread < options.threads; ++thread)
        {
            workers.emplace_back([&options, &steps, &failures, thread] {
                try
                {
                    steps[thread] = StepFor(options, static_cast<std::uint32_t>(thread + 1));
                }
                catch (...)
                {
                    failures[thread] = std::current_exception();
                }
            });
        }
        std::uint64_t total = 0;
        for (std::size_t thread = 0; thread < options.threads; ++thread)
        {
            workers[thread].join();
            total += steps[thread];
        }
        for (std::exception_ptr const& failure : failures)
        {
            if (failure)
            {
                std::rethrow_exception(failure);
            }
        }
        double const stepsPerSecond = static_cast<double>(total) / options.seconds;
        double const decisionStep = LoadGameSettings(options.project).arena.timing.DecisionStep();
        std::cout << options.blue << "v" << options.red << ", " << options.threads << " thread(s): " << stepsPerSecond
                  << " steps/s in total, " << stepsPerSecond / static_cast<double>(options.threads)
                  << " per environment (" << stepsPerSecond / static_cast<double>(options.threads) * decisionStep
                  << " x real time)\n";
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "cloudbreak_benchmark: " << error.what() << '\n';
        return 1;
    }
}
