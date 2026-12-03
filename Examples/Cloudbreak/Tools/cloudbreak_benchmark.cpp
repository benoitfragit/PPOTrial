/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_benchmark.cpp
 * @brief Measures how fast Cloudbreak environments step: decision steps per second, with
 *        one environment per thread, and the ratio to real time.
 * @details Each thread owns a Game, an Observer and the rewards' settings, like an
 * environment of ppokit-run, and plays episodes of a stage with small random commands. A
 * step is what the environment DLL does at each decision: the snapshot, the game step
 * (JSBSim at its physics rate), every Blue's observation and every Blue's reward channels.
 *
 * @verbatim
 * cloudbreak_benchmark --project DIR [--blue N] [--threads N] [--seconds S]
 * @endverbatim
 */
#include "game.hpp"
#include "observation.hpp"
#include "rewards.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;

struct Options final
{
    std::string project;
    std::size_t blue = 1;
    std::size_t threads = 1;
    double seconds = 3.0;
};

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
    if (options.project.empty() || options.blue == 0 || options.threads == 0 || options.seconds <= 0.0)
    {
        throw std::invalid_argument("usage: cloudbreak_benchmark --project DIR [--blue N] [--threads N] [--seconds S]");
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
    game.Configure(ParseStage("benchmark",
        "{\"blue\":" + std::to_string(options.blue) + ",\"mission\":\"patrol\",\"arena_km\":15,\"max_seconds\":300}"));
    std::mt19937 random(seed);
    game.Reset(random);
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
        }
        game.Step(commands);
        for (std::size_t slot = 0; slot < options.blue; ++slot)
        {
            observer.Observe(game.State(), Side::Blue, slot, observation.data());
            RewardContext const context{before, game.State(), Side::Blue, slot, *settings, rewards};
            sink += AllChannels(context)[0] + observation[0];
        }
        ++steps;
        if (game.State().outcome != Outcome::Running)
        {
            game.Reset(random);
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

int main(int argc, char** argv)
{
    try
    {
        Options const options = ParseOptions(argc, argv);
        std::vector<std::uint64_t> steps(options.threads, 0);
        std::vector<std::thread> workers;
        for (std::size_t thread = 0; thread < options.threads; ++thread)
        {
            workers.emplace_back([&options, &steps, thread] {
                steps[thread] = StepFor(options, static_cast<std::uint32_t>(thread + 1));
            });
        }
        std::uint64_t total = 0;
        for (std::size_t thread = 0; thread < options.threads; ++thread)
        {
            workers[thread].join();
            total += steps[thread];
        }
        double const stepsPerSecond = static_cast<double>(total) / options.seconds;
        double const decisionStep = LoadGameSettings(options.project).arena.timing.DecisionStep();
        std::cout << options.blue << "v0, " << options.threads << " thread(s): " << stepsPerSecond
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
