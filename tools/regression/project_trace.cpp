// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file tools/regression/project_trace.cpp
 * @brief Plays a project decision by decision and writes the fingerprint of every number.
 * @details Two versions of the repository behave alike when their traces are identical, line by
 * line (tools/regression/compare_trees.py). The project's own libraries, networks and curriculum are
 * used, as ppokit-run uses them; nothing is written in the project.
 *
 *     project_trace <project> <trace> models      every versioned model, 10 seeds x 256 decisions
 *     project_trace <project> <trace> curriculum  every stage, 3 seeds x 64 decisions
 *
 * Each line names the model, the stage, the way of starting an episode, the seed and the decision,
 * then one 64-bit fingerprint per kind of data. `--values N FILE` also writes the raw numbers of
 * line N, to read the first difference. `--perturb N` changes the lowest bit of one action at
 * line N: the comparison must then find that line.
 */
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

/** @brief What the command line asks for. */
struct Options final
{
    fs::path project;
    fs::path trace;
    bool curriculum = false;
    std::size_t seeds = 10;
    std::size_t decisions = 256;
    std::size_t perturbedLine = 0; ///< 0: none.
    std::size_t valuesLine = 0;    ///< 0: none.
    fs::path valuesFile;
};

/** @brief FNV-1a of raw bytes: equal numbers bit for bit give equal fingerprints. */
template<typename Value>
std::uint64_t Fingerprint(std::vector<Value> const& values)
{
    std::uint64_t hash = 14695981039346656037ULL;
    auto const* const bytes = reinterpret_cast<unsigned char const*>(values.data());
    for (std::size_t index = 0; index < values.size() * sizeof(Value); ++index)
    {
        hash = (hash ^ bytes[index]) * 1099511628211ULL;
    }
    return hash;
}

/** @brief Everything the environment and the policy exchange in one decision. */
struct Exchange final
{
    std::vector<float> observations;
    std::vector<std::uint8_t> available;
    std::vector<float> world;
    std::vector<float> actions;
    std::vector<double> rewards;
    std::vector<double> channels;
    std::vector<double> metrics;

    explicit Exchange(PpokitEnvironmentInfo const& info)
        : observations(std::size_t{info.agentCapacity} * info.observationSize),
          available(info.agentCapacity),
          world(std::size_t{info.agentCapacity} * info.worldSize),
          actions(std::size_t{info.agentCapacity} * info.actionSize),
          rewards(info.agentCapacity),
          channels(std::size_t{info.agentCapacity} * info.rewardChannels),
          metrics(info.metricCount)
    {
    }

    float* World() { return world.empty() ? nullptr : world.data(); }
};

/** @brief Who decides: a saved model, or reproducible random actions when it has no file. */
class Driver final
{
public:
    Driver(std::shared_ptr<network::NetworkLibrary const> const& library, fs::path const& project, fs::path const& file)
    {
        if (file.empty())
        {
            return;
        }
        if (library->Info().agentCapacity == 1)
        {
            single_ = std::make_unique<network::Policy>(library, project, file);
        }
        else
        {
            team_ = std::make_unique<network::TeamPolicy>(library, project, file);
        }
    }

    void StartEpisode(std::uint32_t seed)
    {
        random_.seed(seed);
        if (single_) single_->StartEpisode();
        if (team_) team_->StartEpisode();
    }

    void Act(Exchange& exchange)
    {
        if (single_)
        {
            single_->Act(exchange.observations.data(), exchange.actions.data(), true);
        }
        else if (team_)
        {
            team_->Act(exchange.observations.data(), exchange.available.data(), exchange.actions.data());
        }
        else
        {
            // Integer draws only: std::uniform_real_distribution differs between libraries.
            for (float& action : exchange.actions)
            {
                action = static_cast<float>(static_cast<int>(random_() % 2001U) - 1000) / 1000.0F;
            }
        }
    }

private:
    std::unique_ptr<network::Policy> single_;
    std::unique_ptr<network::TeamPolicy> team_;
    std::mt19937 random_;
};

/** @brief Writes the trace, one line per decision. */
class Trace final
{
public:
    explicit Trace(Options const& options) : options_(options), output_(options.trace)
    {
        if (!output_) throw std::runtime_error("cannot write " + options.trace.string());
    }

    /** @brief The number of the next line, from 1. */
    std::size_t Line() const noexcept { return line_ + 1; }

    void Note(std::string const& text)
    {
        ++line_;
        output_ << text << '\n';
    }

    void Decision(std::string const& run, std::size_t decision, Exchange const& exchange, std::string const& end)
    {
        output_ << run << " decision=" << decision << " end=" << end << std::hex;
        ++line_;
        Add("observations", exchange.observations);
        Add("available", exchange.available);
        Add("world", exchange.world);
        Add("actions", exchange.actions);
        Add("rewards", exchange.rewards);
        Add("channels", exchange.channels);
        Add("metrics", exchange.metrics);
        output_ << std::dec << '\n';
    }

private:
    template<typename Value>
    void Add(char const* name, std::vector<Value> const& values)
    {
        output_ << ' ' << name << '=' << Fingerprint(values);
        if (line_ != options_.valuesLine) return;
        std::ofstream file(options_.valuesFile, std::ios::app);
        file << std::setprecision(17);
        for (std::size_t index = 0; index < values.size(); ++index)
        {
            file << name << '[' << index << "] " << +values[index] << '\n';
        }
    }

    Options const& options_;
    std::ofstream output_;
    std::size_t line_ = 0;
};

/** @brief How an episode starts: a training draw, or a numbered evaluation episode. */
enum class Start
{
    Training,
    Evaluation
};

/** @brief The libraries of a project, checked against its task as ppokit-run does. */
struct Setup final
{
    schema::Project project;
    schema::TaskSchema task;
    std::shared_ptr<environment::EnvironmentLibrary const> environment;
    std::shared_ptr<network::NetworkLibrary const> network;
};

fs::path RequireLibrary(schema::Project const& project, std::string const& name)
{
    fs::path const file = schema::FindLibrary(project, name, {});
    if (file.empty()) throw std::runtime_error(project.name + ": library " + name + " is not installed");
    return file;
}

Setup Open(fs::path const& folder)
{
    Setup setup{schema::LoadProject(folder), {}, {}, {}};
    setup.task = schema::LoadTaskSchema(setup.project.Task());
    fs::path const environment = RequireLibrary(setup.project, setup.project.environmentLibrary);
    fs::path const network = RequireLibrary(setup.project, setup.project.networkLibrary);
    setup.environment = environment::EnvironmentLibrary::OpenFor(setup.project, environment);
    setup.network = network::NetworkLibrary::Open(network.string(), {}, &setup.task);
    setup.environment->VerifyTaskContract(schema::SemanticHash(setup.task));
    setup.network->VerifyTaskContract(schema::SemanticHash(setup.task));
    return setup;
}

/** @brief One model on one stage: its name in the trace, its file and the stage. */
struct Run final
{
    std::string name;
    fs::path policy; ///< Empty: random actions.
    std::optional<runtime::OrchestrationStage> stage;
};

void Begin(environment::Environment& env, Exchange& exchange, Start start, std::uint32_t seed, std::uint32_t episode)
{
    if (start == Start::Training)
    {
        env.Reset(exchange.observations.data(), exchange.available.data(), exchange.World());
        return;
    }
    // A campaign numbers its episodes: one episode of the next seed each time.
    env.ResetEvaluation(seed + episode, 0, 1, exchange.observations.data(), exchange.available.data(), exchange.World());
}

/** @brief Plays `decisions` decisions, over as many episodes as needed. */
void Play(Setup const& setup, Run const& run, Start start, std::uint32_t seed, std::size_t decisions,
    Options const& options, Trace& trace)
{
    environment::Environment env(setup.environment, setup.project.root, seed);
    env.SetLearning(start == Start::Training);
    if (run.stage) env.ApplyCurriculumStage(run.stage->name, run.stage->payload);
    std::string const label = run.name + " stage=" + (run.stage ? run.stage->name : "-")
        + " start=" + (start == Start::Training ? "training" : "evaluation") + " seed=" + std::to_string(seed);
    std::vector<double> weights(setup.environment->Info().rewardChannels);
    env.Weights(weights.data());
    trace.Note(label + " reward_weights=" + std::to_string(Fingerprint(weights)));

    Driver driver(setup.network, setup.project.root, run.policy);
    Exchange exchange(setup.environment->Info());
    std::uint32_t episode = 0;
    driver.StartEpisode(seed);
    Begin(env, exchange, start, seed, episode);
    trace.Decision(label + " reset", 0, exchange, "reset");
    for (std::size_t decision = 1; decision <= decisions; ++decision)
    {
        driver.Act(exchange);
        if (trace.Line() == options.perturbedLine)
        {
            std::uint32_t bits = 0;
            std::memcpy(&bits, exchange.actions.data(), sizeof(bits));
            bits ^= 1U;
            std::memcpy(exchange.actions.data(), &bits, sizeof(bits));
        }
        runtime::StepEnd const end = env.Step(exchange.actions.data(), exchange.observations.data(),
            exchange.available.data(), exchange.World(), exchange.rewards.data(), exchange.channels.data());
        bool const running = end == runtime::StepEnd::Running;
        if (!running) env.EpisodeMetrics(exchange.metrics.data());
        trace.Decision(label, decision, exchange,
            running ? "running" : end == runtime::StepEnd::Terminated ? "terminated" : "truncated");
        if (running)
        {
            env.BeginStep(exchange.observations.data(), exchange.available.data(), exchange.World());
        }
        else
        {
            // The state holds the environment's random generator: the next episodes depend on it.
            std::string const state = env.TrainingState();
            trace.Note(label + " state=" + std::to_string(Fingerprint(std::vector<char>(state.begin(), state.end()))));
            ++episode;
            driver.StartEpisode(seed + episode);
            Begin(env, exchange, start, seed, episode);
        }
        trace.Decision(label + " begin", decision, exchange, "-");
    }
}

/** @brief The four files a project may version, those it has. */
std::vector<Run> VersionedModels(schema::Project const& project)
{
    std::vector<Run> runs;
    for (char const* folder : {"best", "latest"})
    {
        for (char const* file : {"policy.ppokit", "training.ppokit"})
        {
            fs::path const path = project.Checkpoints() / folder / file;
            if (fs::is_regular_file(path)) runs.push_back({std::string(folder) + "/" + file, path, std::nullopt});
        }
    }
    if (runs.empty()) throw std::runtime_error(project.name + ": no versioned model");
    return runs;
}

/** @brief What must not change besides the numbers: the task, the sizes, the models' bytes. */
void Describe(Setup const& setup, Trace& trace)
{
    PpokitEnvironmentInfo const& info = setup.environment->Info();
    trace.Note("project " + setup.project.name + " task=" + setup.task.name
        + " contract=" + std::to_string(schema::SemanticHash(setup.task)) + " agents=" + std::to_string(info.agentCapacity)
        + " observation=" + std::to_string(info.observationSize) + " action=" + std::to_string(info.actionSize)
        + " channels=" + std::to_string(info.rewardChannels) + " world=" + std::to_string(info.worldSize)
        + " metrics=" + std::to_string(info.metricCount));
    for (Run const& run : VersionedModels(setup.project))
    {
        auto const header = artifacts::ReadArtifactHeader(run.policy);
        trace.Note("model " + run.name + " update=" + std::to_string(header.updates)
            + " sha256=" + artifacts::Sha256OfFile(run.policy));
    }
}

/** @brief First seed of the traces; Airspace numbers its evaluation cases from 0 to 99. */
constexpr std::uint32_t FirstSeed = 3;
/** @brief Distance between two seeds. */
constexpr std::uint32_t SeedStep = 9;

void TraceModels(Setup const& setup, Options const& options, Trace& trace)
{
    std::vector<Run> runs = VersionedModels(setup.project);
    runs.push_back({"random", {}, std::nullopt});
    for (Run const& run : runs)
    {
        for (std::size_t index = 0; index < options.seeds; ++index)
        {
            auto const seed = static_cast<std::uint32_t>(FirstSeed + SeedStep * index);
            Play(setup, run, Start::Training, seed, options.decisions, options, trace);
            Play(setup, run, Start::Evaluation, seed, options.decisions, options, trace);
        }
    }
}

void TraceCurriculum(Setup const& setup, Options const& options, Trace& trace)
{
    if (setup.project.externalCurriculum.empty())
    {
        trace.Note("no curriculum");
        return;
    }
    auto const plan = runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum);
    trace.Note("curriculum " + plan.id + " stages=" + std::to_string(plan.stages.size()));
    Run run = VersionedModels(setup.project).front();
    for (runtime::OrchestrationStage const& stage : plan.stages)
    {
        run.stage = stage;
        for (std::size_t index = 0; index < options.seeds; ++index)
        {
            auto const seed = static_cast<std::uint32_t>(FirstSeed + SeedStep * index);
            Play(setup, run, Start::Training, seed, options.decisions, options, trace);
            Play(setup, run, Start::Evaluation, seed, options.decisions, options, trace);
        }
    }
}

Options Read(int argc, char** argv)
{
    if (argc < 4) throw std::invalid_argument("usage: project_trace <project> <trace> models|curriculum "
        "[--seeds N] [--decisions N] [--perturb LINE] [--values LINE FILE]");
    Options options;
    options.project = argv[1];
    options.trace = argv[2];
    std::string const mode = argv[3];
    if (mode != "models" && mode != "curriculum") throw std::invalid_argument("unknown trace: " + mode);
    options.curriculum = mode == "curriculum";
    if (options.curriculum)
    {
        options.seeds = 3;
        options.decisions = 64;
    }
    for (int index = 4; index < argc; ++index)
    {
        std::string const name = argv[index];
        if (index + 1 >= argc) throw std::invalid_argument(name + ": missing value");
        std::size_t const number = std::stoull(argv[++index]);
        if (name == "--seeds") options.seeds = number;
        else if (name == "--decisions") options.decisions = number;
        else if (name == "--perturb") options.perturbedLine = number;
        else if (name == "--values" && index + 1 < argc)
        {
            options.valuesLine = number;
            options.valuesFile = argv[++index];
        }
        else throw std::invalid_argument("unknown option: " + name);
    }
    return options;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        Options const options = Read(argc, argv);
        Setup const setup = Open(options.project);
        Trace trace(options);
        Describe(setup, trace);
        if (options.curriculum) TraceCurriculum(setup, options, trace);
        else TraceModels(setup, options, trace);
        return EXIT_SUCCESS;
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
