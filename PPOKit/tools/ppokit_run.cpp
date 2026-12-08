/**
 * @file PPOKit/tools/ppokit_run.cpp
 * @brief ppokit-run: trains, evaluates or plays a project from its two DLLs.
 * @details The project's environment DLL (ppokit/environment/environment_abi.h) simulates
 * the example; its network DLL (ppokit/network/network_abi.h) decides and learns. ppokit-run
 * owns the loop between them and everything around it: the checkpoints, the run journal,
 * the control session with the studio (pause, play, stop), and the observers of
 * network.json (Visualiseur blocks), called after every step.
 *
 * Reward weights: task.json is their only source. Every environment ppokit-run creates
 * (training, evaluation, play) is given the weights of task.json (ApplyTaskWeights), for a new
 * run and for a resumed one alike. The weights recorded with a checkpoint or a BEST tell what
 * the run was paid then: they are shown when task.json has changed since, and never applied.
 *
 * @verbatim
 * ppokit-run train --project DIR [--updates N | --until-update N] [--save-every N] [--fresh | --resume] [--until-passed SUITE]
 *                  [--evaluate-every N] [--max-seconds S] [--threads auto|N]
 * ppokit-run eval  --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE]
 * ppokit-run play  --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE] [--realtime [--step-seconds S]]
 * ppokit-run transfer --project DIR --from FILE
 * @endverbatim
 *
 * train starts from the project's training checkpoint when it has one (`--resume` requires
 * it), and `--fresh` starts over: the former run is archived in checkpoints/archive/, and only
 * once the new run has been accepted (learner, curriculum, options, environment, observers), so
 * a run that is refused leaves the former one in place. `--no-curriculum` and the
 * project switch ("curriculumEnabled": false) pause the curriculum the same way: a resumed run
 * carries its progress unchanged until it runs again.
 *
 * transfer: a checkpoint trained in another environment (task.json "contract", e.g. the T-6
 * for the PC-7) is refused by train, eval and play; `transfer` makes it this project's
 * starting point on purpose: the project's training checkpoint (or policy, for a policy
 * artifact) becomes a copy of FILE under this project's contract, tensors unchanged, checked
 * by loading it. Nothing is overwritten.
 *
 * The libraries are named in project.json ("libraries": {"environment": ..., "network": ...})
 * and found in the project folder or among the libraries the build registered.
 *
 * Evaluation suites (eval/<suite>.json, ppokit/eval/evaluation.hpp) run on demand (eval) and, when
 * they say so ("during_training"), every few updates and after the last one: a campaign
 * plays the policy just saved, deterministically, on the suite's seeds; its metrics and
 * gates go to the journal (and live to the studio), and a passing campaign that ranks
 * above the BEST becomes the BEST (checkpoints/best/, ppokit/eval/best_store.hpp).
 * `--until-passed SUITE` ends the training at the first campaign of SUITE that passes its
 * gates and reaches its goal; without one by the last update, ppokit-run exits with code 3
 * (so does eval when a gate fails). `--evaluate-every N` replaces the rhythm of the suites
 * run during training; `--max-seconds S` ends the training at the first update boundary
 * after S seconds, as if it were the last update (campaigns included). eval acts with the
 * project's latest policy, the BEST (--best), or a policy file of its own (--policy, relative
 * to the project folder). play acts with the BEST when the project has one and with its
 * latest policy otherwise, unless one of these selections says which.
 *
 * Several environments: training.json "ppo": {"environments": N} makes train collect each
 * rollout from N environments of the project stepped together (same rollout size, shared
 * equally; environment 0 has the seed of a single-environment run, the others derive theirs
 * from it). At each step the learner decides for every environment in turn on the main
 * thread, the environments step, then the learner records their transitions in the same
 * order. `--threads` only says how many threads run those steps, for an environment library
 * that declares parallel instances; it changes the speed and no result. With auto, the
 * default, the run times its first steps on one thread and then takes as many threads as
 * the environments and the processor allow, but only when the steps cost enough for
 * threads to pay. The observers watch one environment, the
 * first unless the Studio chooses another. Evaluation and play use one environment.
 *
 * Teams: when task.json allows several agents ("agents" max above 1), the environment and
 * the network DLLs work on rows of agents and the network DLL is a team learner (MAPPO):
 * it chooses every present agent's action at once and updates by itself when its rollout
 * is full. A team's learner saves only between rollouts, so a stop asked during a
 * collection takes effect at the next update.
 */
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/runtime/step_pool.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <cctype>
#include <optional>
#include <sstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

/** @brief A mistake on the command line: printed with the usage, exit code 2. */
class UsageError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct Options final
{
    std::string command;
    fs::path project;
    std::optional<std::uint64_t> updates;
    /** @brief With --until-update: the update to reach (absolute), instead of `updates` more. */
    std::optional<std::uint64_t> untilUpdate;
    std::optional<std::uint64_t> saveEvery;
    bool fresh = false;
    bool requireResume = false;
    std::optional<std::uint64_t> episodes;
    bool realtime = false;
    double stepSeconds = 0.02;
    /** @brief Train until a campaign of this suite passes (empty: no such goal). */
    std::string untilPassed;
    /** @brief The suite of eval, or whose BEST play uses (empty: every suite / the first with a BEST). */
    std::string suite;
    /** @brief Evaluate or play the BEST policy instead of policy.ppokit. */
    bool best = false;
    /** @brief Evaluate or play this policy file (relative to the project folder) instead. */
    fs::path policy;
    std::string model;
    fs::path evaluationState;
    std::string controlEndpoint;
    /** @brief Updates between two campaigns of the suites run during training; 0 keeps theirs. */
    std::uint64_t evaluateEvery = 0;
    /** @brief Training time budget in seconds; 0 for none. */
    double maxSeconds = 0.0;
    /** @brief Override the project's declared common curriculum (legacy Blue files are accepted). */
    fs::path curriculum;
    /** @brief Continue across stages until the common curriculum reports completion. */
    bool untilCurriculum = false;
    /**
     * @brief Run without the project curriculum, as the project switch does: a resumed run
     *        carries the curriculum progress unchanged for when the curriculum runs again.
     */
    bool noCurriculum = false;
    /** @brief Start a historical stage when no common state is present. */
    std::string curriculumStage;
    /** @brief Stop when the selected stage changes, for bounded CI clients. */
    bool oneCurriculumStage = false;
    /** @brief Optional last stage of a curriculum prefix. */
    std::string curriculumLastStage;
    /** @brief Optional evaluation threshold override in [0,1]. */
    std::optional<double> curriculumThreshold;
    /** @brief Optional Blue payload overrides used by CI scenario variants. */
    std::optional<bool> curriculumHostileZones;
    std::string curriculumObjectiveLayout;
    /** @brief transfer: the checkpoint of another environment to start from. */
    fs::path from;
    /** @brief train: threads that step the environments (--threads N); nothing or 0 for "auto". */
    std::optional<std::size_t> threads;
    /** @brief eval: record the world frames of the campaign's episodes beside its report (--replay). */
    bool replay = false;
};

/** @brief Exit code of a training that never passed its --until-passed suite, or an evaluation that failed. */
constexpr int NotPassedExitCode = 3;
/** @brief An evaluation episode longer than this is an error: the environment must end its episodes. */
constexpr std::size_t MaximumEvaluationSteps = 10000000;

std::uint64_t ReadCount(std::string const& option, std::string const& text)
{
    std::uint64_t count = 0;
    auto const parsed = std::from_chars(text.data(), text.data() + text.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || count == 0)
        throw UsageError(option + " requires a positive 64-bit integer: '" + text + "'");
    return count;
}

double ReadDouble(std::string const& option, std::string const& text)
{
    if (text.empty() || std::isspace(static_cast<unsigned char>(text.front()))
        || std::isspace(static_cast<unsigned char>(text.back())))
    {
        throw UsageError(option + " requires one finite number: '" + text + "'");
    }
    std::size_t consumed = 0;
    double value = 0.0;
    try
    {
        value = std::stod(text, &consumed);
    }
    catch (std::exception const&)
    {
        throw UsageError(option + " requires one finite number: '" + text + "'");
    }
    if (consumed != text.size() || !std::isfinite(value))
    {
        throw UsageError(option + " requires one finite number: '" + text + "'");
    }
    return value;
}

Options ParseOptions(int argc, char** argv)
{
    if (argc < 2)
    {
        throw UsageError("give a command: train, eval, play or transfer");
    }
    Options options;
    options.command = argv[1];
    if (options.command != "train" && options.command != "eval" && options.command != "play"
        && options.command != "transfer")
    {
        throw UsageError("unknown command '" + options.command + "'");
    }
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        bool const hasValue = index + 1 < argc;
        if (argument == "--fresh")
        {
            options.fresh = true;
        }
        else if (argument == "--resume")
        {
            options.requireResume = true;
        }
        else if (argument == "--realtime")
        {
            options.realtime = true;
        }
        else if (argument == "--best")
        {
            options.best = true;
        }
        else if (argument == "--replay")
        {
            options.replay = true;
        }
        else if (argument == "--until-curriculum")
        {
            options.untilCurriculum = true;
        }
        else if (argument == "--one-curriculum-stage")
        {
            options.oneCurriculumStage = true;
        }
        else if (argument == "--no-curriculum")
        {
            options.noCurriculum = true;
        }
        else if (argument == "--curriculum-hostile-zones")
        {
            options.curriculumHostileZones = true;
        }
        else if (argument == "--curriculum-no-hostile-zones")
        {
            options.curriculumHostileZones = false;
        }
        else if (!hasValue)
        {
            throw UsageError("unknown argument or missing value: '" + argument + "'");
        }
        else if (argument == "--project")
        {
            options.project = argv[++index];
        }
        else if (argument == "--updates")
        {
            options.updates = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--until-update")
        {
            options.untilUpdate = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--save-every")
        {
            options.saveEvery = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--episodes")
        {
            options.episodes = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--step-seconds")
        {
            options.stepSeconds = ReadDouble(argument, argv[++index]);
        }
        else if (argument == "--until-passed")
        {
            options.untilPassed = argv[++index];
        }
        else if (argument == "--suite")
        {
            options.suite = argv[++index];
        }
        else if (argument == "--control")
        {
            options.controlEndpoint = argv[++index];
        }
        else if (argument == "--environment-state")
        {
            options.evaluationState = argv[++index];
        }
        else if (argument == "--model")
        {
            options.model = argv[++index];
            if (options.model.empty()) throw UsageError("--model requires a role");
        }
        else if (argument == "--policy")
        {
            options.policy = argv[++index];
        }
        else if (argument == "--evaluate-every")
        {
            options.evaluateEvery = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--max-seconds")
        {
            options.maxSeconds = static_cast<double>(ReadCount(argument, argv[++index]));
        }
        else if (argument == "--curriculum")
        {
            options.curriculum = argv[++index];
        }
        else if (argument == "--curriculum-stage")
        {
            options.curriculumStage = argv[++index];
        }
        else if (argument == "--curriculum-last-stage")
        {
            options.curriculumLastStage = argv[++index];
        }
        else if (argument == "--curriculum-threshold")
        {
            options.curriculumThreshold = ReadDouble(argument, argv[++index]);
        }
        else if (argument == "--curriculum-objective-layout")
        {
            options.curriculumObjectiveLayout = argv[++index];
        }
        else if (argument == "--from")
        {
            options.from = argv[++index];
        }
        else if (argument == "--threads")
        {
            std::string const value = argv[++index];
            options.threads = value == "auto" ? 0 : static_cast<std::size_t>(ReadCount(argument, value));
        }
        else
        {
            throw UsageError("unknown argument '" + argument + "'");
        }
    }
    if (options.project.empty())
    {
        throw UsageError("--project DIR is required");
    }
    if ((options.fresh || options.requireResume) && options.command != "train")
        throw UsageError("--fresh and --resume apply only to train");
    if (options.fresh && options.requireResume) throw UsageError("choose one of --fresh and --resume");
    if (options.untilUpdate && options.updates)
    {
        throw UsageError("--updates and --until-update both say when to stop: give one");
    }
    if (!options.evaluationState.empty() && options.command != "eval" && options.command != "play")
        throw UsageError("--environment-state is an explicit context for play or eval");
    auto const selections = static_cast<int>(options.best) + !options.policy.empty() + !options.model.empty();
    if (selections > 1) throw UsageError("select one of --best, --policy and --model");
    if (selections && options.command != "play" && options.command != "eval")
        throw UsageError("model selection applies to play and eval");
    if (options.model == "BEST") options.best = true;
    if ((options.command == "transfer") != !options.from.empty())
    {
        throw UsageError("transfer takes --from FILE, and only transfer does");
    }
    if (options.threads && options.command != "train")
        throw UsageError("--threads applies only to train");
    if (options.replay && options.command != "eval")
        throw UsageError("--replay applies only to eval");
    if (!std::isfinite(options.stepSeconds) || options.stepSeconds <= 0.0 || options.stepSeconds > 86400.0)
        throw UsageError("--step-seconds must be finite and in (0, 86400]");
    // play and eval may name the stage they play (--curriculum-stage); the other curriculum
    // options drive a training.
    bool const trainingCurriculumOption = !options.curriculum.empty() || options.untilCurriculum
        || options.noCurriculum || options.oneCurriculumStage || !options.curriculumLastStage.empty()
        || options.curriculumThreshold || options.curriculumHostileZones
        || !options.curriculumObjectiveLayout.empty();
    if (trainingCurriculumOption && options.command != "train")
        throw UsageError("curriculum options apply only to train, except --curriculum-stage NAME for play and eval");
    if (!options.curriculumStage.empty() && options.command == "transfer")
        throw UsageError("--curriculum-stage applies to train, play and eval");
    if (options.noCurriculum && (!options.curriculum.empty() || options.untilCurriculum
        || !options.curriculumStage.empty() || options.oneCurriculumStage || !options.curriculumLastStage.empty()))
        throw UsageError("--no-curriculum cannot be combined with curriculum selection");
    if (options.curriculumThreshold
        && (*options.curriculumThreshold < 0.0 || *options.curriculumThreshold > 1.0))
        throw UsageError("--curriculum-threshold must be in [0,1]");
    return options;
}

void PrintUsage(std::ostream& stream)
{
    stream << "ppokit-run train --project DIR [--updates N | --until-update N] [--save-every N] [--fresh | --resume] [--until-passed SUITE]\n"
              "                 [--evaluate-every N] [--max-seconds S] [--threads auto|N]\n"
              "                 [--no-curriculum | --curriculum FILE]\n"
              "                 [--until-curriculum | --curriculum-stage NAME --one-curriculum-stage]\n"
              "ppokit-run eval  --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE] [--environment-state FILE]\n"
              "                 [--curriculum-stage NAME] [--replay]\n"
              "ppokit-run play  --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE]\n"
              "                 [--realtime [--step-seconds S]] [--curriculum-stage NAME]\n"
              "ppokit-run transfer --project DIR --from FILE\n"
              "train, eval, play: [--control PORT/SESSION] from the Studio\n";
}

/** @brief A project, its task and observers, and its two libraries, checked together. */
using RunSetupNetwork = std::shared_ptr<network::NetworkLibrary const>;

struct RunSetup final
{
    schema::Project project;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    core::PpoSettings settings;
    /** @brief Environments a training run steps together (training.json "environments"). */
    std::size_t environments = 1;
    std::optional<PpokitRunProfileV1> profile;
    std::shared_ptr<environment::EnvironmentLibrary const> environment;
    std::shared_ptr<network::NetworkLibrary const> network;
    /** @brief Suites of eval/, in file-name order. */
    std::vector<eval::EvaluationSuite> suites;
    std::vector<schema::PolicyReference> references;
};

/** @brief The suites of the project's eval/ folder, read with the task's episode metrics. */
std::vector<eval::EvaluationSuite> LoadSuites(schema::Project const& project, schema::TaskSchema const& task)
{
    std::vector<fs::path> files;
    if (fs::is_directory(project.Evaluations()))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Evaluations()))
        {
            if (entry.path().extension() == ".json")
            {
                files.push_back(entry.path());
            }
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<eval::EvaluationSuite> suites;
    // A project keeps one BEST, whose files have fixed names (best_store.hpp): one suite ranks it.
    std::string ranking;
    for (fs::path const& file : files)
    {
        suites.push_back(eval::LoadEvaluationSuite(file, task.metrics));
        if (suites.back().best.empty()) continue;
        if (!ranking.empty())
        {
            throw std::runtime_error(project.Evaluations().string() + ": suites '" + ranking + "' and '"
                + suites.back().name + "' both declare \"best\": a project keeps one BEST, ranked by one suite");
        }
        ranking = suites.back().name;
    }
    return suites;
}

/** @brief The suite named `name`, or null. */
eval::EvaluationSuite const* FindSuite(std::vector<eval::EvaluationSuite> const& suites, std::string const& name)
{
    for (eval::EvaluationSuite const& suite : suites)
    {
        if (suite.name == name)
        {
            return &suite;
        }
    }
    return nullptr;
}

/** @brief The library `name` of the project, or a message saying where it was looked for. */
fs::path RequireLibrary(schema::Project const& project, std::string const& name, char const* role)
{
    if (name.empty())
    {
        throw std::runtime_error(project.Manifest().string() + ": \"libraries\" has no " + role
            + " (e.g. \"libraries\": {\"environment\": \"reach_environment\", \"network\": \"reach_network\"})");
    }
    fs::path const found = schema::FindLibrary(project, name, schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    if (found.empty())
    {
        throw std::runtime_error(std::string(role) + " library '" + name
            + "' not found in the project folder nor among the libraries of the build");
    }
    return found;
}

/** @brief Resolve the project policy and suite independently, as in the Studio.
 * Explicit CLI selections override their respective defaults. Pacing, episode counts
 * and budgets remain opt-in on the CLI.
 */
void ApplyProjectPolicy(schema::Project const& project, Options& options)
{
    if (options.command != "eval" && options.command != "play")
        return;
    auto const mode = options.command == "eval" ? schema::ProjectCommand::Evaluate : schema::ProjectCommand::Inference;
    auto const selection = schema::DeclaredPolicy(project, mode);
    if (options.suite.empty())
    {
        options.suite = selection.suite;
    }
    if (!options.best && options.model.empty() && options.policy.empty())
    {
        options.model = selection.role;
        options.policy = selection.file;
        options.best = options.model == "BEST";
    }
}

RunSetup Prepare(Options& options)
{
    RunSetup setup;
    setup.project = schema::LoadProject(options.project);
    ApplyProjectPolicy(setup.project, options);
    // Component libraries of network.json (the Visualiseurs) may be named like the project's libraries.
    component::SetKnownModules(schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    setup.task = schema::LoadTaskSchema(setup.project.Task());
    // A team's networks may live entirely in their DLL: network.json then only adds observers, if any.
    if (fs::exists(setup.project.Network()))
    {
        setup.graphs = schema::LoadBlockGraph(setup.project.Network(), setup.task);
    }
    if (fs::exists(setup.project.Training()))
    {
        core::PpoParameterValues const ppo = schema::LoadTrainingPlan(setup.project.Training()).ppo;
        setup.settings = ppo.Settings();
        setup.environments = ppo.Environments();
    }
    setup.environment = environment::EnvironmentLibrary::Open(
        RequireLibrary(setup.project, setup.project.environmentLibrary, "environment").string(), {}, setup.project.environmentRunProfile);
    setup.network = network::NetworkLibrary::Open(
        RequireLibrary(setup.project, setup.project.networkLibrary, "network").string(), {}, &setup.task);
    PpokitEnvironmentInfo const& world = setup.environment->Info();
    PpokitNetworkInfo const& networks = setup.network->Info();
    std::size_t const worldSize = setup.task.world ? setup.task.world->size : 0;
    bool const fits = world.task && networks.task && setup.task.name == world.task && setup.task.name == networks.task
        && world.observationSize == setup.task.observation.size && world.actionSize == setup.task.actionSize
        && world.rewardChannels == setup.task.rewards.size() && world.worldSize == worldSize
        && networks.observationSize == world.observationSize && networks.actionSize == world.actionSize
        && world.metricCount == setup.task.metrics.size() && world.agentCapacity == setup.task.maximumAgents
        && networks.agentCapacity == world.agentCapacity;
    if (!fits)
    {
        throw std::runtime_error("the environment (" + std::string(world.task ? world.task : "<unnamed>") + "), the networks ("
            + std::string(networks.task ? networks.task : "<unnamed>") + ") and task.json do not have the same sizes or agents: rebuild the libraries");
    }
    auto const taskContract = schema::SemanticHash(setup.task);
    setup.environment->VerifyTaskContract(taskContract);
    setup.network->VerifyTaskContract(taskContract);
    if (setup.project.environmentRunProfile)
        setup.profile = setup.environment->RunProfile(setup.project.root, 0);
    setup.references = schema::LoadPolicyReferences(setup.project.root);
    setup.suites = LoadSuites(setup.project, setup.task);
    for (eval::EvaluationSuite& suite : setup.suites)
    {
        if (options.evaluateEvery != 0 && suite.everyUpdates != 0)
        {
            suite.everyUpdates = static_cast<std::size_t>(options.evaluateEvery);
        }
    }
    for (std::string const* named : {&options.untilPassed, &options.suite})
    {
        if (!named->empty() && FindSuite(setup.suites, *named) == nullptr)
        {
            throw UsageError("no evaluation suite '" + *named + "' in " + setup.project.Evaluations().string());
        }
    }
    if (!options.untilPassed.empty() && FindSuite(setup.suites, options.untilPassed)->everyUpdates == 0)
    {
        throw UsageError("suite '" + options.untilPassed
            + "' does not run during training: give it \"during_training\": {\"every_updates\": N}");
    }
    return setup;
}

/**
 * @brief The buffers of the run loop, agentCapacity rows each: the state the agents act on
 *        (`current`), and what the step returns.
 */
struct StepSignals final
{
    std::size_t agents;
    std::size_t channelCount;
    std::vector<float> current;
    std::vector<std::uint8_t> currentAvailable;
    std::vector<float> observation;
    std::vector<std::uint8_t> available;
    std::vector<float> world;
    std::vector<float> action;
    std::vector<double> rewards;
    std::vector<double> channels;
    /** @brief The channels in float, as the observers read them. */
    std::vector<float> channelValues;

    explicit StepSignals(PpokitEnvironmentInfo const& info)
        : agents(info.agentCapacity), channelCount(info.rewardChannels),
          current(agents * info.observationSize), currentAvailable(agents),
          observation(agents * info.observationSize), available(agents), world(agents * info.worldSize),
          action(agents * info.actionSize), rewards(agents), channels(agents * info.rewardChannels),
          channelValues(agents * info.rewardChannels)
    {
    }

    float* World() noexcept { return world.empty() ? nullptr : world.data(); }

    /** @brief Starts an episode into `current`. */
    void Reset(environment::Environment& environment)
    {
        environment.Reset(current.data(), currentAvailable.data(), World());
    }

    /**
     * @brief Publish the physical step to observers, then prepare the state used by the next decision.
     * A truncation bootstraps on the final observation returned by Step. Only a continuing episode
     * has a BeginStep, whose observation and availability must also be the learner's bootstrap inputs.
     */
    runtime::StepEnd Step(environment::Environment& environment, runtime::ObserverSet& observers)
    {
        auto const end = environment.Step(action.data(), observation.data(), available.data(), World(), rewards.data(),
            channels.data());
        observers.Notify(Observed());
        if (!runtime::EndsEpisode(end))
        {
            environment.BeginStep(observation.data(), available.data(), World());
        }
        return end;
    }

    /** @brief The step's reward for the team: the mean over the agents that acted (the reward of one agent). */
    double TeamReward() const noexcept
    {
        double sum = 0.0;
        std::size_t acted = 0;
        for (std::size_t agent = 0; agent < agents; ++agent)
        {
            if (currentAvailable[agent] != 0)
            {
                sum += rewards[agent];
                ++acted;
            }
        }
        return acted == 0 ? 0.0 : sum / static_cast<double>(acted);
    }

    /** @brief Once the learner and reward ledger have consumed the acting rows, rotate the decision buffers. */
    void Advance() noexcept
    {
        current.swap(observation);
        currentAvailable.swap(available);
    }

    /** @brief The step as the observers see it. */
    runtime::ObservedStep Observed() noexcept
    {
        std::transform(channels.begin(), channels.end(), channelValues.begin(),
            [](double value) { return static_cast<float>(value); });
        runtime::ObservedStep step;
        step.agents = agents;
        step.observation = observation.data();
        step.world = world.empty() ? nullptr : world.data();
        step.actions = action.data();
        step.rewards = channelValues.data();
        return step;
    }
};

/** @brief Deterministic actions of a saved policy, for a single agent or a team. */
class Actor
{
public:
    virtual ~Actor() = default;
    /** @brief Actions of the present agents of `signals.current` into `signals.action`. */
    virtual void Act(StepSignals& signals) = 0;
    /** @brief An episode starts: a policy with a memory (a gru block) forgets the previous one. */
    virtual void StartEpisode() = 0;
};

class SingleActor final : public Actor
{
public:
    SingleActor(RunSetupNetwork const& network, fs::path const& project, fs::path const& policyFile)
        : policy_(network, project, policyFile)
    {
    }
    void Act(StepSignals& signals) override { policy_.Act(signals.current.data(), signals.action.data(), true); }
    void StartEpisode() override { policy_.StartEpisode(); }

private:
    network::Policy policy_;
};

class TeamActor final : public Actor
{
public:
    TeamActor(RunSetupNetwork const& network, fs::path const& project, fs::path const& policyFile)
        : policy_(network, project, policyFile)
    {
    }
    void Act(StepSignals& signals) override
    {
        policy_.Act(signals.current.data(), signals.currentAvailable.data(), signals.action.data());
    }
    void StartEpisode() override { policy_.StartEpisode(); }

private:
    network::TeamPolicy policy_;
};

/** @brief Open the actor and verify that its file still matches the selected generation. */
std::unique_ptr<Actor> OpenActor(RunSetup const& setup, fs::path const& file, std::string const& digest)
{
    std::unique_ptr<Actor> actor;
    if (setup.network->Info().agentCapacity > 1)
        actor = std::make_unique<TeamActor>(setup.network, setup.project.root, file);
    else
        actor = std::make_unique<SingleActor>(setup.network, setup.project.root, file);
    if (artifacts::Sha256OfFile(file) != digest)
        throw std::runtime_error("policy changed while opening: " + file.string());
    return actor;
}

/** @brief A single agent's update, in the journal's names. */
runtime::NamedValues Metrics(PpokitUpdateStatistics const& statistics)
{
    core::UpdateStatistics converted;
    converted.updates = statistics.updates;
    converted.policyLoss = statistics.policyLoss;
    converted.valueLoss = statistics.valueLoss;
    converted.entropy = statistics.entropy;
    converted.approximateKl = statistics.approximateKl;
    converted.clipFraction = statistics.clipFraction;
    converted.explainedVariance = statistics.explainedVariance;
    converted.actorKlSkips = static_cast<std::size_t>(statistics.actorKlSkips);
    return runtime::PpoMetrics(converted);
}

/** @brief A team learner's update, in the journal's names (those of an in-process team learner). */
runtime::NamedValues TeamMetrics(PpokitUpdateStatistics const& statistics)
{
    runtime::TeamUpdateStatistics converted;
    converted.update = statistics.updates;
    converted.policyLoss = static_cast<float>(statistics.policyLoss);
    converted.valueLoss = static_cast<float>(statistics.valueLoss);
    converted.entropy = static_cast<float>(statistics.entropy);
    converted.approximateKl = static_cast<float>(statistics.approximateKl);
    converted.clipFraction = static_cast<float>(statistics.clipFraction);
    converted.explainedVariance = static_cast<float>(statistics.explainedVariance);
    converted.actorKlSkips = static_cast<std::size_t>(statistics.actorKlSkips);
    converted.advantageAbsMean = static_cast<float>(statistics.advantageAbsMean);
    converted.actionStdMean = static_cast<float>(statistics.actionStdMean);
    converted.learnableRows = static_cast<std::size_t>(statistics.learnableRows);
    converted.criticRows = static_cast<std::size_t>(statistics.criticRows);
    return runtime::PpoMetrics(converted);
}

/** @brief A team learner's settings, in the journal's names. */
runtime::NamedValues TeamSettingsValues(PpokitTeamSettings const& settings)
{
    runtime::TeamPpoSettings converted;
    converted.gamma = static_cast<float>(settings.gamma);
    converted.lambda = static_cast<float>(settings.lambda);
    converted.clip = static_cast<float>(settings.clip);
    converted.entropyCoefficient = static_cast<float>(settings.entropyCoefficient);
    converted.epochs = settings.epochs;
    converted.minibatch = settings.minibatch;
    return runtime::PpoSettingsValues(converted);
}

/** @brief Probes of an update grouped by network, as `probes` events (actor first). */
std::vector<runtime::ProbeRecord> ProbeRecords(std::uint64_t update, std::vector<PpokitBlockProbe> const& probes)
{
    std::vector<runtime::ProbeRecord> records;
    for (PpokitBlockProbe const& probe : probes)
    {
        if (records.empty() || records.back().network != probe.network)
        {
            records.push_back({update, probe.network, {}});
        }
        runtime::BlockProbe block;
        block.block = probe.block;
        block.type = probe.type;
        block.samples = static_cast<std::size_t>(probe.samples);
        block.mean = probe.mean;
        block.deviation = probe.deviation;
        block.minimum = probe.minimum;
        block.maximum = probe.maximum;
        block.deadShare = probe.deadShare;
        block.saturatedShare = probe.saturatedShare;
        block.hasGradient = probe.hasGradient != 0;
        block.gradientNorm = probe.gradientNorm;
        records.back().blocks.push_back(std::move(block));
    }
    return records;
}

/** @brief How one played episode went. */
struct PlayedEpisode final
{
    double episodeReturn = 0.0;
    std::size_t steps = 0;
    runtime::StepEnd end = runtime::StepEnd::Running;
};

/** @brief Pacing of a played episode: as fast as possible, or one step every `stepSeconds`. */
struct Pace final
{
    bool realtime = false;
    double stepSeconds = 0.0;
};

/** @brief Safe cancellation of play or a campaign. Partial episodes are never reported or promoted. */
struct RunStopped {};

void CheckPlaying(ipc::Worker* control)
{
    if (control && !control->Continue()) throw RunStopped{};
}

/** @brief Keep a stopped or paused real-time simulation responsive even with a long step interval. */
void PaceStep(Pace const& pace, ipc::Worker* control)
{
    if (!pace.realtime) return;
    auto const duration = std::chrono::duration<double>(pace.stepSeconds);
    if (!control) { std::this_thread::sleep_for(duration); return; }
    auto const end = std::chrono::steady_clock::now() + duration;
    auto now = std::chrono::steady_clock::now();
    while (now < end)
    {
        CheckPlaying(control);
        std::this_thread::sleep_until(std::min<decltype(end)>(end, now + std::chrono::milliseconds(10)));
        now = std::chrono::steady_clock::now();
    }
}

/**
 * @brief Plays one episode from `signals.current` (the first state) with the policy's
 *        deterministic actions; the observers see every step.
 * @throws std::runtime_error when the episode does not end within MaximumEvaluationSteps.
 */
/** @brief Where the world frames of an episode are recorded, and the episode's place in its campaign. */
struct EpisodeRecording final
{
    view::ReplayWriter* writer = nullptr;
    std::uint32_t episode = 0;

    /** @brief Records the world after step `step` of the episode (0: its first state). */
    void Record(StepSignals const& signals, std::size_t step) const
    {
        if (writer == nullptr || signals.world.empty()) return;
        if (!writer->Write(episode, static_cast<std::uint32_t>(step), static_cast<std::uint32_t>(signals.agents),
                signals.world.data()))
            throw std::runtime_error("the replay file can no longer be written");
    }
};

PlayedEpisode PlayEpisode(environment::Environment& environment, Actor& actor, StepSignals& signals,
    runtime::ObserverSet& observers, Pace const& pace, ipc::Worker* control,
    EpisodeRecording const& recording = EpisodeRecording{})
{
    PlayedEpisode played;
    actor.StartEpisode();
    recording.Record(signals, 0);
    while (!runtime::EndsEpisode(played.end))
    {
        CheckPlaying(control);
        if (played.steps == MaximumEvaluationSteps)
        {
            throw std::runtime_error("an episode exceeded " + std::to_string(MaximumEvaluationSteps)
                + " steps: the environment must terminate or truncate its episodes");
        }
        actor.Act(signals);
        played.end = signals.Step(environment, observers);
        played.episodeReturn += signals.TeamReward();
        ++played.steps;
        recording.Record(signals, played.steps);
        if (!runtime::EndsEpisode(played.end))
        {
            signals.Advance();
        }
        PaceStep(pace, control);
    }
    return played;
}

/**
 * @brief Whether an environment reports the weight it was given. An environment may keep its
 *        weights in single precision: the comparison allows that rounding, and nothing more.
 */
bool SameWeight(double reported, double given) noexcept
{
    constexpr double SinglePrecision = 1e-6;
    return std::abs(reported - given) <= SinglePrecision * std::max(1.0, std::abs(given));
}

/**
 * @brief Gives an environment the weights of task.json, and checks that it applies them.
 * @details Called for every environment ppokit-run creates, once its training state and its
 * curriculum stage are in place: whatever the library started with or an earlier run saved,
 * the weights of the following steps are those of task.json.
 * @return The weights as the environment reports them: those of task.json, in the precision
 *         the environment multiplies its channels with.
 * @throws std::runtime_error naming the channel whose weight the environment does not apply.
 */
std::vector<double> ApplyTaskWeights(environment::Environment& environment, schema::TaskSchema const& task)
{
    std::vector<double> const weights = schema::RewardWeights(task);
    environment.SetWeights(weights.data());
    std::vector<double> applied(weights.size());
    environment.Weights(applied.data());
    for (std::size_t channel = 0; channel < weights.size(); ++channel)
    {
        if (!SameWeight(applied[channel], weights[channel]))
        {
            throw std::runtime_error("the environment does not apply the weight of reward channel '"
                + task.rewards[channel].name + "' of task.json: it reports "
                + nlohmann::json(applied[channel]).dump() + " instead of " + nlohmann::json(weights[channel]).dump());
        }
    }
    return applied;
}

/**
 * @brief The channels whose weight in force differs from the one recorded with a checkpoint
 *        or a saved model, one "name now (recorded then)" each; empty when nothing differs
 *        or nothing comparable was recorded.
 * @param weights Weights in force, as the environment reports them (ApplyTaskWeights): what a
 *        run records, so an environment that keeps single precision compares equal to itself.
 */
std::vector<std::string> WeightDifferences(schema::TaskSchema const& task, std::vector<double> const& weights,
    std::vector<double> const& recorded)
{
    std::vector<std::string> differences;
    if (recorded.size() != weights.size()) return differences;
    for (std::size_t channel = 0; channel < weights.size(); ++channel)
    {
        if (recorded[channel] != weights[channel])
        {
            differences.push_back(task.rewards[channel].name + " " + nlohmann::json(task.rewards[channel].weight).dump()
                + " (" + nlohmann::json(recorded[channel]).dump() + " recorded)");
        }
    }
    return differences;
}

/**
 * @brief Says, for eval and play, that task.json has changed the reward weights since the
 *        model was saved: the rewards reported are those of task.json.
 */
void AnnounceWeightDifferences(schema::TaskSchema const& task, std::vector<double> const& weights,
    std::vector<double> const& recorded)
{
    std::vector<std::string> const differences = WeightDifferences(task, weights, recorded);
    if (differences.empty()) return;
    std::cout << "Reward weights: those of task.json; they differ from the ones recorded with the model:";
    for (std::string const& difference : differences) std::cout << "\n  " << difference;
    std::cout << std::endl;
}

/** @brief Transactional training state stored in one publication generation. */
struct TrainingStateEnvelope final
{
    /** @brief Training state of environment 0, the only one of a single-environment run. */
    std::string environment;
    /** @brief Training states of environments 1, 2... of a run that steps several together. */
    std::vector<std::string> otherEnvironments;
    std::optional<std::string> curriculum;
    /**
     * @brief Set when `curriculum` is the progress of a curriculum that is switched off: the
     *        update of the last generation trained with it.
     */
    std::optional<std::uint64_t> curriculumPausedSince;
};

/**
 * @brief Progress of a curriculum that is switched off, carried unchanged from generation to
 *        generation so that switching it on again continues where it stopped.
 */
struct PausedCurriculum final
{
    /** @brief CurriculumEngine::StateJson of the last generation trained with the curriculum. */
    std::string state;
    /** @brief Update of that generation; the updates trained since count for no stage. */
    std::uint64_t since = 0;
};

TrainingStateEnvelope DecodeTrainingState(std::string const& text)
{
    auto const document = nlohmann::json::parse(text, nullptr, false);
    if (!document.is_object() || document.value("schema", std::string{}) != "ppokit.run-training-state/1")
        return {text, {}, std::nullopt, std::nullopt};
    if (!document.contains("environment") || !document.at("environment").is_string())
        throw std::runtime_error("published run state has no environment state");
    TrainingStateEnvelope state{document.at("environment").get<std::string>(), {}, std::nullopt, std::nullopt};
    if (document.contains("other_environments"))
    {
        nlohmann::json const& others = document.at("other_environments");
        bool const texts = others.is_array() && std::all_of(others.begin(), others.end(),
            [](nlohmann::json const& other) { return other.is_string(); });
        if (!texts) throw std::runtime_error("published states of the other environments are not a list of texts");
        state.otherEnvironments = others.get<std::vector<std::string>>();
    }
    if (document.contains("curriculum"))
    {
        if (!document.at("curriculum").is_string())
            throw std::runtime_error("published curriculum state is not text");
        state.curriculum = document.at("curriculum").get<std::string>();
        if (document.contains("curriculum_paused_since"))
        {
            if (!document.at("curriculum_paused_since").is_number_unsigned())
                throw std::runtime_error("published curriculum pause is not an update number");
            state.curriculumPausedSince = document.at("curriculum_paused_since").get<std::uint64_t>();
        }
    }
    return state;
}

/**
 * @brief The state published with a generation.
 * @param environments Training state of each environment of the run, environment 0 first. A
 *        single environment is written as before several could step together.
 * @param curriculum The curriculum that runs, or nullptr.
 * @param paused Without a running curriculum: the progress of the one switched off, or nullptr.
 */
std::string EncodeTrainingState(std::vector<std::string> environments, runtime::CurriculumEngine const* curriculum,
    PausedCurriculum const* paused)
{
    nlohmann::json state{{"schema", "ppokit.run-training-state/1"}, {"environment", std::move(environments.at(0))}};
    if (environments.size() > 1)
    {
        state["other_environments"] = std::vector<std::string>(
            std::make_move_iterator(environments.begin() + 1), std::make_move_iterator(environments.end()));
    }
    if (curriculum != nullptr) state["curriculum"] = curriculum->StateJson();
    else if (paused != nullptr)
    {
        state["curriculum"] = paused->state;
        state["curriculum_paused_since"] = paused->since;
    }
    return state.dump();
}

/**
 * @brief Seed of environment `index` of a training run.
 * @details Environment 0 keeps the run's seed: a run of one environment is the run it always
 * was. The others take a seed derived from it and their index (the SplitMix64 finalizer), so
 * that environments of neighbouring seeds do not replay each other's episodes.
 */
std::uint64_t EnvironmentSeed(std::uint64_t seed, std::size_t index) noexcept
{
    if (index == 0)
    {
        return seed;
    }
    std::uint64_t mixed = seed + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(index);
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
    return mixed ^ (mixed >> 31);
}

/** @brief One environment of a training run: its instance, the buffers of its steps and where its episode stands. */
struct TrainedEnvironment final
{
    TrainedEnvironment(RunSetup const& setup, std::uint64_t seed)
        : environment(setup.environment, setup.project.root, seed), signals(setup.environment->Info()),
          acted(setup.environment->Info().agentCapacity, 0)
    {
    }

    environment::Environment environment;
    StepSignals signals;
    /** @brief Agents that acted in the episode in progress: the reward ledger closes their episodes at its end. */
    std::vector<std::uint8_t> acted;
    /** @brief The next step starts an episode (JSBSim resumes at a new episode: the reset waits for that step). */
    bool needsReset = true;
    /** @brief How the last step ended. */
    runtime::StepEnd end = runtime::StepEnd::Running;
    /** @brief A curriculum stage chosen while the episode was running waits for its end. */
    bool stagePending = false;
    /** @brief Number of the curriculum stage change the episode in progress began under. */
    std::uint64_t episodeStage = 0;
};

/**
 * @brief The environments a training run steps together, and the threads that step them.
 * @details Every environment has its own instance and buffers; a reset or a step of one
 * touches nothing of another, so they may run on several threads (StepPool) without any lock.
 * What reads or changes several of them (the learner, the journal, the curriculum, the
 * observers) runs on the caller's thread, between two steps, in environment order.
 * Environments are created and destroyed one at a time, on the caller's thread.
 *
 * Threads: a given number of them step the environments from the first step on. When the
 * number is left to the run ("auto"), the first steps run on the caller's thread and are
 * timed: the threads are created only if they would save more than they cost (ChooseThreads).
 * The choice changes the speed and no result.
 *
 * Environments of a library that does not declare parallel instances may share state: they
 * take turns on the caller's thread, in an order that does not depend on the environment the
 * observers watch (every step, the observers, then every begin_step).
 *
 * Curriculum: a stage always applies between two episodes. A change decided at an update
 * boundary applies to every environment at once (the caller abandons the episodes in
 * progress); a change decided when an episode ends applies at once to the environments
 * between two episodes, and to each other one when its own episode ends. An episode that
 * began under an earlier stage does not count for the promotion of the new one
 * (CountsForStage).
 */
class TrainingEnvironments final
{
public:
    /**
     * @param seed Seed of environment 0; the others derive theirs (EnvironmentSeed).
     * @param threads Threads that step the environments, the caller's included; one when the
     *        library does not declare parallel instances.
     * @param measured The threads are used only if the first steps show that they pay ("auto").
     */
    TrainingEnvironments(RunSetup const& setup, std::uint64_t seed, std::size_t count, std::size_t threads,
        bool measured)
        : threads_(std::min(threads, count)), takeTurns_(setup.environment->Info().parallelInstances == 0)
    {
        if (takeTurns_ && threads_ != 1)
        {
            throw std::logic_error("environments that may share state step on one thread");
        }
        measuring_ = measured && threads_ > 1;
        if (threads_ > 1 && !measuring_)
        {
            pool_ = std::make_unique<runtime::StepPool>(count, threads_);
        }
        environments_.reserve(count);
        for (std::size_t index = 0; index < count; ++index)
        {
            environments_.push_back(std::make_unique<TrainedEnvironment>(setup, EnvironmentSeed(seed, index)));
        }
    }

    std::size_t Count() const noexcept { return environments_.size(); }
    /** @brief Threads that step the environments now, the caller's included. */
    std::size_t Threads() const noexcept { return pool_ ? pool_->Threads() : 1; }
    /** @brief Threads the run takes if the first steps show that they pay; 0 when nothing is left to choose. */
    std::size_t ThreadsConsidered() const noexcept { return measuring_ ? threads_ : 0; }
    TrainedEnvironment& At(std::size_t index) { return *environments_[index]; }
    TrainedEnvironment const& At(std::size_t index) const { return *environments_[index]; }

    void SetLearning(bool learning)
    {
        for (auto const& entry : environments_) entry->environment.SetLearning(learning);
    }

    /** @brief The training state of every environment, environment 0 first. */
    std::vector<std::string> TrainingStates() const
    {
        std::vector<std::string> states;
        states.reserve(environments_.size());
        for (auto const& entry : environments_) states.push_back(entry->environment.TrainingState());
        return states;
    }

    /**
     * @brief Gives every environment the state saved for it; an environment the saved run did
     *        not have starts from the empty state, as in a fresh run.
     */
    void RestoreTrainingStates(TrainingStateEnvelope const& state)
    {
        environments_[0]->environment.RestoreTrainingState(state.environment);
        for (std::size_t index = 1; index < environments_.size(); ++index)
        {
            bool const saved = index - 1 < state.otherEnvironments.size();
            environments_[index]->environment.RestoreTrainingState(
                saved ? state.otherEnvironments[index - 1] : std::string{});
        }
    }

    /** @brief A fresh run: every environment forgets what it may have read of an earlier one. */
    void ForgetTrainingStates()
    {
        for (auto const& entry : environments_) entry->environment.RestoreTrainingState({});
    }

    /**
     * @brief The curriculum stage of every environment, at once: the caller starts new episodes
     *        everywhere before the next step (an update boundary, a campaign's promotion).
     */
    void ApplyStage(std::string const& name, std::string const& payload)
    {
        ++stage_;
        for (auto const& entry : environments_)
        {
            entry->environment.ApplyCurriculumStage(name, payload);
            entry->stagePending = false;
        }
    }

    /**
     * @brief A stage decided when an episode ended: at once for the environments between two
     *        episodes, at the end of its own episode for each other one (ApplyPendingStage).
     */
    void ChangeStage(std::string const& name, std::string const& payload)
    {
        ++stage_;
        for (auto const& entry : environments_)
        {
            entry->stagePending = !entry->needsReset;
            if (entry->needsReset)
            {
                entry->environment.ApplyCurriculumStage(name, payload);
            }
        }
    }

    /** @brief Gives an environment whose episode just ended the stage that was waiting for it. */
    void ApplyPendingStage(TrainedEnvironment& entry, std::string const& name, std::string const& payload)
    {
        if (entry.stagePending && entry.needsReset)
        {
            entry.environment.ApplyCurriculumStage(name, payload);
            entry.stagePending = false;
        }
    }

    /** @brief Whether the episode an environment just ended began under the stage now in force. */
    bool CountsForStage(TrainedEnvironment const& entry) const noexcept { return entry.episodeStage == stage_; }

    /** @brief Every environment starts an episode at its next step (the episodes in progress are abandoned). */
    void RestartEpisodes() noexcept
    {
        for (auto const& entry : environments_) entry->needsReset = true;
    }

    /** @brief Starts an episode in every environment whose last one ended, or that has none yet. */
    void ResetEnded()
    {
        bool any = false;
        for (auto const& entry : environments_)
        {
            if (entry->needsReset)
            {
                entry->episodeStage = stage_;
                any = true;
            }
        }
        if (any)
        {
            RunOnEach(&ResetOne);
        }
    }

    /**
     * @brief One step of every environment from its `signals.action`, then what each one acts
     *        on next (begin_step) when its episode goes on.
     * @param observers Called with the step of environment `observed`, between its step and its
     *        begin_step, on the caller's thread.
     * @param observed The environment the observers watch; none when it is not below Count().
     */
    void Step(runtime::ObserverSet& observers, std::size_t observed)
    {
        bool const watching = observed < environments_.size();
        // Environments that take turns prepare their next step after the observers, whichever is watched.
        observed_ = takeTurns_ ? AllWait : observed;
        if (measuring_)
        {
            MeasureStep();
        }
        else
        {
            RunOnEach(&StepOne);
        }
        for (auto const& entry : environments_)
        {
            entry->needsReset = runtime::EndsEpisode(entry->end);
        }
        if (watching)
        {
            observers.Notify(environments_[observed]->signals.Observed());
        }
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            TrainedEnvironment& entry = *environments_[index];
            if ((takeTurns_ || index == observed) && !entry.needsReset)
            {
                BeginNextStep(entry);
            }
        }
    }

private:
    /** @brief StepPool job: the reset of environment `index`, when it needs one. */
    static void ResetOne(void* context, std::size_t index)
    {
        TrainedEnvironment& entry = *static_cast<TrainingEnvironments*>(context)->environments_[index];
        if (entry.needsReset)
        {
            entry.signals.Reset(entry.environment);
        }
    }

    /**
     * @brief StepPool job: the step of environment `index`, then its begin_step. An environment
     *        that waits (the watched one, or all of them: observed_) stops after its step: the
     *        observers see it first (Step).
     */
    static void StepOne(void* context, std::size_t index)
    {
        TrainingEnvironments& self = *static_cast<TrainingEnvironments*>(context);
        TrainedEnvironment& entry = *self.environments_[index];
        StepSignals& signals = entry.signals;
        entry.end = entry.environment.Step(signals.action.data(), signals.observation.data(), signals.available.data(),
            signals.World(), signals.rewards.data(), signals.channels.data());
        bool const waits = self.observed_ == AllWait || index == self.observed_;
        if (!waits && !runtime::EndsEpisode(entry.end))
        {
            BeginNextStep(entry);
        }
    }

    /** @brief Runs a job on every environment: a plain loop on one thread, the pool on several. */
    void RunOnEach(runtime::StepPool::Job job)
    {
        if (pool_)
        {
            pool_->Run(job, this);
            return;
        }
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            job(this, index);
        }
    }

    /** @brief One of the first steps of a run that chooses its threads: on the caller's thread, timed. */
    void MeasureStep()
    {
        auto const start = std::chrono::steady_clock::now();
        RunOnEach(&StepOne);
        fastestStep_ = std::min(fastestStep_, std::chrono::steady_clock::now() - start);
        if (++measuredSteps_ == MeasuredSteps)
        {
            ChooseThreads();
        }
    }

    /**
     * @brief Takes the threads when they would save more than they cost.
     * @details On `threads_` threads the steps of the environments take about 1/threads_ of the
     * time they take one after the other. The fastest of the measured steps is the one that
     * counts: it is not lengthened by whatever else the machine was doing, and a step that
     * pays at its fastest always pays.
     */
    void ChooseThreads()
    {
        measuring_ = false;
        auto const saved = fastestStep_ - fastestStep_ / static_cast<std::int64_t>(threads_);
        // In tenths of a microsecond: the steps of a small environment take less than one.
        std::ostringstream shown;
        shown << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::micro>(fastestStep_).count();
        std::string const microseconds = shown.str();
        if (saved < WorthThreads)
        {
            std::cout << "Collection stays on one thread: a step of the " << environments_.size()
                      << " environments takes " << microseconds << " us, too little for threads to pay." << std::endl;
            return;
        }
        pool_ = std::make_unique<runtime::StepPool>(environments_.size(), threads_);
        std::cout << "Collection goes on on " << threads_ << " threads: a step of the " << environments_.size()
                  << " environments takes " << microseconds << " us." << std::endl;
    }

    /** @brief The state the agents of a continuing episode act on next (see StepSignals::Step). */
    static void BeginNextStep(TrainedEnvironment& entry)
    {
        StepSignals& signals = entry.signals;
        entry.environment.BeginStep(signals.observation.data(), signals.available.data(), signals.World());
    }

    /** @brief Value of observed_ when every environment waits for the observers before its begin_step. */
    static constexpr std::size_t AllWait = std::numeric_limits<std::size_t>::max();

    /** @brief Steps timed before a run chooses its threads. */
    static constexpr std::size_t MeasuredSteps = 64;
    /**
     * @brief What threads must save at each step to be taken: well above what handing the
     *        steps to them costs (about a microsecond when they are awake, tens when asleep).
     */
    static constexpr std::chrono::microseconds WorthThreads{25};

    std::vector<std::unique_ptr<TrainedEnvironment>> environments_;
    /** @brief Threads the environments step on when there are several of them (the size of the pool). */
    std::size_t threads_;
    /** @brief The threads beyond the caller's; none while the environments step on the caller's thread. */
    std::unique_ptr<runtime::StepPool> pool_;
    /** @brief The first steps are being timed to choose the threads (MeasureStep). */
    bool measuring_ = false;
    std::size_t measuredSteps_ = 0;
    std::chrono::steady_clock::duration fastestStep_ = std::chrono::steady_clock::duration::max();
    /** @brief The environments may share state (no parallel instances declared): see the class comment. */
    bool takeTurns_;
    /** @brief Environment watched during the step in progress, or AllWait (read by the step jobs). */
    std::size_t observed_ = 0;
    /** @brief Number of curriculum stage changes so far (see CountsForStage). */
    std::uint64_t stage_ = 0;
};

/**
 * @brief Gives every environment of a training run the weights of task.json (ApplyTaskWeights).
 * @return The weights in force, as the environments report them.
 */
std::vector<double> ApplyTaskWeights(TrainingEnvironments& environments, schema::TaskSchema const& task)
{
    std::vector<double> const weights = ApplyTaskWeights(environments.At(0).environment, task);
    for (std::size_t index = 1; index < environments.Count(); ++index)
    {
        if (ApplyTaskWeights(environments.At(index).environment, task) != weights)
            throw std::runtime_error("the environments of the run do not report the same reward weights");
    }
    return weights;
}

/**
 * @brief The reward weights recorded with the generation a run resumes: those of its manifest,
 *        else those its journal had in force at that update; empty when neither tells.
 * @details Traceability only: they are compared with the weights of task.json to show what
 * changed since the checkpoint (AnnounceTrainingWeights), and never applied.
 */
std::vector<double> WeightsRecordedAtResume(std::optional<runtime::PublishedGeneration> const& generation,
    fs::path const& journal, std::uint64_t updates, std::size_t channels)
{
    if (generation) return generation->rewardWeights;
    if (!fs::exists(journal)) return {};
    runtime::RunLog const log = runtime::LoadRunLog(journal);
    if (log.header.channels.size() != channels) return {};
    return runtime::WeightsAfter(log, updates);
}

/**
 * @brief Prints the reward weights a training starts with, one channel a line: those of
 *        task.json. A channel whose weight was another when the resumed checkpoint was saved
 *        says so on its line.
 * @param weights Weights in force, as the environments report them (ApplyTaskWeights).
 * @param recorded Weights recorded with the resumed checkpoint; empty for a run that starts.
 */
void AnnounceTrainingWeights(schema::TaskSchema const& task, std::vector<double> const& weights,
    std::vector<double> const& recorded)
{
    bool const comparable = recorded.size() == weights.size();
    std::size_t changed = 0;
    for (std::size_t channel = 0; comparable && channel < weights.size(); ++channel)
        changed += recorded[channel] != weights[channel] ? 1 : 0;
    std::cout << "Reward weights (task.json)";
    if (changed != 0)
        std::cout << ", " << changed << " changed since the checkpoint was saved (its weights are not restored)";
    std::cout << ":\n";
    for (std::size_t channel = 0; channel < weights.size(); ++channel)
    {
        std::cout << "  " << task.rewards[channel].name << " " << nlohmann::json(task.rewards[channel].weight).dump();
        if (comparable && recorded[channel] != weights[channel])
            std::cout << "  (was " << nlohmann::json(recorded[channel]).dump() << " in the checkpoint)";
        std::cout << "\n";
    }
    std::cout << std::flush;
}

struct CurriculumEvaluationContext final
{
    std::string name;
    std::string payload;
};

/**
 * @brief The stage play or eval was asked to play (--curriculum-stage NAME), read from the
 *        project's curriculum whether it is switched on or not; nothing without the option.
 * @details The policy keeps its saved context (the environment's training state); the stage
 * is applied on top of it, as a training applies it between two episodes.
 * @throws UsageError when the project declares no curriculum or has no such stage.
 */
std::optional<CurriculumEvaluationContext> RequestedStage(RunSetup const& setup, Options const& options)
{
    if (options.curriculumStage.empty()) return std::nullopt;
    if (setup.project.externalCurriculum.empty())
        throw UsageError("--curriculum-stage needs a curriculum declared by project.json (\"externalCurriculum\")");
    runtime::OrchestrationPlan const plan =
        runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum);
    for (runtime::OrchestrationStage const& stage : plan.stages)
    {
        if (stage.name == options.curriculumStage)
        {
            std::cout << "Curriculum stage '" << stage.name << "' selected.\n";
            return CurriculumEvaluationContext{stage.name, stage.payload};
        }
    }
    throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
}

/**
 * @brief One campaign of `suite`: for each seed, an environment created with it; each episode
 *        starts with reset_evaluation (its place in the campaign) and reports its metrics.
 * @param trainingState The environment's training state the campaign is played at (the
 *        training run's, e.g. its curriculum level); nothing: as the environment starts.
 */
eval::EvaluationReport RunCampaign(RunSetup const& setup, eval::EvaluationSuite const& suite, Actor& actor,
    runtime::ObserverSet& observers, std::optional<std::string> const& trainingState, ipc::Worker* control,
    nlohmann::json* context = nullptr, CurriculumEvaluationContext const* curriculum = nullptr,
    view::ReplayWriter* replay = nullptr)
{
    eval::EvaluationReport report;
    report.suite = suite.name;
    StepSignals signals(setup.environment->Info());
    std::vector<double> metrics(setup.task.metrics.size());
    auto const total = static_cast<std::uint32_t>(suite.Episodes());
    std::uint32_t index = 0;
    std::unique_ptr<environment::Environment> instance;
    for (std::uint32_t const seed : suite.seeds)
    {
        CheckPlaying(control);
        if (!instance || !suite.campaignEnvironment)
        {
            instance = std::make_unique<environment::Environment>(setup.environment, setup.project.root, seed);
            instance->SetLearning(false);
            if (trainingState) instance->RestoreTrainingState(DecodeTrainingState(*trainingState).environment);
            if (curriculum) instance->ApplyCurriculumStage(curriculum->name, curriculum->payload);
            auto const effective = ApplyTaskWeights(*instance, setup.task);
            if (context && index == 0)
            {
                (*context)["effective_environment_state"] = instance->TrainingState();
                (*context)["reward_weights"] = effective;
            }
        }
        auto& environment = *instance;
        for (std::size_t repeat = 0; repeat < suite.episodesPerSeed; ++repeat)
        {
            environment.ResetEvaluation(
                seed, index, total, signals.current.data(), signals.currentAvailable.data(), signals.World());
            PlayedEpisode const played =
                PlayEpisode(environment, actor, signals, observers, Pace{}, control, EpisodeRecording{replay, index});
            eval::EpisodeResult result;
            result.seed = seed;
            result.episodeReturn = played.episodeReturn;
            result.length = played.steps;
            result.terminated = played.end == runtime::StepEnd::Terminated;
            if (!metrics.empty())
            {
                environment.EpisodeMetrics(metrics.data());
                result.metrics = metrics;
            }
            report.episodes.push_back(std::move(result));
            ++index;
        }
    }
    eval::Summarize(suite, report);
    return report;
}

/** @brief Gates or goal conditions as the journal writes them. */
std::vector<runtime::EvaluationGate> ToConditions(std::vector<eval::GateResult> const& results)
{
    std::vector<runtime::EvaluationGate> conditions;
    for (eval::GateResult const& result : results)
    {
        char const* comparison = result.gate.comparison == eval::Comparison::GreaterOrEqual ? ">=" : "<=";
        conditions.push_back({result.gate.metric, comparison, result.gate.threshold, result.value, result.passed});
    }
    return conditions;
}

/** @brief The campaign as a journal event: built-in metrics, then the aggregates. */
runtime::EvaluationRecord ToRecord(std::uint64_t update, eval::EvaluationReport const& report, bool promoted)
{
    runtime::EvaluationRecord record;
    record.update = update;
    record.suite = report.suite;
    record.episodes = report.episodes.size();
    record.passed = report.Passed();
    record.promoted = promoted;
    for (std::string const& name : eval::BuiltInMetrics())
    {
        record.metrics.emplace_back(name, report.Metric(name));
    }
    for (eval::NamedValue const& aggregate : report.aggregates)
    {
        record.metrics.emplace_back(aggregate.name, aggregate.value);
    }
    record.goalReached = report.GoalReached();
    record.gates = ToConditions(report.gates);
    record.goal = ToConditions(report.goal);
    return record;
}

/** @brief One line per campaign: its verdict, then each gate with its value. */
void PrintCampaign(eval::EvaluationReport const& report, std::optional<std::uint64_t> update, bool promoted)
{
    std::cout << "evaluation '" << report.suite << "'";
    if (update)
    {
        std::cout << " at update " << *update;
    }
    std::cout << ": " << report.episodes.size() << " episodes, " << (report.Passed() ? "passed" : "not passed");
    if (promoted)
    {
        std::cout << ", new BEST";
    }
    if (!report.goal.empty())
    {
        std::cout << (report.GoalReached() ? ", goal reached" : ", goal not reached");
    }
    for (std::vector<eval::GateResult> const* conditions : {&report.gates, &report.goal})
    {
        for (eval::GateResult const& gate : *conditions)
        {
            std::cout << "  [" << gate.gate.metric << " " << gate.value << (gate.passed ? " ok" : " not met") << "]";
        }
    }
    std::cout << std::endl;
}

/** @brief Whether a suite run during training has a campaign at this update (and always after the last). */
bool CampaignDue(eval::EvaluationSuite const& suite, std::uint64_t updates, bool last) noexcept
{
    return suite.everyUpdates != 0 && (last || updates % suite.everyUpdates == 0);
}

bool AnyCampaignDue(std::vector<eval::EvaluationSuite> const& suites, std::uint64_t updates, bool last) noexcept
{
    for (eval::EvaluationSuite const& suite : suites)
    {
        if (CampaignDue(suite, updates, last))
        {
            return true;
        }
    }
    return false;
}

/** @brief Writes the curriculum status the Studio reads (stage, window, last decision), atomically. */
void WriteCurriculumStatus(schema::Project const& project, runtime::CurriculumEngine const& curriculum)
{
    fs::path const status = project.externalCurriculumProgress.empty()
        ? project.Checkpoints() / "curriculum-status.json"
        : project.root / project.externalCurriculumProgress;
    std::string const text = curriculum.StatusJson();
    artifacts::WriteFileAtomically(status, [&text](std::ostream& output) { output << text; },
        artifacts::AtomicWriteOptions{}, "curriculum status");
}

/** @brief Independent reasons to finish after the scheduled campaigns of an update. */
struct CampaignOutcome final
{
    bool goalReached = false;
    bool curriculumEnded = false;
    /** @brief A promotion gave the training environments another stage: their episodes cannot go on. */
    bool trainingStageChanged = false;
};

/**
 * @brief Evaluate the just-published generation with its own actor and environment state, and
 *        report each result to the common curriculum engine.
 * @return Whether the requested suite or the common curriculum ended training, and whether a
 *         promotion changed the stage of the training environments (the caller then abandons
 *         the episodes in progress).
 */
CampaignOutcome RunDueCampaigns(RunSetup const& setup, Options const& options, std::uint64_t updates, bool last,
    TrainingEnvironments& training, runtime::ObserverSet& observers, runtime::RunLogWriter& journal,
    ipc::Worker* control, runtime::CurriculumEngine* curriculum, PausedCurriculum const* paused)
{
    auto const generation = runtime::VerifyPublication(setup.project);
    if (!generation || generation->update != updates)
        throw std::runtime_error("training campaign requires the complete publication of update " + std::to_string(updates));
    auto const file = setup.project.TrainingPolicy();
    CampaignOutcome outcome;
    std::string publishedState = generation->state;
    std::optional<CurriculumEvaluationContext> evaluationContext;
    if (curriculum)
    {
        evaluationContext = CurriculumEvaluationContext{curriculum->StageName(), curriculum->Payload(curriculum->Stage())};
    }
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (!CampaignDue(suite, updates, last))
        {
            continue;
        }
        auto const actor = OpenActor(setup, file, generation->policyDigest);
        auto report = RunCampaign(setup, suite, *actor, observers, generation->state, control, nullptr,
            evaluationContext ? &*evaluationContext : nullptr);
        report.policySha256 = generation->policyDigest;
        // The campaign was played at the stage being learned: the BEST ranks by stage first.
        if (curriculum) report.curriculum = eval::CurriculumStage{curriculum->Stage(), curriculum->StageName()};
        // The BEST keeps the training checkpoint published with the policy: networks and optimizers.
        eval::BestCandidate const candidate{file, setup.project.LatestCheckpoint(), generation->trainingDigest};
        bool const promoted = !suite.best.empty()
            && eval::OfferBest(setup.project.Checkpoints(), suite, updates, candidate, report, generation->state,
                generation->rewardWeights);
        journal.WriteEvaluation(ToRecord(updates, report, promoted));
        PrintCampaign(report, updates, promoted);
        // Every due suite observes the original evaluation context. The training state,
        // however, must include each completed campaign even if Stop interrupts a later one.
        bool curriculumChanged = false;
        if (curriculum)
        {
            std::vector<std::pair<std::string, double>> metrics;
            for (std::string const& name : eval::BuiltInMetrics()) metrics.emplace_back(name, report.Metric(name));
            for (eval::NamedValue const& aggregate : report.aggregates)
                metrics.emplace_back(aggregate.name, aggregate.value);
            runtime::CurriculumDecision const decision = curriculum->RecordEvaluation(report.suite, metrics, report.Passed());
            std::cout << "curriculum: " << decision.reason << std::endl;
            outcome.curriculumEnded = outcome.curriculumEnded || decision.completed;
            curriculumChanged = decision.changed;
            if (decision.changed)
            {
                training.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                outcome.trainingStageChanged = true;
            }
        }
        std::string const state = EncodeTrainingState(training.TrainingStates(), curriculum, paused);
        if (state != publishedState)
        {
            // Reuse the published artifact bytes: a curriculum transition does not update weights.
            runtime::PublishGeneration(setup.project, updates, state, generation->rewardWeights,
                [&](fs::path const& learner, fs::path const& policy) {
                    fs::copy_file(setup.project.LatestCheckpoint(), learner);
                    fs::copy_file(file, policy);
                    if (artifacts::Sha256OfFile(learner) != generation->trainingDigest
                        || artifacts::Sha256OfFile(policy) != generation->policyDigest)
                    {
                        throw std::runtime_error("published artifacts changed during curriculum state publication");
                    }
                });
            publishedState = state;
            // The promotion is published: the status the Studio reads must name the new stage too.
            if (curriculum) WriteCurriculumStatus(setup.project, *curriculum);
        }
        outcome.goalReached = outcome.goalReached || (suite.name == options.untilPassed && report.GoalReached());
        // Every due campaign evaluated the stage captured before this loop. Once it
        // promotes, another suite must wait for a publication under the new payload.
        if (curriculumChanged) break;
    }
    return outcome;
}

/**
 * @brief What learns in a training run: a single-agent learner (decide, append, update when
 *        full) or a team learner (act, observe; it updates by itself).
 */
class Trainee
{
public:
    virtual ~Trainee() = default;
    /** @brief Environments the learner collects from at each step (network_abi.h). */
    virtual std::size_t Environments() const = 0;
    /**
     * @brief The actions of every environment from its `signals.current`, into its
     *        `signals.action`, environment 0 first (the sampling draws in that order).
     */
    virtual void Decide(TrainingEnvironments& environments) = 0;
    /** @brief Records the step every environment just made (TrainingEnvironments::Step), in the same order. */
    virtual void Record(TrainingEnvironments& environments) = 0;
    /**
     * @brief The episodes in progress were abandoned between two rollouts (the environments
     *        are about to be reset): the next Decide opens new episodes.
     */
    virtual void RestartEpisode() = 0;
    /** @brief Whether the rollout is complete: time for Update. */
    virtual bool Ready() const = 0;
    /** @brief The update (made now, or by the team learner at its last step). */
    virtual PpokitUpdateStatistics Update() = 0;
    /** @brief Write both members of a completed update into the unpublished staging directory. */
    virtual void Save(fs::path const& training, fs::path const& policy) = 0;
    virtual void Load(fs::path const& trainingFile) = 0;
    virtual std::uint64_t Updates() const = 0;
    /** @brief The PPO settings of the journal header (`plan`: training.json's). */
    virtual runtime::NamedValues SettingsValues(core::PpoSettings const& plan) const = 0;
    /** @brief The update's metrics, in the journal's names. */
    virtual runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const = 0;
    /** @brief Probes of the last update, when the learner made some. */
    virtual std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const = 0;
};

class SingleTrainee final : public Trainee
{
public:
    SingleTrainee(RunSetupNetwork const& network, fs::path const& project)
        : learner_(network, project), decisions_(learner_.Environments())
    {
    }

    std::size_t Environments() const override { return decisions_.size(); }

    void Decide(TrainingEnvironments& environments) override
    {
        for (std::size_t index = 0; index < decisions_.size(); ++index)
        {
            StepSignals& signals = environments.At(index).signals;
            learner_.Decide(signals.current.data(), signals.action.data(), decisions_[index].logProbability,
                decisions_[index].value, static_cast<std::uint32_t>(index));
        }
    }

    void Record(TrainingEnvironments& environments) override
    {
        // Store each environment's transition as the in-process collector does.
        for (std::size_t index = 0; index < decisions_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            StepSignals const& signals = entry.signals;
            auto const environment = static_cast<std::uint32_t>(index);
            PpokitTransition transition{};
            transition.observation = signals.current.data();
            transition.action = signals.action.data();
            transition.logProbability = decisions_[index].logProbability;
            transition.value = decisions_[index].value;
            transition.reward = signals.rewards[0];
            transition.end = static_cast<std::uint32_t>(entry.end);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                transition.nextValue = learner_.Value(signals.observation.data(), environment);
            }
            learner_.Append(transition, environment);
        }
    }
    /**
     * @brief Between two rollouts a single agent's learner holds no step of the episode; only
     *        networks with a memory (a gru block) have something to forget.
     */
    void RestartEpisode() override { learner_.RestartEpisode(); }
    bool Ready() const override { return learner_.Full(); }
    PpokitUpdateStatistics Update() override { return learner_.Update(); }
    void Save(fs::path const& training, fs::path const& policy) override { learner_.Save(training, policy); }
    void Load(fs::path const& trainingFile) override { learner_.Load(trainingFile); }
    std::uint64_t Updates() const override { return learner_.Updates(); }
    runtime::NamedValues SettingsValues(core::PpoSettings const& plan) const override
    {
        return runtime::PpoSettingsValues(plan);
    }
    runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const override
    {
        return Metrics(statistics);
    }
    std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t /*update*/) const override { return {}; }

private:
    /** @brief What the learner decided for an environment, kept until its step is recorded. */
    struct Decision final
    {
        double logProbability = 0.0;
        double value = 0.0;
    };

    network::Learner learner_;
    /** @brief One decision per environment. */
    std::vector<Decision> decisions_;
};

class TeamTrainee final : public Trainee
{
public:
    TeamTrainee(RunSetupNetwork const& network, fs::path const& project)
        : learner_(network, project), graphBackend_(network->Info().backend != nullptr
              && std::string(network->Info().backend) == PPOKIT_GRAPH_DYNAMIC_BACKEND),
          observations_(learner_.Environments()), available_(learner_.Environments()),
          actions_(learner_.Environments()), rewards_(learner_.Environments()), ends_(learner_.Environments())
    {
    }

    std::size_t Environments() const override { return ends_.size(); }

    void Decide(TrainingEnvironments& environments) override
    {
        // The buffers of an environment swap at each step: their addresses are read again.
        for (std::size_t index = 0; index < ends_.size(); ++index)
        {
            StepSignals& signals = environments.At(index).signals;
            observations_[index] = signals.current.data();
            available_[index] = signals.currentAvailable.data();
            actions_[index] = signals.action.data();
        }
        learner_.Act(observations_.data(), available_.data(), actions_.data(), false);
    }

    void Record(TrainingEnvironments& environments) override
    {
        for (std::size_t index = 0; index < ends_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            observations_[index] = entry.signals.observation.data();
            available_[index] = entry.signals.available.data();
            rewards_[index] = entry.signals.rewards.data();
            ends_[index] = static_cast<std::uint32_t>(entry.end);
        }
        updated_ = learner_.Observe(observations_.data(), available_.data(), rewards_.data(), ends_.data());
    }
    void RestartEpisode() override { learner_.RestartEpisode(); }
    bool Ready() const override { return updated_; }
    PpokitUpdateStatistics Update() override
    {
        updated_ = false;
        return learner_.Statistics();
    }
    void Save(fs::path const& training, fs::path const& policy) override { learner_.Save(training, policy); }
    void Load(fs::path const& trainingFile) override { learner_.Load(trainingFile); }
    std::uint64_t Updates() const override { return learner_.Updates(); }
    runtime::NamedValues SettingsValues(core::PpoSettings const& plan) const override
    {
        auto values = TeamSettingsValues(learner_.Settings());
        if (graphBackend_)
        {
            // These graph optimizer and distribution settings come from training.json;
            // native team backends may instead own their settings independently.
            values.emplace_back("target_kl", plan.targetKl);
            values.emplace_back("max_gradient_norm", plan.maxGradientNorm);
            values.emplace_back("actor_learning_rate", plan.actorLearningRate);
            values.emplace_back("critic_learning_rate", plan.criticLearningRate);
            values.emplace_back("initial_log_std", plan.initialLogStd);
            values.emplace_back("minimum_log_std", plan.minimumLogStd);
            values.emplace_back("maximum_log_std", plan.maximumLogStd);
        }
        return values;
    }
    runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const override
    {
        return TeamMetrics(statistics);
    }
    std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const override
    {
        return ProbeRecords(update, learner_.Probes());
    }

private:
    network::TeamLearner learner_;
    bool graphBackend_ = false;
    /** @brief One buffer per environment, as the learner takes them (network_abi.h). */
    std::vector<float const*> observations_;
    std::vector<std::uint8_t const*> available_;
    std::vector<float*> actions_;
    std::vector<double const*> rewards_;
    std::vector<std::uint32_t> ends_;
    bool updated_ = false;
};

std::unique_ptr<Trainee> CreateTrainee(RunSetupNetwork const& network, fs::path const& project)
{
    if (network->Info().agentCapacity > 1)
    {
        return std::make_unique<TeamTrainee>(network, project);
    }
    return std::make_unique<SingleTrainee>(network, project);
}

/**
 * @brief Records the step's weighted channels of every agent of an environment that acted;
 *        closes their episodes at its end.
 * @param firstStream Ledger stream of the environment's first agent (its agents follow).
 */
void RecordStep(runtime::RewardLedger& ledger, TrainedEnvironment& entry, std::size_t firstStream)
{
    StepSignals const& signals = entry.signals;
    for (std::size_t agent = 0; agent < signals.agents; ++agent)
    {
        if (signals.currentAvailable[agent] != 0)
        {
            ledger.RecordWeighted(firstStream + agent, signals.channels.data() + agent * signals.channelCount,
                signals.rewards[agent]);
            entry.acted[agent] = 1;
        }
    }
    if (!entry.needsReset)
    {
        return;
    }
    for (std::size_t agent = 0; agent < signals.agents; ++agent)
    {
        if (entry.acted[agent] != 0)
        {
            ledger.EndEpisode(firstStream + agent);
            entry.acted[agent] = 0;
        }
    }
}

/**
 * @brief Forgets the episodes in progress of a training run, abandoned between two rollouts
 *        because the curriculum gave the training environments another stage.
 * @details A stage may rebuild the world (another team, another scenario), so the episodes
 * cannot go on: every environment is reset before its next step. The learner opens new
 * episodes at its next decision, and the journal does not add the rewards of an abandoned
 * episode to the next one. Harmless for an episode that had just ended.
 */
void AbandonEpisodes(Trainee& trainee, runtime::RewardLedger& ledger, TrainingEnvironments& environments)
{
    trainee.RestartEpisode();
    for (std::size_t index = 0; index < environments.Count(); ++index)
    {
        TrainedEnvironment& entry = environments.At(index);
        for (std::size_t agent = 0; agent < entry.acted.size(); ++agent)
        {
            ledger.AbandonEpisode(index * entry.acted.size() + agent);
            entry.acted[agent] = 0;
        }
    }
    environments.RestartEpisodes();
}

/**
 * @brief The files of a training run: its checkpoint, policy, journal, environment states,
 *        and the BEST of each suite with its generations.
 */
std::vector<fs::path> RunFiles(RunSetup const& setup)
{
    schema::Project const& project = setup.project;
    fs::path const checkpoints = project.Checkpoints();
    std::vector<fs::path> files{project.LatestCheckpoint(), project.TrainingPolicy(), project.Journal(),
        runtime::TrainingStateFolder(checkpoints), checkpoints / "generation.json"};
    auto const best = eval::BestRunFiles(checkpoints, setup.suites, project.TrainingPolicy());
    files.insert(files.end(), best.begin(), best.end());
    if (!project.externalCurriculumProgress.empty())
        files.push_back(project.root / project.externalCurriculumProgress);
    return files;
}

/**
 * @brief The former run of a project while a run that does not resume takes its place.
 * @details Such a run starts from nothing of an earlier one: Archive() moves the former
 * run's files to checkpoints/archive/run-..., never overwriting them. It is the point of no
 * return of a fresh start, so Train reaches it only after everything that can refuse the
 * new run has been checked. Until Keep(), leaving the scope (the new run could not open its
 * first file) puts the former run back: a run that did not start leaves the project as it
 * found it.
 */
class FormerRunArchive final
{
public:
    explicit FormerRunArchive(RunSetup const& setup)
        : checkpoints_(setup.project.Checkpoints()), files_(RunFiles(setup))
    {
    }
    FormerRunArchive(FormerRunArchive const&) = delete;
    FormerRunArchive& operator=(FormerRunArchive const&) = delete;

    ~FormerRunArchive()
    {
        if (!folder_) return;
        try
        {
            runtime::RestoreArchivedRun(checkpoints_, *folder_, files_);
            std::cerr << "The new run did not start: the former run is back in place.\n";
        }
        catch (std::exception const& error)
        {
            std::cerr << error.what() << '\n';
        }
    }

    /** @brief Archives the former run, if there is one; a move that fails is undone by ArchiveRun. */
    void Archive()
    {
        folder_ = runtime::ArchiveRun(checkpoints_, files_);
        if (folder_) std::cout << "The former run is archived in " << folder_->string() << ".\n";
    }

    /** @brief The new run has started: the former one stays in its archive. */
    void Keep() noexcept { folder_.reset(); }

private:
    fs::path checkpoints_;
    std::vector<fs::path> files_;
    /** @brief Where the former run was moved; empty before Archive, after Keep and without a former run. */
    std::optional<fs::path> folder_;
};

/**
 * @brief Gives a resumed run's environments the states saved with its checkpoint.
 * @throws std::runtime_error when states were saved but none of the checkpoint's update.
 */
void RestoreResumedEnvironments(TrainingEnvironments& environments, fs::path const& checkpoints,
    std::uint64_t updates)
{
    std::vector<runtime::SavedTrainingState> const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty())
    {
        // A checkpoint of an earlier ppokit-run: the environment keeps the state it read itself.
        std::cout << "No environment state saved with this checkpoint: the environment keeps its own.\n";
        return;
    }
    std::optional<std::string> const state = runtime::TrainingStateOfUpdate(saved, updates);
    if (!state)
    {
        throw std::runtime_error(runtime::TrainingStateFolder(checkpoints).string()
            + " has no environment state of update " + std::to_string(updates)
            + ", the update of the checkpoint: the checkpoint and the states are of different runs");
    }
    environments.RestoreTrainingStates(DecodeTrainingState(*state));
}

/** @brief Stage both artifacts and publish them with the state of their update. */
void SaveRun(Trainee& trainee, schema::Project const& project, TrainingEnvironments const& environments,
    std::vector<double> const& weights, runtime::CurriculumEngine const* curriculum, PausedCurriculum const* paused)
{
    runtime::PublishGeneration(project, trainee.Updates(),
        EncodeTrainingState(environments.TrainingStates(), curriculum, paused), weights,
        [&](fs::path const& training, fs::path const& policy) { trainee.Save(training, policy); });
    if (curriculum != nullptr) WriteCurriculumStatus(project, *curriculum);
}

/**
 * @brief The curriculum progress a standard run must carry: the one of the resumed generation.
 * @param state State of the resumed generation.
 * @param update Update of that generation.
 * @return Nothing when the generation holds no curriculum progress.
 */
std::optional<PausedCurriculum> CurriculumToCarry(TrainingStateEnvelope const& state, std::uint64_t update)
{
    if (!state.curriculum) return std::nullopt;
    // Already paused: the pause started with the first standard run, not with this one.
    return PausedCurriculum{*state.curriculum, state.curriculumPausedSince.value_or(update)};
}

/**
 * @brief Restores the curriculum progress of the resumed generation.
 * @param curriculum Engine of the plan that runs now.
 * @param state State of the resumed generation.
 * @param startUpdate Update the training resumes from.
 * @return False when the generation holds no progress that applies to this plan: the caller
 *         then starts the plan as for a first run.
 * @throws std::invalid_argument when an in-flight state belongs to another plan (a changed
 *         plan is refused on resume).
 */
bool RestoreCurriculumProgress(runtime::CurriculumEngine& curriculum, TrainingStateEnvelope const& state,
    std::uint64_t startUpdate)
{
    if (!state.curriculum) return false;
    if (!state.curriculumPausedSince)
    {
        curriculum.RestoreJson(*state.curriculum);
        return true;
    }
    // The curriculum was switched off for a while. Its plan may have been edited meanwhile:
    // the saved progress then describes stages that no longer exist as they were.
    try
    {
        curriculum.RestoreJson(*state.curriculum);
    }
    catch (std::invalid_argument const& error)
    {
        std::cout << "The curriculum changed while it was switched off (" << error.what()
                  << "): its saved progress no longer applies, it starts again.\n";
        return false;
    }
    if (startUpdate < *state.curriculumPausedSince)
        throw std::runtime_error("published curriculum pause is later than the resumed update");
    std::uint64_t const without = startUpdate - *state.curriculumPausedSince;
    curriculum.SkipUpdates(without);
    std::cout << "Curriculum switched on again: it continues at stage '" << curriculum.StageName() << "' ("
              << without << " updates were trained without it).\n";
    return true;
}

/** @brief Apply CI/client selections to configuration before the common engine owns it. */
runtime::OrchestrationPlan SelectedCurriculumPlan(runtime::OrchestrationPlan plan, Options const& options)
{
    if (!options.curriculumLastStage.empty())
    {
        auto const last = std::find_if(plan.stages.begin(), plan.stages.end(), [&](auto const& stage) {
            return stage.name == options.curriculumLastStage;
        });
        if (last == plan.stages.end())
            throw UsageError("unknown --curriculum-last-stage '" + options.curriculumLastStage + "'");
        plan.stages.erase(last + 1, plan.stages.end());
    }
    for (runtime::OrchestrationStage& stage : plan.stages)
    {
        if (options.curriculumThreshold && stage.promotion.source == runtime::PromotionSource::Evaluation)
            stage.promotion.threshold = *options.curriculumThreshold;
        if (options.curriculumHostileZones || !options.curriculumObjectiveLayout.empty())
        {
            nlohmann::json payload = nlohmann::json::parse(stage.payload);
            if (options.curriculumHostileZones) payload["hostileZones"] = *options.curriculumHostileZones;
            if (!options.curriculumObjectiveLayout.empty())
                payload["objectiveLayout"] = options.curriculumObjectiveLayout;
            stage.payload = payload.dump();
        }
    }
    return plan;
}

/**
 * @brief Refuses a run whose learner does not collect from the environments training.json asks for.
 * @details The PPOKit graph networks read "environments" themselves; a native network library
 * follows a single environment.
 */
void RequireEnvironments(RunSetup const& setup, Trainee const& trainee)
{
    if (trainee.Environments() == setup.environments)
    {
        return;
    }
    throw std::runtime_error(setup.project.Training().filename().string() + " asks for "
        + std::to_string(setup.environments) + " environments (\"environments\"), but the network library "
        + setup.network->Path().filename().string() + " collects from " + std::to_string(trainee.Environments())
        + ": only the PPOKit graph networks collect from several environments; set \"environments\" to 1");
}

/**
 * @brief Threads that step the environments of a training run.
 * @details Environments that may share state (a library that does not declare parallel
 * instances) take turns on the main thread, whatever --threads says.
 */
std::size_t CollectionThreads(RunSetup const& setup, Options const& options)
{
    if (setup.environment->Info().parallelInstances == 0)
    {
        return 1;
    }
    return runtime::CollectionThreads(options.threads.value_or(0), setup.environments);
}

/** @brief Says how a run of several environments collects; a run of one prints what it always did. */
void AnnounceCollection(RunSetup const& setup, TrainingEnvironments const& environments)
{
    if (environments.Count() == 1)
    {
        return;
    }
    std::cout << "Collecting from " << environments.Count() << " environments on " << environments.Threads()
              << (environments.Threads() == 1 ? " thread." : " threads.");
    if (environments.ThreadsConsidered() != 0)
    {
        std::cout << " The first steps tell whether " << environments.ThreadsConsidered() << " threads would pay.";
    }
    if (setup.environment->Info().parallelInstances == 0)
    {
        std::cout << " The environment library " << setup.environment->Path().filename().string()
                  << " does not declare parallel instances: its environments step one after the other.";
    }
    std::cout << std::endl;
}

/**
 * @brief Follows the Studio's choice of the environment the observers watch, between two steps.
 * @details The observers are created again when the choice changes: their frames start over,
 * which a view reads as a new run (its trails are cleared) and not as a jump of the world it
 * was showing. Observers only watch, so the training is the same whichever environment they
 * follow. Should the new observers fail to start, the former ones go on with the new environment.
 * @param observed The environment watched; updated to the requested one.
 */
void WatchRequestedEnvironment(ipc::Worker& control, RunSetup const& setup, std::size_t environments,
    std::size_t& observed, std::unique_ptr<runtime::ObserverSet>& observers)
{
    std::size_t const requested = control.ObservedEnvironment();
    // A request read before the environments existed was not checked against their number.
    if (requested == observed || requested >= environments)
    {
        return;
    }
    observed = requested;
    try
    {
        auto restarted = std::make_unique<runtime::ObserverSet>(setup.task, setup.graphs.observers,
            setup.environment->Info().agentCapacity, setup.settings.seed);
        observers = std::move(restarted);
    }
    catch (std::exception const& error)
    {
        std::cerr << "The observers could not restart (" << error.what() << "): they go on with environment "
                  << requested << "." << std::endl;
    }
    std::cout << "The observers now watch environment " << requested << "." << std::endl;
}

/**
 * @brief Gives the curriculum the episode an environment just ended, for a promotion on
 *        training episodes: whether the stage's flag metric measured it, and with what result.
 * @throws std::runtime_error when the criterion's metric is not a flag of task.json.
 */
runtime::CurriculumDecision RecordCurriculumEpisode(RunSetup const& setup, runtime::CurriculumEngine& curriculum,
    environment::Environment& environment)
{
    std::vector<double> metrics(setup.task.metrics.size());
    if (!metrics.empty()) environment.EpisodeMetrics(metrics.data());
    std::string metric = curriculum.Criterion().metric;
    if (metric.size() > 5 && metric.compare(metric.size() - 5, 5, ".rate") == 0)
        metric.resize(metric.size() - 5);
    auto const found = std::find_if(setup.task.metrics.begin(), setup.task.metrics.end(),
        [&](schema::EpisodeMetric const& candidate) { return candidate.name == metric; });
    if (found == setup.task.metrics.end())
        throw std::runtime_error("curriculum episode metric '" + metric + "' is absent from task.json");
    if (found->kind != schema::MetricKind::Flag)
        throw std::runtime_error("curriculum episode metric '" + metric + "' must be a task flag");
    std::size_t const index = static_cast<std::size_t>(found - setup.task.metrics.begin());
    bool const eligible = std::isfinite(metrics[index]);
    return curriculum.RecordEpisode(eligible, eligible && metrics[index] >= 0.5);
}

int Train(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    schema::Project const& project = setup.project;
    runtime::WriterLock const writer({project.Checkpoints() / "generation.json", project.LatestCheckpoint(), project.TrainingPolicy(),
        project.Journal()});
    fs::path const checkpoints = project.Checkpoints();
    fs::path const journalPath = project.Journal();
    fs::create_directories(checkpoints);
    runtime::RecoverPublication(project);
    bool const haveCheckpoint = fs::is_regular_file(project.LatestCheckpoint());
    if (options.requireResume && !haveCheckpoint)
        throw std::runtime_error("--resume requires the training checkpoint at " + project.LatestCheckpoint().string());
    bool const autoResume = !setup.profile || setup.profile->resumeIfAvailable != 0;
    bool const resume = haveCheckpoint && !options.fresh && (options.requireResume || autoResume);
    // A manifest commits this project to a complete generation. Losing the learner must never
    // turn a requested/default continuation into an implicit fresh run.
    if (!haveCheckpoint && !options.fresh && fs::exists(checkpoints / "generation.json"))
        throw std::runtime_error("published training checkpoint is missing: " + project.LatestCheckpoint().string());
    // From here to the journal nothing of a former run is moved or written: a run that is
    // refused (learner, curriculum, options, environment, observers) leaves the project as it is.
    std::unique_ptr<Trainee> const trainee = CreateTrainee(setup.network, project.root);
    RequireEnvironments(setup, *trainee);
    std::optional<runtime::PublishedGeneration> generation;
    if (resume)
    {
        generation = runtime::VerifyPublication(project);
        trainee->Load(project.LatestCheckpoint());
        if (generation && generation->update != trainee->Updates())
            throw std::runtime_error("learner update differs from publication");
        std::cout << "Resuming from " << project.LatestCheckpoint().string() << " at update " << trainee->Updates()
                  << ".\n";
    }
    auto const startUpdate = trainee->Updates();
    fs::path curriculumFile = options.curriculum;
    if (!curriculumFile.empty() && curriculumFile.is_relative()) curriculumFile = project.root / curriculumFile;
    if (!options.noCurriculum && curriculumFile.empty() && project.RunsCommonCurriculum())
        curriculumFile = project.root / project.externalCurriculum;
    // No curriculum runs. Whatever switched it off (project.json, --no-curriculum, a run
    // without the --curriculum FILE of the former ones), a resumed generation's progress is
    // carried unchanged; only a run that does not resume (--fresh) forgets it.
    std::optional<PausedCurriculum> pausedCurriculum;
    if (curriculumFile.empty())
    {
        if (generation) pausedCurriculum = CurriculumToCarry(DecodeTrainingState(generation->state), generation->update);
        if (!project.externalCurriculum.empty())
            std::cout << "Curriculum switched off "
                      << (options.noCurriculum ? "by --no-curriculum" : "in " + project.Manifest().filename().string())
                      << ": standard training (its stages are kept).\n";
        else if (pausedCurriculum)
            std::cout << "No curriculum runs: standard training.\n";
        if (pausedCurriculum)
            std::cout << "Its progress up to update " << pausedCurriculum->since
                      << " is kept for when it is switched on again.\n";
    }
    std::optional<runtime::CurriculumEngine> curriculum;
    if (!curriculumFile.empty())
    {
        curriculum.emplace(SelectedCurriculumPlan(runtime::LoadOrchestrationPlan(curriculumFile), options));
        if (generation)
        {
            TrainingStateEnvelope const state = DecodeTrainingState(generation->state);
            if (RestoreCurriculumProgress(*curriculum, state, startUpdate))
            {
                if (!options.curriculumStage.empty() && curriculum->StageName() != options.curriculumStage)
                    throw UsageError("--curriculum-stage '" + options.curriculumStage
                        + "' differs from resumed stage '" + curriculum->StageName() + "'");
            }
            else
            {
                std::size_t const stage = options.curriculumStage.empty() ? 0
                    : curriculum->StageIndex(options.curriculumStage).value_or(curriculum->Stages());
                if (stage == curriculum->Stages())
                    throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
                curriculum->Restore(stage, 0, 0, startUpdate, startUpdate);
            }
        }
        else if (resume)
        {
            // Historical checkpoints predate the common state envelope. They are a baseline,
            // not an in-flight common curriculum: attach the plan at its first stage now.
            std::size_t const stage = options.curriculumStage.empty() ? 0
                : curriculum->StageIndex(options.curriculumStage).value_or(curriculum->Stages());
            if (stage == curriculum->Stages())
                throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
            curriculum->Restore(stage, 0, 0, startUpdate, startUpdate);
        }
        else if (!options.curriculumStage.empty())
        {
            auto const stage = curriculum->StageIndex(options.curriculumStage);
            if (!stage) throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
            curriculum->Restore(*stage, 0, 0, startUpdate, startUpdate);
        }
    }
    if (options.untilCurriculum && !curriculum)
        throw UsageError("--until-curriculum requires a curriculum that is declared and switched on, or --curriculum FILE");
    auto absoluteLimit = options.untilUpdate;
    if (!options.untilCurriculum && !absoluteLimit && !options.updates && setup.profile)
        absoluteLimit = setup.profile->maxUpdates;
    constexpr std::uint64_t defaultAdditionalUpdates = 100;
    constexpr std::uint64_t defaultSaveInterval = 10;
    std::uint64_t const additional = options.updates.value_or(defaultAdditionalUpdates);
    if (!absoluteLimit && additional > std::numeric_limits<std::uint64_t>::max() - startUpdate)
        throw UsageError("requested training update would overflow");
    std::uint64_t const target = options.untilCurriculum ? std::numeric_limits<std::uint64_t>::max()
        : (absoluteLimit ? *absoluteLimit : startUpdate + additional);
    std::uint64_t const saveEvery = options.saveEvery.value_or(setup.profile ? setup.profile->checkpointEvery : defaultSaveInterval);
    std::uint64_t environmentSeed = setup.settings.seed + 1;
    if (setup.profile)
    {
        if (setup.profile->randomizeTrainingSeed != 0) environmentSeed = std::random_device{}();
        else if (startUpdate == 0) environmentSeed = setup.profile->trainingSeed;
        else environmentSeed = setup.environment->RunProfile(project.root, startUpdate).trainingSeed;
    }
    // "auto" (nothing, or 0) leaves the choice to the run: it takes the threads only if they pay.
    TrainingEnvironments environments(setup, environmentSeed, setup.environments,
        CollectionThreads(setup, options), options.threads.value_or(0) == 0);
    environments.SetLearning(true);
    if (generation) environments.RestoreTrainingStates(DecodeTrainingState(generation->state));
    else if (resume) RestoreResumedEnvironments(environments, checkpoints, startUpdate);
    else
    {
        // A fresh run: what the environments may have read of an earlier one (a curriculum) goes.
        // The former run is still in place here (it is archived below): the empty state is
        // what makes an environment forget it, as the environment ABI says.
        environments.ForgetTrainingStates();
    }
    if (curriculum)
        environments.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
    std::uint64_t updates = trainee->Updates();
    std::size_t const initialCurriculumStage = curriculum ? curriculum->Stage() : 0;
    std::size_t const channels = setup.task.rewards.size();
    // The reward weights are those of task.json, for a run that starts and for one that
    // resumes alike. The ones recorded with the resumed checkpoint are compared, never applied.
    auto const weights = ApplyTaskWeights(environments, setup.task);
    std::vector<double> recordedWeights;
    if (resume) recordedWeights = WeightsRecordedAtResume(generation, journalPath, updates, channels);

    runtime::RunHeader header;
    header.task = setup.task.name;
    for (std::size_t channel = 0; channel < channels; ++channel)
    {
        header.channels.push_back(
            {setup.task.rewards[channel].name, setup.task.rewards[channel].label, weights[channel]});
    }
    header.settings = trainee->SettingsValues(setup.settings);
    header.settings.emplace_back("environment_seed", static_cast<double>(environmentSeed));
    header.settings.emplace_back("checkpoint_every", static_cast<double>(saveEvery));
    // A run of one environment keeps the journal it always wrote.
    if (environments.Count() > 1)
        header.settings.emplace_back("environments", static_cast<double>(environments.Count()));
    std::size_t const agents = setup.environment->Info().agentCapacity;
    runtime::RewardLedger ledger(weights, agents * environments.Count());
    auto observers = std::make_unique<runtime::ObserverSet>(setup.task, setup.graphs.observers, agents,
        setup.settings.seed);
    // The environment the observers watch: the first, until the Studio chooses another.
    std::size_t observed = 0;
    if (control) control->SetObservableEnvironments(static_cast<std::uint32_t>(environments.Count()));
    // Everything that can refuse the run has accepted it: a run that does not resume now takes
    // the place of the former one, which is put back if the journal cannot be opened.
    FormerRunArchive formerRun(setup);
    if (!resume) formerRun.Archive();
    runtime::RunLogWriter journal = resume ? runtime::RunLogWriter::Resume(journalPath, header, updates, &ledger)
                                           : runtime::RunLogWriter(journalPath, header);
    formerRun.Keep();

    // JSBSim resumes at a new episode. An environment's reset waits until a transition actually
    // needs it (TrainedEnvironment::needsReset), so a boundary checkpoint retains the stream
    // for the next start.
    std::optional<std::uint64_t> published;
    if (resume) published = startUpdate;
    auto const start = std::chrono::steady_clock::now();
    auto curriculumStageStarted = start;
    std::cout << "Training environment seed " << environmentSeed << ", checkpoint every " << saveEvery
              << ", budget " << (absoluteLimit ? "absolute" : "additional") << ".\n";
    AnnounceCollection(setup, environments);
    AnnounceTrainingWeights(setup.task, weights, recordedWeights);
    if (curriculum)
        std::cout << "Curriculum stage " << curriculum->Stage() + 1 << "/" << curriculum->Stages()
                  << " '" << curriculum->StageName() << "'.\n";
    if (options.untilCurriculum) std::cout << "Training '" << setup.task.name << "' until the curriculum completes.\n";
    else std::cout << "Training '" << setup.task.name << "' up to update " << target << ".\n";
    while (updates < target && (!curriculum || !curriculum->Completed()))
    {
        if (control && !control->Continue())
        {
            // No transition has been collected for the next update.
            if (published != updates)
            {
                control->Saving();
                SaveRun(*trainee, project, environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
                    pausedCurriculum ? &*pausedCurriculum : nullptr);
            }
            std::cout << "Stopped on request at update " << updates << "." << std::endl;
            return 0;
        }
        while (!trainee->Ready())
        {
            // One step of every environment: the learner decides for all of them, they step
            // (on the collection threads), then everything shared reads them in their order.
            if (control && environments.Count() > 1)
                WatchRequestedEnvironment(*control, setup, environments.Count(), observed, observers);
            environments.ResetEnded();
            trainee->Decide(environments);
            // Without observers nobody watches: every environment then prepares its next step itself.
            environments.Step(*observers, observers->Size() != 0 ? observed : environments.Count());
            trainee->Record(environments);
            for (std::size_t index = 0; index < environments.Count(); ++index)
            {
                TrainedEnvironment& entry = environments.At(index);
                RecordStep(ledger, entry, index * agents);
                if (entry.needsReset && curriculum
                    && curriculum->Criterion().source == runtime::PromotionSource::Episode
                    && environments.CountsForStage(entry))
                {
                    runtime::CurriculumDecision const decision =
                        RecordCurriculumEpisode(setup, *curriculum, entry.environment);
                    if (decision.changed)
                    {
                        environments.ChangeStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                        curriculumStageStarted = std::chrono::steady_clock::now();
                        std::cout << "curriculum: " << decision.reason << std::endl;
                    }
                }
                // A stage decided while this episode was running applies now that it has ended.
                if (curriculum)
                    environments.ApplyPendingStage(entry, curriculum->ActiveStageName(), curriculum->StagePayload());
                if (!entry.needsReset) entry.signals.Advance();
            }
            // Stop is latched. Publish only after all collected transitions have been optimized.
            if (control) (void)control->Continue();
        }
        PpokitUpdateStatistics const statistics = trainee->Update();
        updates = statistics.updates;
        // Before the save of this update: the common engine owns promotion and rehearsal.
        bool curriculumEnded = false;
        if (curriculum)
        {
            std::size_t const active = curriculum->ActiveStage();
            runtime::CurriculumDecision const decision = curriculum->RecordUpdate(updates);
            curriculumEnded = decision.completed;
            if (decision.changed || curriculum->ActiveStage() != active)
            {
                environments.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                AbandonEpisodes(*trainee, ledger, environments);
                if (decision.changed) curriculumStageStarted = std::chrono::steady_clock::now();
                std::cout << "curriculum: " << decision.reason << " Active stage '"
                          << curriculum->ActiveStageName() << "'." << std::endl;
            }
        }
        double const elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        runtime::RewardSummary const rewards = ledger.Summarize();
        journal.WriteUpdate({updates, elapsed, trainee->UpdateMetrics(statistics), rewards});
        for (runtime::ProbeRecord const& probes : trainee->UpdateProbes(updates))
        {
            journal.WriteProbes(probes);
        }
        if (control) (void)control->Continue();
        std::cout << "update " << updates << "/" << target << "  episodes " << rewards.episodes << "  mean return "
                  << rewards.episodeReturnMean << "  explained variance " << statistics.explainedVariance
                  << std::endl;
        bool const stop = control && control->Stopping();
        bool const globalOutOfTime = options.maxSeconds > 0.0 && elapsed >= options.maxSeconds;
        double const stageElapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - curriculumStageStarted).count();
        double const stageLimit = curriculum ? curriculum->MaximumSeconds() : 0.0;
        bool stageOutOfTime = stageLimit > 0.0 && stageElapsed >= stageLimit;
        bool outOfTime = globalOutOfTime || stageOutOfTime;
        bool const last = updates == target || outOfTime || curriculumEnded;
        bool const campaigns = !stop && AnyCampaignDue(setup.suites, updates, last);
        if (updates % saveEvery == 0 || last || stop || campaigns)
        {
            if (stop) control->Saving();
            SaveRun(*trainee, project, environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
                    pausedCurriculum ? &*pausedCurriculum : nullptr);
            published = updates;
        }
        if (stop || (control && control->Stopping()))
        {
            // Stop may have arrived after the save decision but before a due campaign.
            if (published != updates)
            {
                control->Saving();
                SaveRun(*trainee, project, environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
                    pausedCurriculum ? &*pausedCurriculum : nullptr);
            }
            std::cout << "Stopped on request at update " << updates << ", checkpoint saved." << std::endl;
            return 0;
        }
        CampaignOutcome campaignOutcome;
        if (campaigns)
        {
            std::size_t const stageBeforeCampaign = curriculum ? curriculum->Stage() : 0;
            campaignOutcome = RunDueCampaigns(setup, options, updates, last, environments, *observers, journal, control,
                curriculum ? &*curriculum : nullptr, pausedCurriculum ? &*pausedCurriculum : nullptr);
            if (campaignOutcome.trainingStageChanged)
            {
                // The promotion gave the training environments their new stage after this update's
                // rollout: as after a stage change at an update, the next step starts an episode.
                AbandonEpisodes(*trainee, ledger, environments);
            }
            if (curriculum && curriculum->Stage() != stageBeforeCampaign)
            {
                curriculumStageStarted = std::chrono::steady_clock::now();
                stageOutOfTime = false;
                outOfTime = globalOutOfTime;
            }
        }
        if (campaignOutcome.goalReached)
        {
            std::cout << "Suite '" << options.untilPassed << "' passed at update " << updates << ", checkpoint saved."
                      << std::endl;
            return 0;
        }
        if (outOfTime)
        {
            double const spentLimit = globalOutOfTime ? options.maxSeconds : stageLimit;
            std::cout << "Time budget of " << spentLimit << " s spent at update " << updates
                      << ", checkpoint saved." << std::endl;
            break;
        }
        if (curriculumEnded || campaignOutcome.curriculumEnded)
        {
            std::cout << "The curriculum ended the training at update " << updates
                      << ", checkpoint saved." << std::endl;
            break;
        }
        if (options.oneCurriculumStage && curriculum && curriculum->Stage() != initialCurriculumStage)
        {
            std::cout << "The selected curriculum stage passed at update " << updates << "." << std::endl;
            break;
        }
    }
    std::cout << "Done. " << project.LatestCheckpoint().string() << " resumes training, " << project.TrainingPolicy().string()
              << " is the policy.\n";
    if (!options.untilPassed.empty())
    {
        std::cout << "Suite '" << options.untilPassed << "' did not pass by update " << updates << ".\n";
        return NotPassedExitCode;
    }
    return 0;
}

/**
 * @brief The update a policy file was saved at, when it is a PPOKit artifact (a team's DLL
 *        may keep its own file format).
 */
std::optional<std::uint64_t> PolicyUpdate(fs::path const& policyFile)
{
    try
    {
        return artifacts::ReadArtifactHeader(policyFile).updates;
    }
    catch (std::exception const&)
    {
        return std::nullopt;
    }
}

/** @brief Policy generation and evaluation context resolved together. */
struct SelectedPolicy final
{
    fs::path file;
    std::optional<std::uint64_t> update;
    std::optional<std::string> state;
    std::string source;
    std::string digest;
    std::string role;
    schema::PolicyReference const* reference = nullptr;
    /** @brief Reward weights recorded with the model, if any: compared with task.json's, never applied. */
    std::vector<double> recordedWeights;
};

/** @brief Recognize a published file even when the selected path is a symlink or a hard link. */
bool RefersToPublishedFile(fs::path const& selected, fs::path const& published)
{
    return fs::is_regular_file(published) && fs::equivalent(selected, published);
}

/** @brief Resolve checkpoints written before generation manifests from their update-indexed sidecars. */
void ReadLegacyPolicyContext(SelectedPolicy& policy, fs::path const& checkpoints, bool hasExplicitState)
{
    auto const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty()) return;
    if (policy.update) policy.state = runtime::TrainingStateOfUpdate(saved, *policy.update);
    else if (saved.size() == 1) policy.state = saved.front().state;
    if (!policy.state && !hasExplicitState)
        throw std::runtime_error("no matching environment state for the current policy");
    policy.source = "checkpoint";
}

/** @brief Bind a packaged actor to its immutable provenance before opening the native network. */
void SelectReference(SelectedPolicy& policy, schema::PolicyReference const& reference)
{
    if (!fs::is_regular_file(reference.file) || artifacts::Sha256OfFile(reference.file) != reference.sha256)
        throw std::runtime_error(reference.role + " policy missing or SHA-256 mismatch: " + reference.file.string());
    if (auto const header = PolicyUpdate(reference.file); header && reference.artifactUpdate && header != reference.artifactUpdate)
        throw std::runtime_error(reference.role + " declared artifact update differs from policy header");
    policy.file = reference.file;
    policy.update = reference.sourceUpdate;
    policy.state = reference.environmentState;
    policy.source = "reference";
    policy.digest = reference.sha256;
    policy.role = reference.role;
    policy.reference = &reference;
}

schema::PolicyReference const* FindReference(RunSetup const& setup, std::string const& role)
{
    for (auto const& reference : setup.references)
        if (reference.role == role) return &reference;
    return nullptr;
}

/**
 * @brief Resolve a live promotion first. Only its own suite may use the packaged initial BEST.
 * @return False when the project has no BEST for `suite` (any suite when null); `result` is then untouched.
 * @throws std::runtime_error when a BEST exists but cannot be used.
 */
bool SelectBestIfAny(SelectedPolicy& result, RunSetup const& setup, Options const& options,
    eval::EvaluationSuite const* suite)
{
    auto const checkpoints = setup.project.Checkpoints();
    for (auto const& candidate : setup.suites)
    {
        if (suite && candidate.name != suite->name) continue;
        auto const best = eval::ReadBest(checkpoints, candidate.name);
        if (!best)
        {
            if (fs::exists(eval::BestManifest(checkpoints, candidate.name)))
                throw std::runtime_error("unusable BEST publication for " + candidate.name);
            continue;
        }
        result.file = best->policy;
        result.update = best->update;
        result.digest = best->sha256;
        result.state = best->environmentState;
        result.recordedWeights = best->rewardWeights;
        result.source = "best";
        result.role = "BEST";
        if (!result.state && options.evaluationState.empty())
            throw std::runtime_error("historical BEST has no saved context: specify --environment-state FILE");
        // A policy converted from an archive records update 0: it never knew its own update,
        // which only its manifest names. A recorded update must be the manifest's.
        auto const headerUpdate = PolicyUpdate(result.file);
        if (headerUpdate && *headerUpdate != 0 && headerUpdate != result.update)
            throw std::runtime_error("BEST update differs from the policy header");
        std::cout << "BEST of '" << best->report.suite << "': update " << best->update << ".\n";
        return true;
    }
    auto const reference = FindReference(setup, "HISTORICAL_BEST");
    if (reference && FindSuite(setup.suites, reference->suite) && (!suite || reference->suite == suite->name))
    {
        SelectReference(result, *reference);
        return true;
    }
    return false;
}

/**
 * @brief Whether the command plays the BEST when there is one and the latest policy otherwise.
 * @details Inference shows the best policy the project has; a project that was never
 *          promoted still plays what its training last saved. Any explicit selection
 *          (--best, --model, --policy) is taken as it is.
 */
bool PrefersBest(Options const& options) noexcept
{
    return options.command == "play" && !options.best && options.model.empty() && options.policy.empty();
}

SelectedPolicy ChoosePolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite)
{
    SelectedPolicy result;
    auto const checkpoints = setup.project.Checkpoints();
    if (options.best)
    {
        if (!SelectBestIfAny(result, setup, options, suite))
            throw std::runtime_error("no BEST policy yet in " + (checkpoints / "best").string());
    }
    else if (PrefersBest(options) && SelectBestIfAny(result, setup, options, suite))
    {
        // Selected above: the BEST of the project.
    }
    else if (!options.model.empty() && options.model != "LATEST")
    {
        auto const reference = FindReference(setup, options.model);
        if (!reference) throw UsageError("no policy role '" + options.model + "' declared in models.json");
        SelectReference(result, *reference);
    }
    else
    {
        result.file = setup.project.Policy();
        if (options.model == "LATEST") result.file = setup.project.TrainingPolicy();
        if (!options.policy.empty()) result.file = setup.project.root / options.policy;
        if (!fs::is_regular_file(result.file))
            throw std::runtime_error("no policy at " + result.file.string());
        result.update = PolicyUpdate(result.file);
        result.source = "project defaults";
        result.role = options.policy.empty() ? "PROJECT" : "CUSTOM";
        for (auto const& reference : setup.references)
            if (RefersToPublishedFile(result.file, reference.file))
            {
                SelectReference(result, reference);
                break;
            }
        // A training checkpoint also contains an actor that the graph backend can open for inference.
        bool const trainingFile = RefersToPublishedFile(result.file, setup.project.LatestCheckpoint());
        if (!result.reference && (trainingFile || RefersToPublishedFile(result.file, setup.project.TrainingPolicy())))
        {
            result.role = "LATEST";
            auto const generation = runtime::VerifyPublication(setup.project);
            if (generation)
            {
                if (result.update && result.update != generation->update)
                    throw std::runtime_error("policy update differs from publication");
                result.update = generation->update;
                result.digest = trainingFile ? generation->trainingDigest : generation->policyDigest;
                result.state = generation->state;
                result.source = "checkpoint";
                result.recordedWeights = generation->rewardWeights;
            }
            else
            {
                ReadLegacyPolicyContext(result, checkpoints, !options.evaluationState.empty());
            }
        }
    }
    if (!options.evaluationState.empty())
    {
        std::ifstream input(options.evaluationState);
        if (!input) throw std::runtime_error("cannot open evaluation context " + options.evaluationState.string());
        // Same wrapper as checkpoints/environment_state/<update>.json. The state itself is environment-specific.
        auto const override = nlohmann::json::parse(input);
        result.state = override.at("state").get<std::string>();
        result.source = "explicit";
    }
    if (result.digest.empty()) result.digest = artifacts::Sha256OfFile(result.file);
    if (artifacts::Sha256OfFile(result.file) != result.digest)
        throw std::runtime_error("resolved policy SHA-256 mismatch at " + result.file.string());
    std::cout << "Model " << result.role << "  " << fs::absolute(result.file).lexically_normal().string()
              << "\nSHA-256 " << result.digest << "  update "
              << (result.update ? std::to_string(*result.update) : "unknown") << "  contract " << setup.task.contract
              << "\nEnvironment " << setup.environment->Path().string() << "\nNetwork " << setup.network->Path().string() << std::endl;
    return result;
}

/** @brief Plays the policy: deterministic actions, observers called each step. */
int Play(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    eval::EvaluationSuite const* suite = FindSuite(setup.suites, options.suite);
    auto const selected = ChoosePolicy(setup, options, suite);
    auto const actor = OpenActor(setup, selected.file, selected.digest);
    std::cout << "Policy " << selected.digest << ", context " << selected.source << ".\n";
    auto const episodes = options.episodes.value_or(setup.profile ? setup.profile->inferenceEpisodes : 5U);
    auto const initialSeed = setup.profile ? setup.profile->inferenceSeed : setup.settings.seed + 7919;
    if (setup.profile && (episodes > std::numeric_limits<std::uint32_t>::max()
        || episodes - 1 > std::numeric_limits<std::uint32_t>::max() - initialSeed))
        throw UsageError("inference episode count or seed exceeds the native profile range");
    environment::Environment environment(setup.environment, setup.project.root, initialSeed);
    // Playing shows the policy: what only training moves (a curriculum) stays as it is, at
    // the last save of the training run.
    environment.SetLearning(false);
    if (selected.state)
    {
        environment.RestoreTrainingState(DecodeTrainingState(*selected.state).environment);
    }
    if (auto const stage = RequestedStage(setup, options))
    {
        environment.ApplyCurriculumStage(stage->name, stage->payload);
    }
    AnnounceWeightDifferences(setup.task, ApplyTaskWeights(environment, setup.task), selected.recordedWeights);
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    StepSignals signals(setup.environment->Info());
    double returnSum = 0.0;
    std::size_t played = 0;
    while (played < episodes)
    {
        CheckPlaying(control);
        if (setup.profile)
        {
            auto const index = static_cast<std::uint32_t>(played);
            environment.ResetInference(initialSeed + index, index, static_cast<std::uint32_t>(episodes),
                signals.current.data(), signals.currentAvailable.data(), signals.World());
        }
        else
        {
            signals.Reset(environment);
        }
        PlayedEpisode const episode =
            PlayEpisode(environment, *actor, signals, observers, Pace{options.realtime, options.stepSeconds}, control);
        returnSum += episode.episodeReturn;
        ++played;
        std::cout << "episode " << played << ": return " << episode.episodeReturn << ", " << episode.steps
                  << " steps, " << (episode.end == runtime::StepEnd::Terminated ? "terminated" : "truncated")
                  << std::endl;
    }
    std::cout << "mean return over " << played << " episodes: " << returnSum / static_cast<double>(played)
              << std::endl;
    for (std::size_t index = 0; index < observers.Size(); ++index)
    {
        if (!observers.Active(index))
        {
            std::cout << "observer '" << observers.Name(index) << "' stopped: " << observers.Error(index) << '\n';
        }
    }
    return 0;
}

/**
 * @brief Runs the suites (or the one of --suite) on the policy, prints each verdict and
 *        writes checkpoints/evaluation_<suite>.json.
 * @return 0 when every gate passed, NotPassedExitCode otherwise.
 */
/** @brief The replay of a suite's campaign: beside its report, with the extension .ppkr. */
fs::path ReplayPath(fs::path const& checkpoints, std::string const& suite)
{
    return eval::EvaluationReportPath(checkpoints, suite).replace_extension(".ppkr");
}

/**
 * @brief The recorder of a campaign's world frames when eval was asked for one (--replay):
 *        one port per world group of task.json, named as the group (ppokit/view/replay.hpp).
 * @throws UsageError when the task has no world section: there is nothing to record.
 */
std::unique_ptr<view::ReplayWriter> OpenReplay(RunSetup const& setup, Options const& options,
    eval::EvaluationSuite const& suite)
{
    if (!options.replay) return nullptr;
    if (!setup.task.world)
        throw UsageError("--replay records the world groups of task.json, and this task declares none (\"world\")");
    std::vector<view::ReplayGroup> groups;
    for (schema::ObservationGroup const& group : setup.task.world->groups)
        groups.push_back({group.name, static_cast<std::uint32_t>(group.Size()), group.offset});
    fs::path const file = ReplayPath(setup.project.Checkpoints(), suite.name);
    fs::create_directories(file.parent_path());
    return std::make_unique<view::ReplayWriter>(file, std::move(groups), setup.task.world->size,
        setup.environment->Info().agentCapacity);
}

int Evaluate(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.suites.empty())
    {
        throw std::runtime_error(setup.project.Evaluations().string()
            + " has no evaluation suite: create one (eval/<suite>.json) to evaluate the policy");
    }
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    std::optional<CurriculumEvaluationContext> const stage = RequestedStage(setup, options);
    bool passed = true;
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (!options.suite.empty() && suite.name != options.suite)
        {
            continue;
        }
        auto const selected = ChoosePolicy(setup, options, &suite);
        auto const& policyFile = selected.file;
        std::unique_ptr<Actor> const actor = OpenActor(setup, policyFile, selected.digest);
        nlohmann::json context = nlohmann::json::object();
        std::unique_ptr<view::ReplayWriter> const replay = OpenReplay(setup, options, suite);
        auto report = RunCampaign(setup, suite, *actor, observers, selected.state, control, &context,
            stage ? &*stage : nullptr, replay.get());
        if (context.contains("reward_weights"))
            AnnounceWeightDifferences(setup.task, context.at("reward_weights").get<std::vector<double>>(),
                selected.recordedWeights);
        if (replay)
            std::cout << "Replay of " << replay->Frames() << " frames: "
                      << ReplayPath(setup.project.Checkpoints(), suite.name).string() << '\n';
        report.policySha256 = selected.digest;
        PrintCampaign(report, selected.update, false);
        fs::path const file = eval::EvaluationReportPath(setup.project.Checkpoints(), suite.name);
        fs::create_directories(file.parent_path());
        auto result = nlohmann::json::parse(report.ToJson());
        result.update(context);
        result["evaluation_suite_sha256"] = artifacts::Sha256Hex(eval::SuiteToJson(suite));
        result["policy_role"] = selected.role;
        result["policy_file"] = fs::absolute(selected.file).lexically_normal().string();
        if (selected.reference)
            result["policy_origin"] = {{"commit", selected.reference->sourceCommit}, {"path", selected.reference->sourcePath},
                {"sha256", selected.reference->sourceSha256}};
        result["update"] = selected.update ? nlohmann::json(*selected.update) : nlohmann::json(nullptr);
        result["context_source"] = selected.source;
        result["environment_state"] = selected.state ? nlohmann::json(*selected.state) : nlohmann::json(nullptr);
        result["seeds"] = suite.seeds;
        result["environment_scope"] = suite.campaignEnvironment ? "campaign" : "seed";
        result["episodes_per_seed"] = suite.episodesPerSeed;
        result["task_contract"] = setup.task.contract;
        if (auto const settings = setup.project.SettingsFile())
            result["scenario_sha256"] = artifacts::Sha256OfFile(*settings);
        if (fs::is_regular_file(setup.project.Training()))
            result["training_sha256"] = artifacts::Sha256OfFile(setup.project.Training());
        runtime::WriterLock const reportLock({setup.project.Checkpoints() / ".evaluation" / suite.name / "report"});
        std::string const text = result.dump(2) + "\n";
        artifacts::WriteFileAtomically(
            file, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{}, "evaluation report");
        passed = passed && report.Passed();
    }
    if (passed)
    {
        return 0;
    }
    return NotPassedExitCode;
}

/**
 * @brief Makes a checkpoint of another environment this project's starting point, on
 *        purpose: copied under this project's contract, then loaded to check it fits.
 */
int Transfer(RunSetup const& setup, Options const& options)
{
    fs::path const source = options.from.is_absolute() ? options.from : fs::current_path() / options.from;
    artifacts::ArtifactHeader const header = artifacts::ReadArtifactHeader(source);
    bool const training = header.kind == artifacts::ArtifactKind::Training;
    fs::path const target = training ? setup.project.LatestCheckpoint() : setup.project.Policy();
    runtime::WriterLock const writer({target, setup.project.Checkpoints() / "generation.json"});
    if (fs::exists(target) || fs::exists(setup.project.Checkpoints() / ".publication-ready"))
        throw std::runtime_error("nothing is overwritten: transfer destination is already in use: " + target.string());
    std::string const& contract = setup.task.contract;
    artifacts::RetargetArtifact(source, target, contract);
    try
    {
        if (training)
        {
            CreateTrainee(setup.network, setup.project.root)->Load(target);
        }
        else
        {
            OpenActor(setup, target, artifacts::Sha256OfFile(target));
        }
    }
    catch (...)
    {
        std::error_code ignored;
        fs::remove(target, ignored);
        throw;
    }
    std::cout << "Transferred " << source.string() << " (" << artifacts::ArtifactKindName(header.kind) << ", update "
              << header.updates << ", environment '" << header.identity.contract << "') to " << target.string()
              << " for the environment '" << contract << "'.\n";
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    std::unique_ptr<ipc::Worker> control;
    try
    {
        Options options = ParseOptions(argc, argv);
        if (!options.controlEndpoint.empty())
            control = std::make_unique<ipc::Worker>(options.controlEndpoint, options.command == "train");
        RunSetup const setup = Prepare(options);
        if (options.command == "transfer") return Transfer(setup, options);
        int result = 0;
        try
        {
            if (options.command == "train") result = Train(setup, options, control.get());
            else if (options.command == "eval") result = Evaluate(setup, options, control.get());
            else result = Play(setup, options, control.get());
        }
        catch (RunStopped const&)
        {
            std::cout << "Stopped on request at a simulation step." << std::endl;
        }
        if (control) control->Finish();
        return result;
    }
    catch (UsageError const& error)
    {
        if (control) control->Fail(error.what());
        std::cerr << "ppokit-run: " << error.what() << "\n";
        PrintUsage(std::cerr);
        return 2;
    }
    catch (std::exception const& error)
    {
        if (control) control->Fail(error.what());
        std::cerr << "ppokit-run: " << error.what() << '\n';
        return 1;
    }
}
