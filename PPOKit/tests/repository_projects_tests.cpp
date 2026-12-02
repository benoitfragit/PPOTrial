/**
 * @file PPOKit/tests/repository_projects_tests.cpp
 * @brief The projects of the repository (Examples/<Name>/projects/) open, are complete, and describe the
 *        task and network their program is compiled with.
 * @details FlightControl3D and BluePatrol compile task.json and their network: a project copy
 * that drifts from them would show the user a network the program does not run. The T-6 and
 * the PC-7 run under ppokit-run: their libraries, their training.json (the PPO values of their
 * scenario), their validation suite, their Visualiseur and, for the T-6, its checkpoint are
 * checked; the PC-7 starts its training from scratch. BluePatrol trains and evaluates under
 * ppokit-run with the shared graph backend and separate historical checkpoint files; its suite is the
 * campaign of its training file. Every world group of a project reaches its Visualiseur.
 */
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace schema = ppokit::schema;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream text;
    text << stream.rdbuf();
    return text.str();
}

/** @brief Opens a project, checks it is complete and that its task and network load. */
schema::Project CheckOpens(std::filesystem::path const& folder)
{
    schema::Project const project = schema::LoadProject(folder);
    std::string const name = folder.filename().string();
    Check(schema::CheckProject(project).empty(), name + " is complete (no remark)");
    for (schema::ProjectCommand const command :
         {schema::ProjectCommand::Train, schema::ProjectCommand::Evaluate, schema::ProjectCommand::Inference})
    {
        Check(schema::CommandArguments(project, command).has_value(),
            name + " offers " + schema::CommandName(command));
    }
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    schema::LoadBlockGraph(project.Network(), task);
    return project;
}

/** @brief Whether the observers of network.json wire `source` to the port `port` of the watch. */
bool Wires(nlohmann::json const& observers, std::string const& source, std::string const& port)
{
    for (auto const& edge : observers.at("edges"))
    {
        std::string const& from = edge.at(0).get_ref<std::string const&>();
        if (observers.at("nodes").at(from).value("from", "") == source && edge.at(1) == "watch." + port)
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief network.json names `library` and its watch `watchType`, and every group of the task's
 *        world reaches the watch's port of the same name.
 */
void CheckVisualiser(schema::Project const& project, std::string const& library, std::string const& watchType)
{
    nlohmann::json const network = nlohmann::json::parse(ReadFile(project.Network()));
    Check(network.at("components") == nlohmann::json::array({library})
            && network.at("observers").at("nodes").at("watch").at("type") == "component:" + watchType,
        project.name + "/network.json wires its Visualiseur (" + watchType + ")");
    nlohmann::json const task = nlohmann::json::parse(ReadFile(project.Task()));
    nlohmann::json const& observers = network.at("observers");
    for (auto const& [group, declaration] : task.at("world").items())
    {
        static_cast<void>(declaration);
        Check(Wires(observers, "world." + group, group),
            project.name + "/network.json wires world." + group + " to the Visualiseur");
    }
}

/**
 * @brief A repository project versions two models, in checkpoints/latest and checkpoints/best:
 *        the LATEST is what a training resumes and overwrites, the BEST what a better
 *        evaluation replaces. No run of it is kept apart, and no other role is declared.
 * @param suite The suite that ranks the BEST.
 * @param versionsLatest False when the repository versions no LATEST yet (its first training
 *        starts from scratch).
 */
void CheckVersionedModels(schema::Project const& project, std::string const& suite, bool versionsLatest)
{
    Check(project.trainingPolicy.empty() && !std::filesystem::exists(project.root / "models.json"),
        project.name + " keeps no run apart from its versioned models and declares no other role");
    Check(project.LatestCheckpoint().parent_path().filename() == "latest"
            && project.Policy().parent_path() == project.LatestCheckpoint().parent_path(),
        project.name + " keeps its LATEST (training checkpoint and policy) in a latest folder");
    if (versionsLatest)
    {
        Check(std::filesystem::is_regular_file(project.LatestCheckpoint())
                && std::filesystem::is_regular_file(project.Policy()),
            project.name + " resumes its training from its versioned LATEST");
    }
    else
    {
        Check(!std::filesystem::exists(project.LatestCheckpoint()) && !std::filesystem::exists(project.Policy()),
            project.name + " versions no LATEST yet");
    }
    std::filesystem::path const best = project.Checkpoints() / "best";
    Check(std::filesystem::is_regular_file(best / (suite + ".json")) && std::filesystem::is_regular_file(best / "policy.ppokit"),
        project.name + " versions its BEST, ranked by the suite '" + suite + "'");
}

/**
 * @brief Check the BluePatrol project using the shared graph backend.
 */
void CheckBluePatrol(schema::Project const& project)
{
    Check(project.environmentLibrary == "blue_environment" && project.networkLibrary == "ppokit_graph_network"
            && project.networkEditable && project.SettingsFile(),
        "BluePatrol uses its editable shared graph and its environment settings");
    Check(project.Checkpoints() == project.root / "checkpoints/shared", "shared run state is isolated");
    Check(project.externalCurriculumProgress == "checkpoints/shared/curriculum-status.json",
        "the external curriculum publishes the common engine's Studio status file");
    Check(std::filesystem::is_regular_file(project.LatestCheckpoint()) && std::filesystem::is_regular_file(project.Policy())
            && project.LatestCheckpoint().filename() == "training.ppokit"
            && project.Policy().filename() == "policy.ppokit",
        "BluePatrol resumes from its training artifact and plays its policy artifact, as saved");
    nlohmann::json const settings = nlohmann::json::parse(ReadFile(project.root / "blue_patrol_training.json"));
    nlohmann::json const& training = settings.at("training");
    nlohmann::json const& evaluation = settings.at("evaluation");
    std::optional<schema::ProjectCommandLine> const& train = project.program.train;
    Check(project.program.executable == "ppokit-run" && train && train->executable.empty()
            && !train->arguments.empty() && train->arguments.front() == "train"
            && std::find(train->arguments.begin(), train->arguments.end(), "--until-curriculum")
                != train->arguments.end(),
        "BluePatrol continues from its converted checkpoint through the common curriculum");
    std::optional<schema::ProjectCommandLine> const& inference = project.program.inference;
    auto const argument = [&inference](std::string const& value) {
        return inference
            && std::find(inference->arguments.begin(), inference->arguments.end(), value) != inference->arguments.end();
    };
    Check(inference && inference->executable.empty() && !inference->arguments.empty()
            && inference->arguments.front() == "play" && !argument("--model") && !argument("--best")
            && !argument("--policy") && argument("--realtime"),
        "the BluePatrol inference plays its BEST (else its LATEST) with ppokit-run, at a watchable pace");
    CheckVersionedModels(project, "validation", true);
    Check(ReadFile(project.Checkpoints() / "best" / "training.ppokit") == ReadFile(project.LatestCheckpoint()),
        "the BluePatrol BEST keeps the training checkpoint of its update 5250: the LATEST");

    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    ppokit::eval::EvaluationSuite const suite =
        ppokit::eval::LoadEvaluationSuite(project.Evaluations() / "validation.json", task.metrics);
    Check(suite.seeds.size() == evaluation.at("episodes").get<std::size_t>()
            && suite.seeds.front() == evaluation.at("seed").get<std::uint32_t>() && suite.episodesPerSeed == 1
            && suite.everyUpdates == training.at("checkpointEvery").get<std::size_t>(),
        "the BluePatrol suite plays the cases of the training file's campaign, at its rhythm");
    Check(suite.gates.empty() && suite.best.size() == 1 && suite.best[0].metric == "score.mean" && suite.best[0].higher,
        "the BEST is the best campaign score, as PPO.exe promoted it");
}

/**
 * @brief curriculum.json of a FlightControl3D project: one stage per level of the scenario's
 *        start scale, in order, promoted on airborne stops; the last stage (the full task) is
 *        never left. The stages after the approach levels carry the names of the scenario's.
 */
void CheckFlightCurriculum(schema::Project const& project, nlohmann::json const& scenario,
    schema::TaskSchema const& task)
{
    Check(project.externalCurriculum == "curriculum.json" && project.curriculumEnabled
            && project.externalCurriculumProgress == "checkpoints/curriculum-status.json",
        project.name + " declares its curriculum file and where ppokit-run publishes its progress");
    nlohmann::json const& scale = scenario.at("training").at("startScale");
    Check(!scale.contains("promotionSuccessRate") && !scale.contains("windowEpisodes")
            && !scenario.at("training").contains("curriculum"),
        project.name + ": the scenario describes the starts of each level, not when training moves on");
    std::size_t const approachLevels = scale.at("levels").get<std::size_t>();
    ppokit::runtime::OrchestrationPlan const plan =
        ppokit::runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum);
    Check(plan.stages.size() == approachLevels + scale.at("stages").size(),
        project.name + "/curriculum.json has one stage per level of the scenario's start scale");
    auto const metric = std::find_if(task.metrics.begin(), task.metrics.end(),
        [](schema::EpisodeMetric const& candidate) { return candidate.name == "airborne_stopped"; });
    Check(metric != task.metrics.end() && metric->kind == schema::MetricKind::Flag,
        project.name + "/task.json declares the flag the curriculum promotes on");
    bool ordered = true;
    bool named = true;
    bool promoted = true;
    for (std::size_t level = 0; level < plan.stages.size(); ++level)
    {
        ppokit::runtime::OrchestrationStage const& stage = plan.stages[level];
        ordered = ordered && nlohmann::json::parse(stage.payload) == nlohmann::json{{"level", level}};
        if (level >= approachLevels)
        {
            named = named && stage.name == scale.at("stages").at(level - approachLevels).at("name");
        }
        bool const last = level + 1 == plan.stages.size();
        promoted = promoted && stage.promotion.source == ppokit::runtime::PromotionSource::Episode
            && stage.promotion.metric == "airborne_stopped" && stage.promotion.window == 30
            && stage.promotion.threshold == plan.stages.front().promotion.threshold && stage.autoAdvance == !last;
    }
    Check(ordered, project.name + "/curriculum.json: stage n sets level n of the start scale");
    Check(named, project.name + "/curriculum.json: a stage of the scenario keeps its name");
    Check(promoted, project.name + "/curriculum.json: every stage is promoted on a window of 30 airborne "
        "episodes at one threshold, and the last stage is never left");
}

/**
 * @brief The versioned T-6 generation: its manifest names the versioned LATEST, and its
 *        curriculum progress resumes on the project's curriculum at the last stage.
 */
void CheckFlightT6Generation(schema::Project const& project)
{
    std::optional<ppokit::runtime::PublishedGeneration> generation;
    std::string refusal;
    try
    {
        generation = ppokit::runtime::VerifyPublication(project);
    }
    catch (std::exception const& error)
    {
        refusal = error.what();
    }
    Check(generation && generation->update == 870, "T6 versions the generation of its LATEST (" + refusal + ")");
    if (!generation)
    {
        return;
    }
    nlohmann::json const state = nlohmann::json::parse(generation->state);
    ppokit::runtime::CurriculumEngine curriculum(
        ppokit::runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum));
    std::string resumed;
    try
    {
        curriculum.RestoreJson(state.at("curriculum").get<std::string>());
    }
    catch (std::exception const& error)
    {
        resumed = error.what();
    }
    Check(resumed.empty() && curriculum.AtFinalStage() && !curriculum.Completed(),
        "the T6 generation resumes curriculum.json at its last stage, the full task (" + resumed + ")");
    nlohmann::json const environment = nlohmann::json::parse(state.at("environment").get<std::string>());
    Check(environment.at("level") == curriculum.Stages() - 1, "the T6 environment state is at the level of that stage");
}

/**
 * @brief A FlightControl3D project under ppokit-run: the FlightControl3D task (plus the world
 *        the Visualiseur reads), the PPO values of its scenario in training.json, the
 *        validation of its scenario as an evaluation suite, its curriculum over the start
 *        scale of the scenario, and an inference that flies at the desktop pace until the
 *        Studio stops it.
 */
schema::Project CheckFlightProject(std::filesystem::path const& flight, char const* name)
{
    std::filesystem::path const folder = flight / "projects" / name;
#if defined(PPOKIT_FLIGHT_LIBRARIES)
    // The network.json names flight_visualiser: it opens only where FlightControl3D is built.
    schema::Project const project = CheckOpens(folder);
#else
    schema::Project const project = schema::LoadProject(folder);
#endif
    Check(project.environmentLibrary == "flight_environment" && project.networkLibrary == "ppokit_graph_network"
            && project.program.executable == "ppokit-run" && project.environmentRunProfile,
        project.name + " runs under ppokit-run with the FlightControl3D environment and network DLLs");
    nlohmann::json task = nlohmann::json::parse(ReadFile(project.Task()));
    Check(task.contains("world"), project.name + "/task.json has the world of the Visualiseur");
    task.erase("world");
    // The aircraft and contract of the scenario: the T-6 and the PC-7 keep their checkpoints apart.
    nlohmann::json const scenario = nlohmann::json::parse(ReadFile(folder / "scenario.json"));
    Check(task.value("contract", std::string()) == scenario.at("aircraft").get<std::string>() + "@8-centreline1200",
        project.name + "/task.json names the scenario's aircraft and contract");
    task.erase("contract");
    Check(task == nlohmann::json::parse(ReadFile(flight / "task.json")),
        project.name + "/task.json is the FlightControl3D task, plus its world and contract");
    schema::TaskSchema const parsed = schema::LoadTaskSchema(project.Task());
    CheckVisualiser(project, "flight_visualiser", "flight_watch@3");
    CheckFlightCurriculum(project, scenario, parsed);
    nlohmann::json const ppo = nlohmann::json::parse(ReadFile(project.Training())).at("ppo");
    nlohmann::json const& training = scenario.at("training");
    std::pair<char const*, char const*> const same[] = {{"gamma", "gamma"}, {"lambda", "lambda"},
        {"rollout_steps", "rolloutSteps"}, {"minibatch", "minibatch"}, {"epochs", "epochs"},
        {"actor_learning_rate", "actorRate"}, {"critic_learning_rate", "criticRate"}, {"clip", "clip"},
        {"target_kl", "targetKl"}, {"entropy_coefficient", "entropy"}, {"seed", "seed"}};
    for (auto const& [ours, theirs] : same)
    {
        Check(ppo.at(ours) == training.at(theirs), project.name + " training.json " + ours + " is the scenario's");
    }

    // The validation: episodes, seeds, success threshold and rhythm of the scenario.
    nlohmann::json const& evaluation = scenario.at("evaluation");
    ppokit::eval::EvaluationSuite const suite =
        ppokit::eval::LoadEvaluationSuite(project.Evaluations() / "validation.json", parsed.metrics);
    auto const first = evaluation.at("seed").get<std::uint32_t>();
    Check(suite.seeds.size() == evaluation.at("episodes").get<std::size_t>() && suite.seeds.front() == first
            && suite.episodesPerSeed == 1 && suite.everyUpdates == evaluation.at("everyUpdates").get<std::size_t>(),
        project.name + " validation suite plays the scenario's validation episodes and seeds, at its rhythm");
    Check(suite.campaignEnvironment, project.name + ": the validation uses the historical simulator lifetime");
    Check(suite.gates.size() == 1 && suite.gates[0].metric == "stopped.rate"
            && suite.gates[0].threshold == evaluation.at("minimumSuccessRate").get<double>(),
        project.name + ": a campaign passes at the scenario's minimum success rate");
    Check(suite.goal.size() == 1 && suite.goal[0].metric == "difficulty.mean" && suite.goal[0].threshold == 1.0,
        project.name + ": the training is finished on the full task only");
    Check(suite.best.size() == 3 && suite.best[0].metric == "difficulty.mean" && suite.best[2].metric == "stop_m.mean"
            && !suite.best[2].higher,
        project.name + ": the BEST ranks by difficulty, stop rate, then shorter stops");

    // The desktop waited 2 ms after each action, which advances 0.1 s of simulated flight.
    nlohmann::json const& mission = scenario.at("mission");
    double const stepSeconds = mission.at("physicsDt").get<double>() * mission.at("actionSubsteps").get<double>();
    std::optional<schema::ProjectCommandLine> const& inference = project.program.inference;
    // No policy selection: inference plays the BEST of the project, else its LATEST.
    std::vector<std::string> const desktopPace = {"play", "--project", "{project}", "--realtime",
        "--step-seconds", "0.002"};
    Check(inference && inference->executable.empty() && inference->arguments == desktopPace
            && std::abs(stepSeconds - 0.1) < 1e-12,
        project.name + " inference uses the historical desktop delay per action");
    return project;
}

/**
 * @brief The T-6 run continues from update 870 (1.2 km interception): its versioned LATEST is a
 *        published generation at the last stage of its curriculum.
 */
void CheckFlightT6(std::filesystem::path const& flight)
{
    schema::Project const project = CheckFlightProject(flight, "T6");
    // The versioned LATEST is what a training resumes and overwrites.
    Check(project.LatestCheckpoint() == project.root / "checkpoints" / "latest" / "training.ppokit"
            && project.Checkpoints() == project.root / "checkpoints",
        "T6 trains from and into its versioned checkpoints/latest");
    ppokit::artifacts::ArtifactHeader const header = ppokit::artifacts::ReadArtifactHeader(project.LatestCheckpoint());
#if defined(PPOKIT_FLIGHT_LIBRARIES)
    schema::TaskSchema const parsed = schema::LoadTaskSchema(project.Task());
    schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project.Network(), parsed);
    bool resumable = true;
    try
    {
        ppokit::artifacts::RequireCompatible(
            header.identity, schema::ArtifactIdentityOf(parsed, graphs), project.LatestCheckpoint().string());
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        resumable = false;
    }
    Check(resumable, "the T6 checkpoint resumes with these networks");
#endif
    Check(header.updates == 870 && std::filesystem::is_regular_file(project.Policy()),
        "T6 continues its run at update 870");
    CheckFlightT6Generation(project);
    CheckVersionedModels(project, "validation", true);
    // Its BEST is the policy of update 870 with the training checkpoint of that update: the LATEST.
    Check(ReadFile(project.Checkpoints() / "best" / "training.ppokit") == ReadFile(project.LatestCheckpoint())
            && ReadFile(project.Checkpoints() / "best" / "policy.ppokit") == ReadFile(project.Policy()),
        "the T6 BEST is its update 870, networks and optimizers");
}

/** @brief The PC-7 has the T-6's networks and suite and starts its training from scratch. */
void CheckFlightPc7(std::filesystem::path const& flight)
{
    schema::Project const project = CheckFlightProject(flight, "PC7");
    nlohmann::json const scenario = nlohmann::json::parse(ReadFile(project.root / "scenario.json"));
    Check(scenario.at("aircraft") == "pc7", "PC7 flies the PC-7");
    // No LATEST yet: its first training starts from scratch. Its BEST is the policy of update 610.
    CheckVersionedModels(project, "validation", false);
}

/** @brief A campaign report holding only the aggregates the Airspace ranking reads. */
ppokit::eval::EvaluationReport AirspaceCampaign(double targetDestroyed, double playerDestroyed, double score)
{
    ppokit::eval::EvaluationReport report;
    report.aggregates = {{"target_destroyed.rate", targetDestroyed}, {"player_destroyed.rate", playerDestroyed},
        {"score.mean", score}};
    return report;
}

/**
 * @brief The BEST of an Airspace campaign is the policy that destroys its target most often,
 *        then the one lost least often; the evaluator's score only breaks the remaining ties.
 * @details The score has a duration term that grows when a case ends early, whoever was
 * destroyed: ranked first, it promoted a policy lost at once in every case (score 5829) above
 * one destroying its target in half of them (score 300). Both campaigns are those of a
 * resumed RLMission training.
 */
void CheckAirspaceRanking(schema::Project const& project, std::string const& family)
{
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    ppokit::eval::EvaluationSuite const suite =
        ppokit::eval::LoadEvaluationSuite(project.Evaluations() / "campaign.json", task.metrics);
    Check(suite.best.size() == 3 && suite.best[0].metric == "target_destroyed.rate" && suite.best[0].higher
            && suite.best[1].metric == "player_destroyed.rate" && !suite.best[1].higher
            && suite.best[2].metric == "score.mean" && suite.best[2].higher,
        family + " ranks its BEST by targets destroyed, then players lost, then the evaluator's score");
    ppokit::eval::EvaluationReport const winning = AirspaceCampaign(0.52, 0.48, 300.0);
    ppokit::eval::EvaluationReport const lostAtOnce = AirspaceCampaign(0.0, 1.0, 5829.0);
    Check(ppokit::eval::RanksAbove(winning, lostAtOnce, suite.best)
            && !ppokit::eval::RanksAbove(lostAtOnce, winning, suite.best),
        family + " prefers a policy that destroys its target to one lost at once, whatever their scores");
    ppokit::eval::EvaluationReport const saferEqual = AirspaceCampaign(0.52, 0.40, 250.0);
    Check(ppokit::eval::RanksAbove(saferEqual, winning, suite.best),
        family + " prefers, for the same targets destroyed, the policy lost less often");
    ppokit::eval::EvaluationReport const fasterEqual = AirspaceCampaign(0.52, 0.48, 320.0);
    Check(ppokit::eval::RanksAbove(fasterEqual, winning, suite.best),
        family + " lets the evaluator's score break a tie on both rates");
}

/**
 * @brief An Airspace project (RLMission, RLSNA) under ppokit-run: its two libraries, the task
 *        its agent is compiled with, its Visualiseur wired to the world row, and the ranking
 *        of its BEST.
 */
void CheckAirspace(std::filesystem::path const& airspace, std::string const& family, std::string const& agent,
    std::string const& libraries)
{
    std::filesystem::path const folder = airspace / "projects" / family;
#if defined(PPOKIT_AIRSPACE_LIBRARIES)
    // The network.json names airspace_visualiser: it opens only where Airspace's DLLs are built.
    schema::Project const project = schema::LoadProject(folder);
    Check(schema::CheckProject(project).empty(), family + " is complete (no remark)");
    schema::LoadBlockGraph(project.Network(), schema::LoadTaskSchema(project.Task()));
#else
    schema::Project const project = schema::LoadProject(folder);
#endif
    Check(project.environmentLibrary == libraries + "_environment" && project.networkLibrary == "ppokit_graph_network"
            && project.networkEditable,
        family + " runs on its environment and the editable common graph network");
    Check(ReadFile(project.Task()) == ReadFile(airspace / "Agents" / agent / "task.json"),
        family + "/task.json is the task the " + agent + " agent is compiled with");
    CheckVisualiser(project, "airspace_visualiser", "airspace_watch@1");
    CheckAirspaceRanking(project, family);
    CheckVersionedModels(project, "campaign", true);

#if defined(PPOKIT_AIRSPACE_LIBRARIES)
    // Editor validation and graph round trips resolve the native observer component.
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    ppokit::editor::GraphDocument document = ppokit::editor::GraphDocument::Open(ReadFile(project.Network()));
    Check(document.Validate(task).valid, family + " opens as a valid actor/critic graph in the Studio editor");
    schema::BlockGraphSchema const original = schema::LoadBlockGraph(project.Network(), task);
    schema::BlockGraphSchema const saved = schema::ParseBlockGraph(document.GraphJson(), project.Network().string(), task);
    auto const originalIdentity = schema::ArtifactIdentityOf(task, original);
    auto const savedIdentity = schema::ArtifactIdentityOf(task, saved);
    Check(originalIdentity.graphHash == savedIdentity.graphHash,
        family + " keeps checkpoint identity after an untouched editor round trip");
    auto const policy = project.Checkpoints() / "best" / "policy.ppokit";
    ppokit::artifacts::ArtifactHeader const header = ppokit::artifacts::ReadArtifactHeader(policy);
    bool compatible = true;
    try { ppokit::artifacts::RequireCompatible(header.identity, savedIdentity, policy.string()); }
    catch (std::exception const&) { compatible = false; }
    Check(compatible, family + " keeps its BEST policy compatible");

    auto const& actor = document.At(ppokit::editor::Network::Actor);
    auto const structural = std::find_if(actor.nodes.begin(), actor.nodes.end(), [](auto const& node) {
        return node.parameters.contains("width") && node.parameters.at("width").is_number_integer();
    });
    Check(structural != actor.nodes.end(), family + " has an editable structural width");
    if (structural != actor.nodes.end())
    {
        int const width = structural->parameters.at("width").get<int>();
        document.SetParameter(ppokit::editor::Network::Actor, structural->name, "width", width + 1);
        auto const changed = schema::ParseBlockGraph(document.GraphJson(), project.Network().string(), task);
        bool refused = false;
        try { ppokit::artifacts::RequireCompatible(header.identity, schema::ArtifactIdentityOf(task, changed), policy.string()); }
        catch (ppokit::artifacts::ArtifactMismatch const& error)
        {
            refused = std::string(error.what()).find("trained for another network") != std::string::npos;
        }
        Check(refused, family + " explicitly refuses its checkpoint after a structural edit");
        std::filesystem::path const savedGraph = std::filesystem::temp_directory_path()
            / ("ppokit_" + family + "_edited_network.json");
        {
            std::ofstream output(savedGraph, std::ios::binary);
            output << document.GraphJson();
        }
        ppokit::editor::GraphDocument const reloaded = ppokit::editor::GraphDocument::Open(ReadFile(savedGraph));
        Check(reloaded.Validate(task).valid
                && schema::ArtifactIdentityOf(task, schema::ParseBlockGraph(
                    reloaded.GraphJson(), savedGraph.string(), task)).graphHash
                    == schema::ArtifactIdentityOf(task, changed).graphHash,
            family + " saves and reloads its structural graph edit");
        std::error_code ignored;
        std::filesystem::remove(savedGraph, ignored);
        document.Undo();
        auto const restored = schema::ParseBlockGraph(document.GraphJson(), project.Network().string(), task);
        Check(schema::ArtifactIdentityOf(task, restored).graphHash == originalIdentity.graphHash,
            family + " Undo restores the historical checkpoint contract");
        document.Redo();
        auto const redone = schema::ParseBlockGraph(document.GraphJson(), project.Network().string(), task);
        Check(schema::ArtifactIdentityOf(task, redone).graphHash
                == schema::ArtifactIdentityOf(task, changed).graphHash,
            family + " Redo restores the structural edit");
        document.Undo();
    }
#endif
}

} // namespace

int main()
{
    try
    {
        // T6 names its Visualiseur like a library of the build, as ppokit-run finds it.
        ppokit::component::SetKnownModules(schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
        std::filesystem::path const repository = PPOTRIAL_REPOSITORY;
        std::filesystem::path const flight = repository / "Examples/FlightControl3D";
        CheckFlightT6(flight);
        CheckFlightPc7(flight);
        std::filesystem::path const blue = repository / "Examples/BlueDefense/Agents/BluePatrol";
#if defined(PPOKIT_BLUE_LIBRARIES)
        // The network.json names blue_visualiser: it opens only where BlueDefense's DLLs are built.
        schema::Project const patrol = CheckOpens(repository / "Examples/BlueDefense/projects/BluePatrol");
#else
        schema::Project const patrol = schema::LoadProject(repository / "Examples/BlueDefense/projects/BluePatrol");
#endif
        CheckBluePatrol(patrol);
        // The red agents (frozen controllers) load task.json next to their training graph: that
        // copy must stay the task of their project.
        std::filesystem::path const red = repository / "Examples/Airspace";
        Check(ReadFile(red / "Agents/Mission/task.json") == ReadFile(red / "projects/RLMission/task.json")
                && ReadFile(red / "Agents/Interception/task.json") == ReadFile(red / "projects/RLSNA/task.json"),
            "the red agents' task.json copies equal the task of their projects");
        // The Blue agent is compiled with the project's own task.json (its only copy).
        Check(!std::filesystem::exists(blue / "task.json") && std::filesystem::is_regular_file(patrol.Task()),
            "BluePatrol's task.json has a single source, in the project");
        nlohmann::json const network = nlohmann::json::parse(ReadFile(patrol.Network()));
        Check(network.at("team_critic").at("pad_features") == true,
            "BluePatrol uses the padded team critic");
        CheckVisualiser(patrol, "blue_visualiser", "blue_watch@2");
        Check(std::filesystem::is_regular_file(patrol.root / "blue_patrol_training.json"),
            "BluePatrol keeps its MAPPO training file");
        std::filesystem::path const airspace = repository / "Examples/Airspace";
        CheckAirspace(airspace, "RLMission", "Mission", "rlmission");
        CheckAirspace(airspace, "RLSNA", "Interception", "rlsna");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " repository project check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "repository project checks passed\n";
    return EXIT_SUCCESS;
}
