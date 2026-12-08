/**
 * @file PPOKit/tests/ppokit_run_tests.cpp
 * @brief ppokit-run on a project made of the reach environment DLL and the reach network
 *        DLL: it trains, resumes, plays, and calls the observers of network.json with the
 *        world state after every step. Several environments stepped together give the same
 *        run on any number of threads.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <chrono>
#include <thread>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <future>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/view/replay.hpp"

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

Json ReadJson(fs::path const& path)
{
    std::ifstream stream(path);
    return Json::parse(stream);
}

void WriteJson(fs::path const& path, Json const& json)
{
    std::ofstream(path) << json.dump(2) << '\n';
}

/** @brief Read every byte after an artifact's JSON header, including its original line endings. */
std::string CheckpointBody(fs::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    std::string header;
    if (!std::getline(input, header)) throw std::runtime_error("missing checkpoint header: " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

/** @brief Output and exit code of a command. */
struct Outcome final
{
    int code = -1;
    std::string output;
};

/** @brief Runner under test; an override lets qualification use a non-conflicting output path. */
std::string Runner()
{
    char const* const overridePath = std::getenv("PPOKIT_RUN_TEST_EXECUTABLE");
    return overridePath != nullptr && *overridePath != '\0' ? overridePath : PPOKIT_RUN;
}

Outcome Run(std::string const& arguments)
{
    std::string const command = "\"" + Runner() + "\" " + arguments + " 2>&1";
#if defined(_WIN32)
    FILE* const pipe = _popen(("\"" + command + "\"").c_str(), "r");
#else
    FILE* const pipe = popen(command.c_str(), "r");
#endif
    Outcome outcome;
    if (pipe == nullptr)
    {
        return outcome;
    }
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr)
    {
        outcome.output += buffer;
    }
#if defined(_WIN32)
    outcome.code = _pclose(pipe);
#else
    int const status = pclose(pipe);
    outcome.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    return outcome;
}

void CliNumbersAreStrict()
{
    for (std::string const value : {"0.1junk", "nan", "inf", " 0.1"})
    {
        Outcome const outcome = Run("play --project missing --step-seconds \"" + value + "\"");
        Check(outcome.code == 2 && Contains(outcome.output, "--step-seconds requires one finite number"),
            "malformed --step-seconds is a usage error with complete consumption: " + value + " / " + outcome.output);
    }
}

/** @brief Pump the supervisor with a deadline while the real runner is executing in another process. */
template<class Done>
bool PollUntil(ppokit::ipc::Supervisor& supervisor, Done done, std::chrono::seconds timeout = std::chrono::seconds(6))
{
    auto const end = std::chrono::steady_clock::now() + timeout;
    do
    {
        supervisor.Tick();
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (std::chrono::steady_clock::now() < end);
    return false;
}

/**
 * @brief The reach project for ppokit-run: task.json with a world (agent and target
 *        positions), network.json with a "bounded" observer on the world, and project.json
 *        naming the two libraries.
 */
fs::path MakeProject(fs::path const& folder, double observerLimit)
{
    fs::path const reach(PPOKIT_REACH_DIR);
    fs::create_directories(folder);
    Json task = ReadJson(reach / "task.json");
    task["world"] = Json{{"agent", {{"fields", {"agent_x", "agent_y"}}}}, {"target", {{"fields", {"target_x", "target_y"}}}}};
    task["metrics"] = Json{{"reached", {{"kind", "flag"}}}, {"distance", {{"kind", "number"}}}};
    WriteJson(folder / "task.json", task);
    fs::copy_file(reach / "training.json", folder / "training.json", fs::copy_options::overwrite_existing);
    Json network = ReadJson(reach / "network.json");
    network["components"] = Json::array({PPOKIT_TEST_COMPONENTS});
    network["observers"] = Json{{"nodes",
                                    {{"target", {{"type", "input"}, {"from", "world.target"}}},
                                        {"watch",
                                            {{"type", "component:bounded@1"},
                                                {"config", {{"limit", observerLimit}}}}}}},
        {"edges", Json::array({Json::array({"target", "watch"})})}};
    WriteJson(folder / "network.json", network);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "reach_run";
    project["libraries"] = {{"environment", PPOKIT_REACH_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    return folder;
}

/**
 * @brief An evaluation suite of the project, run during training every `every` updates.
 * @param goal Condition on reached.rate for the training to be finished; empty for none.
 * @param ranksBest Whether the suite declares "best": a project keeps one BEST, so one suite ranks it.
 */
void WriteSuite(fs::path const& project, std::string const& name, std::string const& gate, std::size_t every,
    std::string const& goal = {}, bool ranksBest = true)
{
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = name;
    suite["seeds"] = {{"first", 101}, {"count", 3}};
    suite["episodes"] = 2;
    suite["gates"] = {{"reached.rate", gate}};
    suite["during_training"] = {{"every_updates", every}};
    if (!goal.empty())
    {
        suite["goal"] = {{"reached.rate", goal}};
    }
    if (ranksBest)
    {
        suite["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}},
            {{"metric", "distance.mean"}, {"prefer", "lower"}}});
    }
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / (name + ".json"), suite);
}

/** @brief Attach a canonical common curriculum to a generated integration-test project. */
void WriteCurriculum(fs::path const& project, Json const& stages)
{
    WriteJson(project / "curriculum.json",
        Json{{"schema", "ppokit.curriculum/1"}, {"id", "reach-integration"}, {"stages", stages}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
}

/** @brief Equivalent decision observations must produce the same complete PPO update across rollout boundaries. */
void DecisionBootstrap(fs::path const& root)
{
    auto const immediate = MakeProject(root / "immediate-clock", 100.0);
    auto const deferred = MakeProject(root / "deferred-clock", 100.0);
    if (!std::ofstream(deferred / "defer-clock.fixture").put('1'))
        throw std::runtime_error("cannot enable the deferred clock fixture");
    for (auto const& project : {immediate, deferred})
    {
        auto const run = Run("train --fresh --updates 2 --project \"" + project.string() + "\"");
        Check(run.code == 0, "decision-clock training completed: " + run.output);
        if (run.code != 0) return;
    }
    auto const file = fs::path("checkpoints") / "latest.ppokit";
    auto expected = ppokit::artifacts::ReadArtifactHeader(immediate / file);
    auto const actual = ppokit::artifacts::ReadArtifactHeader(deferred / file);
    expected.created = actual.created; // Independent runs may publish in different UTC seconds.
    Check(expected.updates == 2 && ppokit::artifacts::HeaderLine(expected) == ppokit::artifacts::HeaderLine(actual)
            && CheckpointBody(immediate / file) == CheckpointBody(deferred / file),
        "PPO bootstraps on the same decision clock whether Step or BeginStep supplies it");
}

/** @brief An update-budget common curriculum ends training after that update's campaigns. */
void CurriculumEndsTraining(fs::path const& root)
{
    fs::path const project = MakeProject(root / "curriculum", 100.0);
    WriteSuite(project, "campaign", ">= 0", 3);
    WriteCurriculum(project, Json::array({{{"name", "bounded"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 3}}}}}));
    Outcome const finished = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(finished.code == 0 && Contains(finished.output, "curriculum ended the training at update 3")
            && Contains(finished.output, "evaluation 'campaign' at update 3") && !Contains(finished.output, "update 4/")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 3,
        "a curriculum that ends runs the update's campaigns, saves and stops: " + finished.output);
}

/** @brief Rewrites only the "curriculumEnabled" key of a project.json, as the studio's switch does. */
void SwitchCurriculum(fs::path const& project, bool enabled)
{
    Json manifest = ReadJson(project / "project.json");
    if (enabled) manifest.erase("curriculumEnabled");
    else manifest["curriculumEnabled"] = false;
    WriteJson(project / "project.json", manifest);
}

/**
 * @brief The same project trains with or without its curriculum: switched off, Train is a
 *        standard run that keeps the stages; evaluation, checkpoints and resume still work;
 *        switched on again, the same stages run.
 */
void CurriculumIsOptional(fs::path const& root)
{
    fs::path const project = MakeProject(root / "optional-curriculum", 100.0);
    WriteSuite(project, "campaign", ">= 0", 2);
    WriteCurriculum(project, Json::array({{{"name", "bounded"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 2}}}}}));
    Json const stages = ReadJson(project / "curriculum.json");

    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 4 --fresh --project \"" + project.string() + "\"");
    Check(standard.code == 0 && Contains(standard.output, "Curriculum switched off")
            && !Contains(standard.output, "curriculum ended the training")
            && Contains(standard.output, "evaluation 'campaign' at update 4")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 4,
        "switched off, training is a standard run with its evaluations and checkpoints: " + standard.output);
    Check(ReadJson(project / "curriculum.json") == stages && !fs::exists(project / "checkpoints" / "curriculum-status.json"),
        "a standard run keeps the stages and writes no curriculum progress");
    Outcome const resumed = Run("train --updates 2 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 6,
        "a standard run resumes from its checkpoint: " + resumed.output);
    Outcome const untilCurriculum =
        Run("train --until-curriculum --fresh --project \"" + project.string() + "\"");
    Check(untilCurriculum.code != 0 && Contains(untilCurriculum.output, "switched on"),
        "--until-curriculum is refused while the curriculum is switched off: " + untilCurriculum.output);

    SwitchCurriculum(project, true);
    Outcome const staged = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(staged.code == 0 && Contains(staged.output, "curriculum ended the training at update 2")
            && !Contains(staged.output, "Curriculum switched off")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 2,
        "switched on again, the same stages run: " + staged.output);
}

/** @brief The published training state of a project: the envelope ppokit-run wrote with its last generation. */
Json PublishedState(fs::path const& project)
{
    return Json::parse(ReadJson(project / "checkpoints" / "generation.json").at("state").get<std::string>());
}

/** @brief The curriculum progress inside a published training state. */
Json PublishedCurriculum(fs::path const& project)
{
    return Json::parse(PublishedState(project).at("curriculum").get<std::string>());
}

/**
 * @brief Under a common curriculum the BEST follows the stage being learned: a promotion
 *        changes what a campaign plays, so a campaign of a later stage replaces the BEST of
 *        an earlier one whatever its metrics; within a stage the suite's criteria decide.
 */
void BestFollowsTheCurriculumStage(fs::path const& root)
{
    fs::path const project = MakeProject(root / "best-by-stage", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 3}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const manifestPath = project / "checkpoints" / "best" / "campaign.json";

    Outcome const first = Run("train --updates 1 --fresh" + at);
    Json manifest = ReadJson(manifestPath);
    Check(first.code == 0 && manifest.at("update") == 1
            && manifest.at("report").at("curriculum") == Json{{"stage", 0}, {"name", "first"}},
        "the BEST records the curriculum stage its campaign was played at: " + first.output);

    // A report of the first stage that no campaign can equal on the suite's criteria.
    manifest["report"]["aggregates"]["reached.rate"] = 2.0;
    manifest["report"]["aggregates"]["distance.mean"] = -1.0;
    WriteJson(manifestPath, manifest);
    Outcome const same = Run("train --updates 1" + at);
    Check(same.code == 0 && PublishedCurriculum(project).at("stage") == "first" && ReadJson(manifestPath).at("update") == 1,
        "within a stage the criteria decide: the better report stays the BEST: " + same.output);

    Outcome const later = Run("train --updates 2" + at);
    Json const best = ReadJson(manifestPath);
    Check(later.code == 0 && PublishedCurriculum(project).at("stage") == "second"
            && best.at("update").get<std::uint64_t>() >= 3
            && best.at("report").at("curriculum") == Json{{"stage", 1}, {"name", "second"}},
        "a campaign of the next stage replaces the BEST of the stage before, whatever its metrics: " + later.output
            + best.dump());
    Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "best" / "policy.ppokit").updates
            == best.at("update").get<std::uint64_t>(),
        "and the BEST files are those of that campaign");

    // The BEST of the stage left is kept whole, not overwritten.
    fs::path const kept = project / "checkpoints" / "best" / "stages" / "first";
    Check(fs::exists(kept / "campaign.json") && ReadJson(kept / "campaign.json") == manifest
            && ppokit::artifacts::ReadArtifactHeader(kept / "policy.ppokit").updates == 1
            && ppokit::artifacts::Sha256OfFile(kept / "policy.ppokit") == manifest.at("sha256")
            && ppokit::artifacts::Sha256OfFile(kept / "training.ppokit") == manifest.at("training_sha256"),
        "the BEST of the first stage is kept in best/stages/first: manifest, policy and training checkpoint");

    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    bool archived = false;
    for (auto const& entry : fs::directory_iterator(project / "checkpoints" / "archive"))
    {
        archived = archived || fs::exists(entry.path() / "best" / "stages" / "first" / "campaign.json");
    }
    Check(fresh.code == 0 && !fs::exists(project / "checkpoints" / "best" / "stages") && archived
            && ReadJson(manifestPath).at("update") == 1,
        "a fresh run archives the stage BESTs with the BEST of the former run: " + fresh.output);
}

/**
 * @brief Switching the curriculum off and on again continues it where it stopped: the standard
 *        runs carry its progress, and their updates count for no stage. A plan edited meanwhile
 *        starts again instead of blocking the training.
 */
void CurriculumProgressSurvivesAPause(fs::path const& root)
{
    fs::path const project = MakeProject(root / "paused-curriculum", 100.0);
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Json const before = PublishedCurriculum(project);
    Check(staged.code == 0 && before.at("stage") == "second" && before.at("stage_start_update") == 2
            && !PublishedState(project).contains("curriculum_paused_since"),
        "the curriculum reaches its second stage at update 2: " + staged.output);

    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 4" + at);
    Check(standard.code == 0 && Contains(standard.output, "Curriculum switched off")
            && Contains(standard.output, "Its progress up to update 3 is kept")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 7,
        "switched off, the standard run says that it keeps the progress: " + standard.output);
    Check(PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3,
        "the standard run publishes the curriculum progress unchanged, marked as paused since update 3");
    Outcome const again = Run("train --updates 1" + at);
    Check(again.code == 0 && PublishedCurriculum(project) == before
            && PublishedState(project).at("curriculum_paused_since") == 3,
        "a second standard run keeps the same progress and the same start of the pause: " + again.output);

    SwitchCurriculum(project, true);
    Outcome const resumed = Run("train --updates 2" + at);
    Json const after = PublishedCurriculum(project);
    Check(resumed.code == 0
            && Contains(resumed.output, "Curriculum switched on again: it continues at stage 'second' (5 updates")
            && Contains(resumed.output, "Curriculum stage 2/2 'second'"),
        "switched on again, the curriculum continues at its second stage: " + resumed.output);
    Check(after.at("stage") == "second" && after.at("stage_start_update") == 7 && after.at("last_update") == 10
            && !PublishedState(project).contains("curriculum_paused_since")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 10,
        "the five standard updates count for no stage, and the pause mark is gone: " + after.dump());

    // The plan is edited while the curriculum is off: its saved progress no longer applies.
    SwitchCurriculum(project, false);
    Outcome const pausedAgain = Run("train --updates 1" + at);
    WriteCurriculum(project, Json::array({
        {{"name", "easier"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    SwitchCurriculum(project, true);
    Outcome const edited = Run("train --updates 1" + at);
    Check(pausedAgain.code == 0 && edited.code == 0 && Contains(edited.output, "changed while it was switched off")
            && Contains(edited.output, "Curriculum stage 1/2 'easier'")
            && PublishedCurriculum(project).at("stage") == "easier"
            && PublishedCurriculum(project).at("stage_start_update") == 11
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 12,
        "an edited plan starts again at its first stage, at the resumed update, without blocking: " + edited.output);

    // The same edit while the curriculum runs is still refused, as before.
    WriteCurriculum(project, Json::array({
        {{"name", "other"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}}}));
    Outcome const refused = Run("train --updates 1" + at);
    Check(refused.code != 0 && Contains(refused.output, "another curriculum plan")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 12,
        "a plan changed while the curriculum runs is refused on resume: " + refused.output);

}

/**
 * @brief --no-curriculum pauses the curriculum exactly as the project switch does: the
 *        command line, the Studio and the CI keep the same progress, a resumed run carries it
 *        however it was switched off, and only a run that does not resume forgets it.
 */
void NoCurriculumOptionKeepsTheProgress(fs::path const& root)
{
    fs::path const project = MakeProject(root / "no-curriculum-option", 100.0);
    Json const plan = Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}});
    WriteCurriculum(project, plan);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Json const before = PublishedCurriculum(project);
    Check(staged.code == 0 && before.at("stage") == "second" && before.at("stage_start_update") == 2,
        "the curriculum reaches its second stage at update 2: " + staged.output);

    Outcome const option = Run("train --updates 2 --no-curriculum" + at);
    Check(option.code == 0 && Contains(option.output, "Curriculum switched off by --no-curriculum")
            && Contains(option.output, "Its progress up to update 3 is kept") && updates() == 5,
        "--no-curriculum says that it keeps the progress: " + option.output);
    Check(PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3,
        "--no-curriculum publishes the curriculum progress unchanged, paused since update 3");

    // Repeated, then through the other interface: one pause, started at update 3.
    Outcome const repeated = Run("train --updates 1 --no-curriculum" + at);
    SwitchCurriculum(project, false);
    Outcome const switched = Run("train --updates 2" + at);
    Check(repeated.code == 0 && switched.code == 0 && Contains(switched.output, "Curriculum switched off in project.json")
            && PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3
            && updates() == 8,
        "the option and the project switch continue the same pause: " + switched.output);

    SwitchCurriculum(project, true);
    Outcome const resumed = Run("train --updates 2" + at);
    Json const after = PublishedCurriculum(project);
    Check(resumed.code == 0
            && Contains(resumed.output, "Curriculum switched on again: it continues at stage 'second' (5 updates")
            && after.at("stage") == "second" && after.at("stage_start_update") == 7 && after.at("last_update") == 10
            && !PublishedState(project).contains("curriculum_paused_since") && updates() == 10,
        "switched on again, the stage continues and the five updates without it count for no stage: " + after.dump());
    Json const status = ReadJson(project / "checkpoints" / "curriculum-status.json");
    Check(status.dump().find("second") != std::string::npos,
        "the curriculum status of the Studio is published again: " + status.dump());

    // A plan edited during a pause made on the command line starts again, as for the switch.
    Outcome const pausedAgain = Run("train --updates 1 --no-curriculum" + at);
    WriteCurriculum(project, Json::array({
        {{"name", "easier"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    Outcome const edited = Run("train --updates 1" + at);
    Check(pausedAgain.code == 0 && edited.code == 0 && Contains(edited.output, "changed while it was switched off")
            && PublishedCurriculum(project).at("stage") == "easier"
            && PublishedCurriculum(project).at("stage_start_update") == 11 && updates() == 12,
        "a plan edited during the pause starts again at its first stage: " + edited.output);

    // A real reset is another matter: a run that does not resume carries nothing.
    Outcome const fresh = Run("train --updates 1 --fresh --no-curriculum" + at);
    Check(fresh.code == 0 && !PublishedState(project).contains("curriculum") && updates() == 1,
        "--fresh --no-curriculum starts over without any curriculum progress: " + fresh.output);
    Outcome const plain = Run("train --updates 1 --no-curriculum" + at);
    Check(plain.code == 0 && !PublishedState(project).contains("curriculum")
            && !Contains(plain.output, "Its progress"),
        "a generation without curriculum progress publishes none: " + plain.output);

    // A project without any curriculum: the same envelope as ever, nothing announced.
    fs::path const bare = MakeProject(root / "no-curriculum-at-all", 100.0);
    std::string const bareAt = " --project \"" + bare.string() + "\"";
    Outcome const first = Run("train --updates 1 --fresh" + bareAt);
    Outcome const second = Run("train --updates 1" + bareAt);
    Json const envelope = Json::parse(ReadJson(bare / "checkpoints" / "generation.json").at("state").get<std::string>());
    Check(first.code == 0 && second.code == 0 && !envelope.contains("curriculum")
            && !envelope.contains("curriculum_paused_since") && !Contains(second.output, "Curriculum"),
        "a project without curriculum publishes no curriculum state: " + second.output);
}

/** @brief The archived runs of a project (defined with the run-state tests below). */
std::vector<fs::path> Archives(fs::path const& project);

/** @brief SHA-256 of every file under `folder`, by path relative to it. */
std::map<std::string, std::string> Fingerprint(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            files[entry.path().lexically_relative(folder).generic_string()] = ppokit::artifacts::Sha256OfFile(entry.path());
        }
    }
    return files;
}

/**
 * @brief A fresh run that is refused leaves the former run where it was: checkpoint, policy,
 *        BEST, journal and manifest, byte for byte, and no archive. Only a fresh run that
 *        starts archives the former one.
 */
void RefusedFreshRunKeepsTheFormerRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "refused-fresh", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);
    Json const plan = Json::array({{{"name", "only"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 100}}}}});
    WriteCurriculum(project, plan);
    Outcome const former = Run("train --updates 2 --fresh" + at);
    fs::path const checkpoints = project / "checkpoints";
    Check(former.code == 0 && fs::exists(checkpoints / "latest.ppokit") && fs::exists(checkpoints / "policy.ppokit")
            && fs::exists(checkpoints / "best" / "campaign.json") && fs::exists(checkpoints / "metrics.jsonl")
            && fs::exists(checkpoints / "generation.json"),
        "the former run has a checkpoint, a policy, a BEST, a journal and a manifest: " + former.output);
    std::map<std::string, std::string> const before = Fingerprint(checkpoints);

    auto const refused = [&](std::string const& arguments, std::string const& expected, std::string const& what) {
        Outcome const outcome = Run("train --fresh --updates 1 " + arguments + at);
        Check(outcome.code != 0 && Contains(outcome.output, expected), what + " is refused: " + outcome.output);
        Check(Fingerprint(checkpoints) == before && Archives(project).empty()
                && !Contains(outcome.output, "The former run is archived"),
            what + ": the former run is where it was, byte for byte, and nothing is archived");
    };

    // The curriculum file cannot be read as a plan.
    WriteJson(project / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "broken"}});
    refused("", "stages", "a curriculum without stages");
    WriteCurriculum(project, plan);
    // A stage that the plan does not have.
    refused("--curriculum-stage nowhere", "unknown --curriculum-stage 'nowhere'", "an unknown stage");
    refused("--curriculum-last-stage nowhere", "unknown --curriculum-last-stage 'nowhere'", "an unknown last stage");
    // The environment refuses to be created.
    std::ofstream(project / "refuse-creation.fixture").put('1');
    refused("", "refuses to start", "an environment that cannot be created");
    fs::remove(project / "refuse-creation.fixture");
    // An option that the configuration cannot honour.
    SwitchCurriculum(project, false);
    refused("--until-curriculum", "--until-curriculum requires", "--until-curriculum without a running curriculum");
    SwitchCurriculum(project, true);
    // An observer block that cannot be built.
    Json const network = ReadJson(project / "network.json");
    Json withoutLibrary = network;
    withoutLibrary["components"] = Json::array({(project / "missing_components").string()});
    WriteJson(project / "network.json", withoutLibrary);
    Outcome const observers = Run("train --fresh --updates 1" + at);
    Check(observers.code != 0 && Fingerprint(checkpoints) == before && Archives(project).empty(),
        "observers that cannot be built are refused and leave the former run in place: " + observers.output);
    WriteJson(project / "network.json", network);

    // The former run is still a coherent publication: it resumes as if nothing had been tried.
    Outcome const resumed = Run("train --updates 1" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "at update 2")
            && ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 3
            && Archives(project).empty(),
        "after the refusals the former run resumes from its own update: " + resumed.output);

    // A fresh run that starts takes its place, and the archive holds the former run complete.
    std::map<std::string, std::string> const formerRun = Fingerprint(checkpoints);
    Outcome const fresh = Run("train --fresh --updates 1" + at);
    std::vector<fs::path> const archives = Archives(project);
    Check(fresh.code == 0 && Contains(fresh.output, "The former run is archived in") && archives.size() == 1
            && ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 1,
        "a fresh run that starts archives the former one: " + fresh.output);
    if (archives.size() == 1)
    {
        std::map<std::string, std::string> const archived = Fingerprint(archives.front());
        bool complete = true;
        for (char const* file : {"latest.ppokit", "policy.ppokit", "metrics.jsonl", "generation.json", "best/campaign.json"})
        {
            complete = complete && archived.count(file) != 0 && archived.at(file) == formerRun.at(file);
        }
        Check(complete, "the archive holds the former checkpoint, policy, journal, manifest and BEST, byte for byte");
    }
}

/** @brief A curriculum completed by an evaluation stops at that update and publishes its state. */
void CampaignEndsTraining(fs::path const& root)
{
    auto const project = MakeProject(root / "campaign-curriculum", 100.0);
    WriteSuite(project, "first", ">= 0", 2);
    WriteSuite(project, "second", ">= 0", 2, {}, false);
    WriteCurriculum(project, Json::array({{{"name", "evaluated"}, {"payload", Json::object()},
        {"promotion", {{"source", "evaluation"}, {"suite", "first"},
            {"metric", "reached.rate"}, {"threshold", 0.0}}}}}));
    auto const finished = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(finished.code == 0 && Contains(finished.output, "curriculum ended the training at update 2")
            && Contains(finished.output, "evaluation 'first' at update 2")
            && Contains(finished.output, "evaluation 'second' at update 2")
            && !Contains(finished.output, "update 3/"),
        "a campaign ends training without another rollout, even if a later campaign returns false: " + finished.output);
    auto const checkpoints = project / "checkpoints";
    auto const generation = ReadJson(checkpoints / "generation.json");
    auto const state = generation.at("state").get<std::string>();
    Check(generation.at("update") == 2 && Contains(state, "ppokit.curriculum-state/2")
            && Contains(state, "\\\"completed\\\":true")
            && ReadJson(checkpoints / "environment_state/2.json").at("state") == state,
        "the completed campaign's curriculum state is published at the same update");
    Check(ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 2
            && ppokit::artifacts::Sha256OfFile(checkpoints / "latest.ppokit") == generation.at("training_sha256")
            && ppokit::artifacts::Sha256OfFile(checkpoints / "policy.ppokit") == generation.at("policy_sha256"),
        "the published generation retains both complete artifacts at update 2");
    auto const first = ReadJson(checkpoints / "best/first.json");
    Check(first.at("sha256") == generation.at("policy_sha256")
            && first.at("training_sha256") == generation.at("training_sha256")
            && first.at("environment_state") != generation.at("state"),
        "the BEST retains the original evaluation context, the actor bytes and the training checkpoint of its update");
    Check(ppokit::artifacts::Sha256OfFile(checkpoints / "best/policy.ppokit") == generation.at("policy_sha256")
            && ppokit::artifacts::Sha256OfFile(checkpoints / "best/training.ppokit") == generation.at("training_sha256"),
        "the BEST files hold the published policy and training checkpoint under their fixed names");
    Check(!fs::exists(checkpoints / "best/second.json"), "a suite that does not declare \"best\" keeps none");
}

/** @brief Campaigns during training, the BEST, --until-passed, eval of the suites and play --best. */
void Evaluations(fs::path const& root)
{
    fs::path const project = MakeProject(root / "evaluated", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);

    Outcome const trained = Run("train --updates 4 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "evaluation 'campaign' at update 2: 6 episodes, passed")
            && Contains(trained.output, "evaluation 'campaign' at update 4"),
        "campaigns run every 2 updates and after the last one: " + trained.output);
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    Check(log.evaluations.size() == 2 && log.evaluations[0].update == 2 && log.evaluations[0].promoted
            && log.evaluations[0].episodes == 6,
        "the journal records the campaigns, the first one becoming the BEST");
    bool aggregates = false;
    for (auto const& [name, value] : log.evaluations[0].metrics)
    {
        aggregates = aggregates || (name == "distance.mean" && value >= 0.0);
    }
    Check(aggregates, "the campaign reports the aggregates of the episode metrics");
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Check(best.at("report").at("policy_sha256") == best.at("sha256"),
        "the training campaign reports the digest of the actor promoted to BEST");
    Check(best.at("suite") == "campaign" && fs::exists(project / "checkpoints" / "best" / best.at("policy").get<std::string>()),
        "the BEST manifest names a policy kept beside it");
    fs::path const bestTraining = project / "checkpoints" / "best" / best.at("training").get<std::string>();
    Check(ppokit::artifacts::Sha256OfFile(bestTraining) == best.at("training_sha256")
            && ppokit::artifacts::ReadArtifactHeader(bestTraining).kind == ppokit::artifacts::ArtifactKind::Training
            && ppokit::artifacts::ReadArtifactHeader(bestTraining).updates == best.at("update"),
        "the BEST keeps the training checkpoint of its update: networks and optimizers");

    Outcome const goal = Run("train --updates 6 --until-passed campaign" + at);
    Check(goal.code == 0 && Contains(goal.output, "Suite 'campaign' passed at update 6"),
        "--until-passed ends the training at the first passing campaign: " + goal.output);

    WriteSuite(project, "unreachable", ">= 0", 1, ">= 2", false);
    Outcome const unreached = Run("train --updates 1 --until-passed unreachable" + at);
    Check(unreached.code == 3 && Contains(unreached.output, "goal not reached"),
        "a campaign that passes its gates but not its goal does not end the training: " + unreached.output);
    fs::remove(project / "eval" / "unreachable.json");

    Outcome const budget = Run("train --updates 100000000 --max-seconds 1 --evaluate-every 1000000" + at);
    Check(budget.code == 0 && Contains(budget.output, "Time budget of 1 s spent")
            && Contains(budget.output, "evaluation 'campaign'"),
        "--max-seconds ends the training like a last update, campaigns included: "
            + budget.output.substr(budget.output.size() > 400 ? budget.output.size() - 400 : 0));

    WriteSuite(project, "impossible", ">= 2", 1, {}, false);
    Outcome const never = Run("train --updates 1 --until-passed impossible" + at);
    Check(never.code == 3 && Contains(never.output, "did not pass"), "a goal never reached exits with 3: " + never.output);

    Outcome const evaluated = Run("eval --suite campaign" + at);
    Check(evaluated.code == 0 && fs::exists(project / "checkpoints" / "evaluation_campaign.json"),
        "eval runs a suite and writes its report: " + evaluated.output);
    Outcome const failed = Run("eval --suite impossible" + at);
    Check(failed.code == 3 && Contains(failed.output, "not passed"), "eval exits with 3 when a gate fails");
    Outcome const unknown = Run("eval --suite nothing" + at);
    Check(unknown.code == 2 && Contains(unknown.output, "no evaluation suite 'nothing'"), "an unknown suite is a usage error");

    Outcome const best_played = Run("play --episodes 1 --best --suite campaign" + at);
    Check(best_played.code == 0 && Contains(best_played.output, "BEST of 'campaign'"),
        "play --best plays the BEST policy: " + best_played.output);

    // Selecting an actor must not silently expand the declared evaluation campaign.
    auto manifest = ReadJson(project / "project.json");
    manifest["program"]["evaluate"].push_back("--suite");
    manifest["program"]["evaluate"].push_back("campaign");
    manifest["program"]["inference"].push_back("--suite");
    manifest["program"]["inference"].push_back("campaign");
    WriteJson(project / "project.json", manifest);
    auto const unwantedReport = project / "checkpoints" / "evaluation_impossible.json";
    for (std::string const arguments : {"eval", "eval --model LATEST", "eval --policy checkpoints/policy.ppokit",
            "eval --best"})
    {
        fs::remove(unwantedReport);
        auto const result = Run(arguments + at);
        Check(result.code == 0 && !fs::exists(unwantedReport),
            arguments + " retains the project's evaluation suite: " + result.output);
    }
    auto const explicitSuite = Run("eval --model LATEST --suite impossible" + at);
    Check(explicitSuite.code == 3 && fs::exists(unwantedReport),
        "an explicit suite overrides the manifest independently of the policy");
    auto const declaredBest = Run("play --episodes 1 --best" + at);
    Check(declaredBest.code == 0 && Contains(declaredBest.output, "BEST of 'campaign'"),
        "explicit BEST uses the declared inference suite: " + declaredBest.output);

    // Without a selection, inference plays the BEST the project has; an explicit one is kept.
    auto const preferred = Run("play --episodes 1" + at);
    Check(preferred.code == 0 && Contains(preferred.output, "Model BEST"),
        "play without a selection plays the BEST: " + preferred.output);
    auto const latest = Run("play --episodes 1 --model LATEST" + at);
    Check(latest.code == 0 && Contains(latest.output, "Model LATEST"),
        "play --model LATEST still plays the latest policy: " + latest.output);
    auto const evaluatedLatest = Run("eval" + at);
    Check(evaluatedLatest.code == 0 && Contains(evaluatedLatest.output, "Model LATEST"),
        "eval without a selection keeps evaluating the latest policy: " + evaluatedLatest.output);

    // A project keeps one BEST: a second suite that ranks it is refused before anything runs.
    WriteSuite(project, "rival", ">= 0", 1);
    auto const rival = Run("play --episodes 1" + at);
    Check(rival.code != 0 && Contains(rival.output, "both declare \"best\""),
        "two suites that rank the BEST are refused: " + rival.output);
    fs::remove(project / "eval" / "rival.json");
}

/** @brief The environment states saved with the run, by update: their texts (episodes trained). */
std::map<std::uint64_t, std::uint64_t> SavedStates(fs::path const& project)
{
    std::map<std::uint64_t, std::uint64_t> states;
    fs::path const folder = project / "checkpoints" / "environment_state";
    if (!fs::exists(folder))
    {
        return states;
    }
    for (fs::directory_entry const& entry : fs::directory_iterator(folder))
    {
        Json const state = ReadJson(entry.path());
        std::string environment = state.at("state").get<std::string>();
        Json const envelope = Json::parse(environment, nullptr, false);
        if (envelope.is_object() && envelope.value("schema", std::string{}) == "ppokit.run-training-state/1")
            environment = envelope.at("environment").get<std::string>();
        states[state.at("update").get<std::uint64_t>()] = std::stoull(environment);
    }
    return states;
}

/** @brief The archives of former runs (checkpoints/archive/run-*). */
std::vector<fs::path> Archives(fs::path const& project)
{
    std::vector<fs::path> archives;
    fs::path const folder = project / "checkpoints" / "archive";
    if (fs::exists(folder))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(folder))
        {
            archives.push_back(entry.path());
        }
    }
    return archives;
}

/**
 * @brief The environment's training state follows the run (audit P0-03, P1-02): saved with
 *        each checkpoint, restored on resume, empty for a fresh run whose predecessor is
 *        archived, never mixed with the state of another checkpoint.
 */
void ConcurrentWriters(fs::path const& root)
{
    auto const first = MakeProject(root / "writer-a", 100.0);
    auto const other = MakeProject(root / "writer-b", 100.0);
    for (auto const& project : {first, other})
    {
        auto manifest = ReadJson(project / "project.json");
        manifest["checkpoints"] = {{"training", "../shared/latest.ppokit"},
            {"training_policy", "../shared/./policy.ppokit"}, {"policy", "deployed/eval.ppokit"}};
        WriteJson(project / "project.json", manifest);
        fs::create_directories(project / "deployed");
        std::ofstream(project / "deployed/eval.ppokit") << "protected";
    }
    auto const args = " --project \"" + first.string() + "\"";
    ppokit::ipc::Supervisor supervisor;
    auto owner = std::async(std::launch::async, [&] { return Run("train --fresh --updates 100000 --max-seconds 15 --control "
        + supervisor.Endpoint() + args); });
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fs::exists(first / "checkpoints/metrics.jsonl") && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Check(Contains(Run("train --fresh --updates 1" + args).output, "writer lock"), "same project already owned");
    Check(Contains(Run("train --fresh --updates 1 --project \"" + other.string() + "\"").output, "writer lock"),
        "two project roots cannot overwrite shared model paths");
    Check(PollUntil(supervisor, [&] { return supervisor.Connected(); }), "the training handshake completes");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return owner.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }),
        "cooperative training stop finishes within its deadline");
    Check(owner.get().code == 0, "owner stops cleanly after refused competing writers");
    auto const stoppedAt = ReadJson(first / "checkpoints/generation.json").at("update").get<std::uint64_t>();
    Check(stoppedAt > 0 && ppokit::artifacts::ReadArtifactHeader(root / "shared/latest.ppokit").updates == stoppedAt,
        "a Stop arriving during collection publishes the completed update");

    for (auto const& project : {first, other})
    {
        std::string reference;
        std::ifstream(project / "deployed/eval.ppokit") >> reference;
        Check(reference == "protected", "fresh does not archive or overwrite deployed evaluation weights");
    }
}

void RunState(fs::path const& root)
{
    fs::path const project = MakeProject(root / "run_state", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);

    Check(Run("train --updates 3 --fresh" + at).code == 0, "a first run trains");
    auto const manifestPath = project / "checkpoints/best/campaign.json";
    auto const promotedBest = ReadJson(manifestPath);
    // A later promotion replaces the BEST files: keep this BEST whole to put it back below.
    auto const keptBest = project / "kept_best";
    fs::copy(project / "checkpoints/best", keptBest);
    auto const first = SavedStates(project);
    Check(first.size() == 1 && first.count(3) == 1 && first.at(3) > 0,
        "the environment state of the checkpoint's update is saved beside it, and only it");

    // An interruption between the state of a later save and its checkpoint leaves a state ahead.
    fs::copy_file(project / "checkpoints" / "environment_state" / "3.json",
        project / "checkpoints" / "environment_state" / "4.json");
    Json ahead = ReadJson(project / "checkpoints" / "environment_state" / "4.json");
    ahead["update"] = 4;
    ahead["state"] = "1000000";
    WriteJson(project / "checkpoints" / "environment_state" / "4.json", ahead);
    Outcome const resumed = Run("train --resume --updates 1" + at);
    auto const second = SavedStates(project);
    Check(resumed.code == 0 && second.size() == 1 && second.count(4) == 1 && second.at(4) > first.at(3)
            && second.at(4) < 1000000,
        "a resumed run continues the state of its own checkpoint's update: " + resumed.output);

    // Preserve an older BEST while the current checkpoint advances. A different state is opt-in.
    fs::remove_all(project / "checkpoints/best");
    fs::copy(keptBest, project / "checkpoints/best");
    Check(promotedBest.at("update").get<unsigned>() < 4, "the selected BEST predates latest");
    auto const reportPath = project / "checkpoints/evaluation_campaign.json";
    Check(Run("eval --best --suite campaign" + at).code == 0, "evaluate an older generation");
    auto report = ReadJson(reportPath);
    Check(report.at("policy_sha256") == promotedBest.at("sha256") && report.at("update") == promotedBest.at("update")
            && report.at("environment_state") == promotedBest.at("environment_state")
            && report.at("reward_weights") == promotedBest.at("reward_weights")
            && report.at("evaluation_suite_sha256").get<std::string>().size() == 64, "BEST carries its own state and digest");
    auto const overridePath = project / "override.json";
    WriteJson(overridePath, Json{{"state", "17"}});
    Check(Run("eval --best --suite campaign --environment-state \"" + overridePath.string() + "\"" + at).code == 0,
        "evaluate a BEST at another explicit difficulty");
    report = ReadJson(reportPath);
    Check(report.at("context_source") == "explicit" && report.at("environment_state") == "17"
            && report.at("policy_sha256") == promotedBest.at("sha256"), "override changes only the evaluation state");
    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    auto const third = SavedStates(project);
    std::vector<fs::path> const archives = Archives(project);
    Check(fresh.code == 0 && Contains(fresh.output, "The former run is archived in") && archives.size() == 1,
        "a fresh run archives the former one: " + fresh.output);
    Check(third.size() == 1 && third.count(1) == 1 && third.at(1) < second.at(4),
        "a fresh run starts its environment state afresh");
    if (archives.size() == 1)
    {
        fs::path const archive = archives.front();
        Check(fs::exists(archive / "latest.ppokit") && fs::exists(archive / "policy.ppokit")
                && fs::exists(archive / "metrics.jsonl") && fs::exists(archive / "environment_state" / "4.json")
                && fs::exists(archive / "best" / "campaign.json"),
            "the archive keeps the former checkpoint, policy, journal, environment state and BEST");
        Check(ppokit::artifacts::ReadArtifactHeader(archive / "latest.ppokit").updates == 4,
            "the archived checkpoint is the former run's, untouched");
    }
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Check(best.at("update") == 1, "the BEST of the fresh run is its own, not the former run's");

    auto const generation = ReadJson(project / "checkpoints/generation.json");
    Check(generation.at("schema") == "ppokit.generation/2", "new publications include their reward coefficients");
    // The journal can be unavailable when an operator moves the complete generation for evaluation.
    fs::remove(project / "checkpoints/metrics.jsonl");
    auto const evaluation = Run("eval --suite campaign --policy checkpoints/latest.ppokit" + at);
    Check(evaluation.code == 0, "the actor in the current training checkpoint can be evaluated: " + evaluation.output);
    report = ReadJson(reportPath);
    Check(report.at("policy_sha256") == generation.at("training_sha256")
            && report.at("environment_state") == generation.at("state") && report.at("context_source") == "checkpoint",
        "the report identifies the selected training file and uses its published environment state");

    Check(report.at("reward_weights") == generation.at("reward_weights"),
        "the evaluation reports the reward weights of task.json, which the generation recorded");
    auto damaged = generation;
    damaged.erase("reward_weights");
    WriteJson(project / "checkpoints/generation.json", damaged);
    Check(Run("train --resume --updates 1" + at).code != 0, "a native generation with missing weights is refused");
    WriteJson(project / "checkpoints/generation.json", generation);

    // A checkpoint and states of different runs are refused, not mixed.
    fs::rename(project / "checkpoints" / "environment_state" / "1.json",
        project / "checkpoints" / "environment_state" / "7.json");
    Json other = ReadJson(project / "checkpoints" / "environment_state" / "7.json");
    other["update"] = 7;
    WriteJson(project / "checkpoints" / "environment_state" / "7.json", other);
    Outcome const mixed = Run("train --updates 1" + at);
    Check(mixed.code != 0 && Contains(mixed.output, "no environment state of update 1"),
        "a checkpoint whose update has no saved state is not resumed: " + mixed.output);

    for (std::string const command : {"play", "eval"})
    {
        for (std::string const file : {"policy.ppokit", "latest.ppokit"})
        {
            Outcome const mixedAlias = Run(command + " --policy checkpoints/../checkpoints/" + file + at);
            Check(mixedAlias.code == 1 && Contains(mixedAlias.output, "no environment state of update"),
                command + " checks the generation of " + file + ": " + mixedAlias.output);
        }
    }

    // A checkpoint of an earlier ppokit-run, saved without any state or generation manifest.
    fs::remove(project / "checkpoints/generation.json");
    fs::remove_all(project / "checkpoints" / "environment_state");
    Outcome const former = Run("train --updates 1" + at);
    Check(former.code == 0 && Contains(former.output, "No environment state saved with this checkpoint")
            && SavedStates(project).count(2) == 1,
        "a checkpoint saved without a state resumes, and its next save has one: " + former.output);
}

/**
 * @brief A fresh run archives the BEST and what earlier stores left beside it, once, even after
 *        overlapping suites were renamed or removed.
 * @details Earlier ppokit-run versions kept one BEST per suite, each policy named by its content:
 *          such manifests and generations may still be in best/ next to the fixed-name BEST.
 */
void FreshAfterSuiteEdits(fs::path const& root)
{
    auto const project = MakeProject(root / "fresh_suites", 100.0);
    auto const command = "train --fresh --updates 1 --project \"" + project.string() + "\"";
    WriteSuite(project, "approach", ">= 0", 1);
    WriteSuite(project, "approach_wind", ">= 0", 1, {}, false);
    Check(Run(command).code == 0, "train the project, the suite 'approach' ranking its BEST");
    auto const best = project / "checkpoints/best";
    Json const current = ReadJson(best / "approach.json");
    Check(current.at("policy") == "policy.ppokit" && current.at("training") == "training.ppokit",
        "the BEST is kept under its fixed names");
    // Stores of two other suites as an earlier version left them: a generation named by its
    // content for a suite that still exists, one with a historical extension for a removed suite.
    auto const formerStore = [&](std::string const& suite, std::string const& policyName) {
        fs::copy_file(best / "policy.ppokit", best / policyName);
        Json manifest = current;
        manifest["suite"] = suite;
        manifest["policy"] = policyName;
        manifest.erase("training");
        manifest.erase("training_sha256");
        WriteJson(best / (suite + ".json"), manifest);
        return manifest;
    };
    std::string const digits = current.at("sha256").get<std::string>().substr(0, 16);
    formerStore("approach_wind", "approach_wind_1_" + digits + ".ppokit");
    Json const retired = formerStore("retired", "retired_1_" + digits + ".policy");
    // An older generation of the removed suite, and a file that only looks like one (no digest).
    std::string const olderGeneration = "retired_0_" + digits + ".policy";
    fs::copy_file(best / "policy.ppokit", best / olderGeneration);
    fs::copy_file(best / "policy.ppokit", best / "retired_0.policy");
    // Older, externally managed gate winners and unrelated files share the parent directory.
    fs::create_directories(best / "2v2");
    WriteJson(best / "2v2/champion.json", Json{{"owner", "native"}});
    std::ofstream(best / "approach_notes.txt") << "operator notes";
    std::ofstream(best / "approach_1.txt") << "operator notes from update 1";
    WriteJson(best / "operator.json", Json{{"owner", "operator"}});
    auto const fresh = Run(command);
    auto const archives = Archives(project);
    Check(fresh.code == 0 && archives.size() == 1,
        "fresh start succeeds with two suite names sharing a prefix: " + fresh.output);
    if (archives.size() != 1) return;
    auto const archived = archives.front() / "best";
    for (auto const* suite : {"approach", "approach_wind", "retired"})
    {
        auto const manifest = ReadJson(archived / (std::string(suite) + ".json"));
        Check(fs::is_regular_file(archived / manifest.at("policy").get<std::string>()),
            "each former BEST is archived with the exact file its manifest names");
    }
    Check(fs::is_regular_file(archived / "training.ppokit"), "the training checkpoint of the BEST is archived with it");
    Check(fs::is_regular_file(archived / olderGeneration), "older generations retain their historical extension");
    Check(ReadJson(archived / "retired.json") == retired && !fs::exists(best / "retired.json")
            && !fs::exists(best / retired.at("policy").get<std::string>()),
        "a removed suite cannot bring the previous run's BEST back when it is reintroduced");
    Check(ReadJson(best / "approach.json").at("update") == 1
            && ppokit::artifacts::Sha256OfFile(best / "policy.ppokit") == ReadJson(best / "approach.json").at("sha256"),
        "the fresh run has its own BEST under the fixed names");
    Check(fs::is_regular_file(best / "2v2/champion.json") && fs::is_regular_file(best / "approach_notes.txt")
            && fs::is_regular_file(best / "operator.json") && fs::is_regular_file(best / "approach_1.txt")
            && fs::is_regular_file(best / "retired_0.policy"),
        "native champions, operator notes and files without a digest remain in place even if their name contains an update");
}

/**
 * @brief After the kind of an action changes in task.json (the Studio's Task page), nothing
 *        runs until the actor has a head of that kind and the environment was rebuilt for it.
 */
void ActionKindChange(fs::path const& root)
{
    fs::path const project = MakeProject(root / "action_kind", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Json task = ReadJson(project / "task.json");
    Json& move = task["actions"]["move"];
    move["head"] = "bernoulli";
    move.erase("bounds");
    move.erase("map");
    WriteJson(project / "task.json", task);
    Outcome const formerHead = Run("train --updates 1 --fresh" + at);
    Check(formerHead.code != 0 && Contains(formerHead.output, "the task has no Gaussian action"),
        "an actor that still has the head of the former kind is refused: " + formerHead.output);

    Json network = ReadJson(project / "network.json");
    network["actor"]["nodes"]["policy"]["type"] = "bernoulli_head";
    WriteJson(project / "network.json", network);
    Outcome const formerEnvironment = Run("train --updates 1 --fresh" + at);
    Check(formerEnvironment.code != 0
            && Contains(formerEnvironment.output, "compiled task contract differs from task.json"),
        "an environment built for the former kind is refused: " + formerEnvironment.output);
    Check(!fs::exists(project / "checkpoints" / "latest.ppokit"), "and nothing was trained or saved");
}

/** @brief Sets task.json "contract" of a project (removes it when empty). */
void SetContract(fs::path const& project, std::string const& contract)
{
    Json task = ReadJson(project / "task.json");
    if (contract.empty())
    {
        task.erase("contract");
    }
    else
    {
        task["contract"] = contract;
    }
    WriteJson(project / "task.json", task);
}

/**
 * @brief Checkpoints keep their environment (audit P1-04): the same shapes trained in
 *        another environment are refused, a transfer is explicit, an older checkpoint without
 *        a contract still loads.
 */
void Contracts(fs::path const& root)
{
    fs::path const first = MakeProject(root / "contract_a", 100.0);
    SetContract(first, "plane_a@1");
    Check(Run("train --updates 1 --fresh --project \"" + first.string() + "\"").code == 0, "a project trains");
    Check(ppokit::artifacts::ReadArtifactHeader(first / "checkpoints" / "latest.ppokit").identity.contract
            == "plane_a@1",
        "its checkpoints carry its contract");

    // The same shapes in another environment: its checkpoint copied by mistake is refused.
    fs::path const second = MakeProject(root / "contract_b", 100.0);
    SetContract(second, "plane_b@1");
    fs::create_directories(second / "checkpoints");
    fs::copy_file(first / "checkpoints" / "latest.ppokit", second / "checkpoints" / "latest.ppokit");
    fs::copy_file(first / "checkpoints" / "policy.ppokit", second / "checkpoints" / "policy.ppokit");
    std::string const atSecond = " --project \"" + second.string() + "\"";
    Outcome const resumed = Run("train --updates 1" + atSecond);
    Check(resumed.code != 0 && Contains(resumed.output, "trained in the environment 'plane_a@1'")
            && Contains(resumed.output, "ppokit-run transfer"),
        "train refuses a checkpoint of another environment: " + resumed.output);
    Outcome const played = Run("play --episodes 1" + atSecond);
    Check(played.code != 0 && Contains(played.output, "plane_a@1"), "play refuses it too: " + played.output);

    // An explicit transfer: never over an existing checkpoint, then the project's own.
    Outcome const refused = Run("transfer --from \"" + (first / "checkpoints" / "latest.ppokit").string() + "\"" + atSecond);
    Check(refused.code != 0 && Contains(refused.output, "nothing is overwritten"),
        "transfer never overwrites: " + refused.output);
    fs::remove(second / "checkpoints" / "latest.ppokit");
    fs::remove(second / "checkpoints" / "policy.ppokit");
    Outcome const transferred =
        Run("transfer --from \"" + (first / "checkpoints" / "latest.ppokit").string() + "\"" + atSecond);
    Check(transferred.code == 0 && Contains(transferred.output, "for the environment 'plane_b@1'"),
        "transfer starts the project from the checkpoint of another environment: " + transferred.output);
    Check(CheckpointBody(first / "checkpoints/latest.ppokit") == CheckpointBody(second / "checkpoints/latest.ppokit"),
        "transferring the checkpoint preserves the original payload byte for byte");
    Check(Run("train --updates 1" + atSecond).code == 0
            && ppokit::artifacts::ReadArtifactHeader(second / "checkpoints" / "latest.ppokit").identity.contract
                == "plane_b@1",
        "and the project trains on from it, under its contract");

    // A checkpoint written before contracts existed: nothing tells its environment.
    fs::path const third = MakeProject(root / "contract_none", 100.0);
    Check(Run("train --updates 1 --fresh --project \"" + third.string() + "\"").code == 0, "a task without contract");
    SetContract(third, "plane_c@1");
    Check(Run("train --updates 1 --project \"" + third.string() + "\"").code == 0,
        "a checkpoint without a contract still loads in a project with one");
}

/**
 * @brief The team_line project: three agent rows, two agents present (one leaves during
 *        each episode), its networks only in the team DLL (no network.json), one suite.
 * @param maximumAgents task.json "agents" max (3 matches the DLLs).
 */
fs::path MakeTeamProject(fs::path const& folder, std::size_t maximumAgents)
{
    fs::create_directories(folder);
    Json task = ReadJson(PPOKIT_TEAM_LINE_TASK);
    task["agents"]["max"] = maximumAgents;
    WriteJson(folder / "task.json", task);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "team_line";
    project["libraries"] = {{"environment", PPOKIT_TEAM_LINE_ENVIRONMENT}, {"network", PPOKIT_TEAM_LINE_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = "line";
    suite["seeds"] = {{"first", 11}, {"count", 2}};
    suite["episodes"] = 2;
    // begin_step comes before every step but an episode's first: "begun" is 0 in every episode.
    suite["gates"] = {{"reached.rate", ">= 0"}, {"begun.mean", "<= 0"}};
    suite["during_training"] = {{"every_updates", 2}};
    suite["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}}});
    fs::create_directories(folder / "eval");
    WriteJson(folder / "eval" / "line.json", suite);
    return folder;
}

/** @brief First word and update count of a team_line state file. */
std::pair<std::string, std::uint64_t> ReadTeamState(fs::path const& file)
{
    std::ifstream in(file);
    std::string tag;
    double gain = 0.0;
    std::uint64_t updates = 0;
    in >> tag >> gain >> updates;
    return {tag, updates};
}

/** @brief ppokit-run with a team: training (saves between rollouts only), resume, campaigns, eval, play. */
void Team(fs::path const& root)
{
    fs::path const project = MakeTeamProject(root / "team", 3);
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const trained = Run("train --updates 3 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "update 3/3")
            && Contains(trained.output, "evaluation 'line' at update 2: 4 episodes, passed"),
        "ppokit-run trains a team and runs its campaigns: " + trained.output);
    if (trained.code != 0) return;
    auto const [trainingTag, trainingUpdates] = ReadTeamState(project / "checkpoints" / "latest.ppokit");
    auto const [policyTag, policyUpdates] = ReadTeamState(project / "checkpoints" / "policy.ppokit");
    Check(trainingTag == "team_line_training" && trainingUpdates == 3 && policyTag == "team_line_policy"
            && policyUpdates == 3,
        "the team DLL saved its training state and policy in its own format at update 3");
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    std::size_t episodes = 0;
    bool sawBoundedReturn = false;
    for (auto const& update : log.updates)
    {
        episodes += update.rewards.episodes;
        if (update.rewards.episodes && update.rewards.channels.size() == 2)
        {
            auto const channelSum = update.rewards.channels[0].episodeMean + update.rewards.channels[1].episodeMean;
            sawBoundedReturn = sawBoundedReturn || std::abs(channelSum - update.rewards.episodeReturnMean) > 1e-6;
        }
    }
    Check(sawBoundedReturn, "the CLI journals the bounded team-line reward fed to the learner");
    Check(log.updates.size() == 3 && log.header.channels.size() == 2 && episodes > 0 && log.evaluations.size() == 2
            && log.evaluations[0].promoted,
        "the journal has the team's updates, episodes and campaigns, the first one the BEST");
    bool teamMetrics = false;
    for (auto const& [name, value] : log.updates[0].ppo)
    {
        teamMetrics = teamMetrics || (name == "learnable_rows" && value == 16.0);
    }
    bool teamSettings = false;
    for (auto const& [name, value] : log.header.settings)
    {
        teamSettings = teamSettings || (name == "gamma" && value == 0.5);
    }
    Check(teamMetrics && teamSettings, "the journal has the team learner's own metrics and settings");
    Check(log.probes.size() == 2 && log.probes[0].update == 2 && log.probes[0].network == "actor"
            && log.probes[1].network == "critic" && log.probes[0].blocks.size() == 1,
        "the journal has the probes of the updates the team learner probed");

    Outcome const resumed = Run("train --resume --updates 1" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "update 4/4"),
        "a team's training resumes: " + resumed.output);
    Outcome const until = Run("train --until-update 5" + at);
    Check(until.code == 0 && Contains(until.output, "update 5/5") && !Contains(until.output, "update 6"),
        "--until-update trains up to an absolute update: " + until.output);
    Outcome const reached = Run("train --until-update 5" + at);
    Check(reached.code == 0 && !Contains(reached.output, "update 6"), "--until-update past the target trains no more");

    Outcome const evaluated = Run("eval" + at);
    Check(evaluated.code == 0 && Contains(evaluated.output, "evaluation 'line' at update 5: 4 episodes, passed")
            && fs::exists(project / "checkpoints" / "evaluation_line.json"),
        "eval plays the team policy, whose file is the DLL's own: " + evaluated.output);

    Outcome const played = Run("play --episodes 2 --best" + at);
    Check(played.code == 0 && Contains(played.output, "BEST of 'line'") && Contains(played.output, "episode 2:"),
        "play --best plays the team's BEST policy: " + played.output);

    // A policy file of the project's own, e.g. a production policy kept apart.
    fs::copy_file(project / "checkpoints" / "policy.ppokit", project / "production_policy.txt");
    Outcome const production = Run("eval --policy production_policy.txt" + at);
    Check(production.code == 0 && Contains(production.output, "evaluation 'line': 4 episodes"),
        "eval --policy evaluates a policy file named relative to the project: " + production.output);
    Outcome const both = Run("play --best --policy production_policy.txt" + at);
    Check(both.code == 2 && Contains(both.output, "select one of"), "--best and --policy together are refused");

    fs::path const changed = MakeTeamProject(root / "team_contract", 3);
    Json changedTask = ReadJson(changed / "task.json");
    changedTask["actions"]["move"]["bounds"] = {-0.5, 1.0};
    WriteJson(changed / "task.json", changedTask);
    Outcome const wrongContract = Run("train --updates 1 --project \"" + changed.string() + "\"");
    Check(wrongContract.code == 1 && Contains(wrongContract.output, "compiled task contract differs")
        && !fs::exists(changed / "checkpoints"), "same-sized incompatible task is refused before training");

    fs::path const mismatch = MakeTeamProject(root / "team_mismatch", 2);
    Outcome const refused = Run("train --updates 1 --project \"" + mismatch.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "same sizes or agents"),
        "a task.json with another number of agents than the DLLs is refused: " + refused.output);
}

/** @brief A stage of the team_line curriculum: `present` agents at the start of its episodes. */
Json TeamStage(std::string const& name, std::size_t present, Json const& promotion)
{
    return Json{{"name", name}, {"payload", {{"present", present}}}, {"promotion", promotion}};
}

/**
 * @brief A curriculum stage that changes the team between two rollouts, as the BlueDefense
 *        stages do: the environment starts a new episode and the team learner is told, whether
 *        the stage changes at an update (budget) or after an evaluation campaign (promotion).
 * @details The team_line environment refuses a step after a stage without a new episode, and
 * its learner refuses a decision that is not the one it observed unless the episode restarted:
 * either omission fails the run.
 */
void TeamCurriculumChangesTheTeam(fs::path const& root)
{
    // At an update: two agents, then one (the team shrinks), then three (it grows).
    fs::path const budgeted = MakeTeamProject(root / "team_budget_curriculum", 3);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget = Run("train --until-curriculum --fresh --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'solo'")
            && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team trains across update-budget stages of other team sizes: " + byBudget.output);
    if (byBudget.code == 0)
    {
        // Episodes cut by a stage change count for none: every journaled episode is a whole one.
        ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(budgeted / "checkpoints" / "metrics.jsonl");
        Check(log.updates.size() == 6, "the journal has the six updates of the three stages");
    }

    // After a campaign: one agent, then three.
    fs::path const promoted = MakeTeamProject(root / "team_evaluation_curriculum", 3);
    Json const evaluation{{"source", "evaluation"}, {"suite", "line"}, {"threshold", 1.0}};
    WriteCurriculum(promoted, Json::array({TeamStage("solo", 1, evaluation), TeamStage("trio", 3, evaluation)}));
    std::string const at = " --project \"" + promoted.string() + "\"";
    Outcome const oneStage = Run("train --fresh --curriculum-stage solo --one-curriculum-stage" + at);
    Json const status = ReadJson(promoted / "checkpoints" / "curriculum-status.json");
    Check(oneStage.code == 0 && Contains(oneStage.output, "The selected curriculum stage passed at update 2")
            && status.at("stage") == "trio" && PublishedCurriculum(promoted).at("stage") == "trio",
        "a promotion by evaluation is published with its status: " + oneStage.output);
    Outcome const byEvaluation = Run("train --until-curriculum --fresh" + at);
    Check(byEvaluation.code == 0 && Contains(byEvaluation.output, "Promoted by independent evaluation")
            && Contains(byEvaluation.output, "update 4/")
            && Contains(byEvaluation.output, "curriculum ended the training at update 4")
            && ReadJson(promoted / "checkpoints" / "curriculum-status.json").at("completed") == true,
        "a team goes on training after a promotion by evaluation changed its size: " + byEvaluation.output);
}

/**
 * @brief eval --replay records the world groups of every step of the campaign beside its
 *        report; without the option nothing is written, and a task without world is refused.
 */
void EvaluationReplay(fs::path const& root)
{
    fs::path const project = MakeProject(root / "replay", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --fresh --updates 2" + at).code == 0, "the reach project trains");
    fs::path const file = project / "checkpoints" / "evaluation_smoke.ppkr";
    Outcome const plain = Run("eval --suite smoke" + at);
    Check((plain.code == 0 || plain.code == 3) && !fs::exists(file), "without --replay no replay is written");
    Outcome const recorded = Run("eval --suite smoke --replay" + at);
    Check((recorded.code == 0 || recorded.code == 3) && Contains(recorded.output, "Replay of")
            && fs::exists(file),
        "eval --replay writes the replay beside the report: " + recorded.output);
    if (fs::exists(file))
    {
        std::vector<ppokit::view::ReplayFrame> const frames = ppokit::view::ReadReplay(file);
        Json const report = ReadJson(project / "checkpoints" / "evaluation_smoke.json");
        std::size_t steps = 0;
        for (Json const& episode : report.at("episodes")) steps += episode.at("length").get<std::size_t>();
        std::size_t const episodes = report.at("episodes").size();
        Check(!frames.empty() && frames.size() == steps + episodes,
            "the replay holds the first state and every step of every episode");
        Check(frames.front().episode == 0 && frames.front().step == 0 && frames.back().episode == episodes - 1,
            "frames name their episode and their step");
        std::vector<unsigned char> bytes;
        frames.back().Unpack(bytes);
        auto const frame = ppokit::view::ReadFrame(bytes.data(), bytes.size());
        Check(frame && frame->agents == 1 && frame->ports.size() == 2 && frame->ports[0].name == "agent"
                && frame->ports[1].name == "target" && frame->ports[1].size == 2,
            "a frame carries the world groups of task.json under their names");
    }
    Outcome const elsewhere = Run("play --episodes 1 --replay" + at);
    Check(elsewhere.code == 2 && Contains(elsewhere.output, "--replay applies only to eval"),
        "--replay is an option of eval: " + elsewhere.output);
    // The team_line task declares no world: there is nothing to record.
    fs::path const team = MakeTeamProject(root / "replay_without_world", 3);
    std::string const teamAt = " --project \"" + team.string() + "\"";
    Check(Run("train --fresh --updates 2" + teamAt).code == 0, "the team project trains");
    Outcome const noWorld = Run("eval --replay" + teamAt);
    Check(noWorld.code == 2 && Contains(noWorld.output, "this task declares none"),
        "a task without world section cannot be replayed: " + noWorld.output);
}

/**
 * @brief play and eval play the stage they are asked (--curriculum-stage NAME), whatever the
 *        stage the training run stands at; the other curriculum options stay training options.
 */
void PlayAndEvalAtAStage(fs::path const& root)
{
    fs::path const project = MakeTeamProject(root / "team_stage_selection", 3);
    Json const budget{{"source", "updates"}, {"updates", 1000}};
    // The last stage asks for more agents than the environment holds: it refuses it by name.
    WriteCurriculum(project, Json::array({TeamStage("solo", 1, budget), TeamStage("trio", 3, budget),
        TeamStage("crowd", 99, budget)}));
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 2" + at);
    Check(trained.code == 0 && PublishedCurriculum(project).at("stage") == "solo",
        "the training run stands at its first stage: " + trained.output);
    Outcome const played = Run("play --episodes 1 --curriculum-stage trio" + at);
    Check(played.code == 0 && Contains(played.output, "Curriculum stage 'trio' selected")
            && Contains(played.output, "mean return over 1 episodes"),
        "play plays the stage it is asked: " + played.output);
    Outcome const evaluated = Run("eval --curriculum-stage trio" + at);
    Check((evaluated.code == 0 || evaluated.code == 3) && Contains(evaluated.output, "Curriculum stage 'trio' selected")
            && Contains(evaluated.output, "4 episodes"),
        "eval plays its campaign at the stage it is asked: " + evaluated.output);
    Check(PublishedCurriculum(project).at("stage") == "solo", "playing a stage leaves the training run where it stands");
    Outcome const refused = Run("play --episodes 1 --curriculum-stage crowd" + at);
    Check(refused.code != 0 && Contains(refused.output, "crowd"),
        "the stage reaches the environment, which refuses a payload it cannot play: " + refused.output);
    Outcome const unknown = Run("eval --curriculum-stage nowhere" + at);
    Check(unknown.code == 2 && Contains(unknown.output, "unknown --curriculum-stage 'nowhere'"),
        "an unknown stage is refused by name: " + unknown.output);
    Outcome const trainingOption = Run("play --until-curriculum" + at);
    Check(trainingOption.code == 2 && Contains(trainingOption.output, "curriculum options apply only to train"),
        "the other curriculum options still apply only to train: " + trainingOption.output);
    // Without a curriculum the option has nothing to read.
    fs::path const plain = MakeTeamProject(root / "team_without_curriculum", 3);
    std::string const plainAt = " --project \"" + plain.string() + "\"";
    Check(Run("train --fresh --updates 2" + plainAt).code == 0, "a project without curriculum trains");
    Outcome const noCurriculum = Run("play --episodes 1 --curriculum-stage solo" + plainAt);
    Check(noCurriculum.code == 2 && Contains(noCurriculum.output, "needs a curriculum declared by project.json"),
        "without a declared curriculum the option is refused: " + noCurriculum.output);
}

/** @brief The reach project of MakeProject, collecting from `environments` environments of `library`. */
fs::path MakeEnvironmentsProject(fs::path const& folder, std::size_t environments,
    std::string const& library = PPOKIT_REACH_ENVIRONMENT)
{
    fs::path const project = MakeProject(folder, 100.0);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["environments"] = environments;
    WriteJson(project / "training.json", training);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = library;
    WriteJson(project / "project.json", manifest);
    return project;
}

/** @brief A checkpoint without what differs from one run to the next: the creation time of its header. */
std::string CheckpointWithoutDate(fs::path const& path)
{
    auto header = ppokit::artifacts::ReadArtifactHeader(path);
    header.created.clear();
    return ppokit::artifacts::HeaderLine(header) + CheckpointBody(path);
}

/** @brief The events of a run journal without their wall-clock time. */
std::vector<std::string> JournalEvents(fs::path const& project)
{
    std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
    std::vector<std::string> events;
    for (std::string line; std::getline(journal, line);)
    {
        Json event = Json::parse(line);
        event.erase("elapsed_s");
        events.push_back(event.dump());
    }
    return events;
}

/**
 * @brief Whether two training runs produced the same thing: learner and policy (weights,
 *        optimizers, generator, update count), published state and reward weights, journal.
 */
bool SameRun(fs::path const& first, fs::path const& second)
{
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        if (CheckpointWithoutDate(first / "checkpoints" / file) != CheckpointWithoutDate(second / "checkpoints" / file))
            return false;
    }
    Json const published = ReadJson(first / "checkpoints" / "generation.json");
    Json const other = ReadJson(second / "checkpoints" / "generation.json");
    return published.at("state") == other.at("state") && published.at("reward_weights") == other.at("reward_weights")
        && published.at("update") == other.at("update") && JournalEvents(first) == JournalEvents(second);
}

/** @brief The trained episodes each environment of the published state counts (the reach test environment's state). */
std::vector<unsigned long long> PublishedEpisodes(fs::path const& project)
{
    Json const state = PublishedState(project);
    std::vector<unsigned long long> episodes{std::stoull(state.at("environment").get<std::string>())};
    if (state.contains("other_environments"))
    {
        for (Json const& other : state.at("other_environments"))
            episodes.push_back(std::stoull(other.get<std::string>()));
    }
    return episodes;
}

/**
 * @brief Several environments stepped together: the threads change nothing, an environment
 *        library that does not declare parallel instances takes turns, and a rollout the
 *        environments cannot share equally is refused before anything runs.
 */
void SeveralEnvironmentsThreads(fs::path const& root)
{
    fs::path const oneThread = MakeEnvironmentsProject(root / "environments-1-thread", 4);
    fs::path const threads = MakeEnvironmentsProject(root / "environments-3-threads", 4);
    fs::path const serial =
        MakeEnvironmentsProject(root / "environments-serial", 4, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    Outcome const first = Run("train --updates 6 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 6 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Outcome const third = Run("train --updates 6 --fresh --threads 3 --project \"" + serial.string() + "\"");
    Check(first.code == 0 && Contains(first.output, "Collecting from 4 environments on 1 thread.")
            && Contains(first.output, "update 6/6"),
        "four environments on one thread train: " + first.output);
    Check(second.code == 0 && Contains(second.output, "Collecting from 4 environments on 3 threads."),
        "four environments on three threads train: " + second.output);
    Check(third.code == 0 && Contains(third.output, "Collecting from 4 environments on 1 thread.")
            && Contains(third.output, "does not declare parallel instances"),
        "environments that do not declare parallel instances step one after the other: " + third.output);
    if (first.code != 0 || second.code != 0 || third.code != 0) return;
    Check(SameRun(oneThread, threads), "the number of threads changes no weight, state or journal value");
    Check(SameRun(oneThread, serial), "environments that take turns give the same run as on threads");
    auto const log = ppokit::runtime::LoadRunLog(oneThread / "checkpoints" / "metrics.jsonl");
    bool journaled = false;
    for (auto const& [name, value] : log.header.settings)
    {
        journaled = journaled || (name == "environments" && value == 4.0);
    }
    Check(journaled && log.updates.size() == 6 && log.updates.front().rewards.steps == 512,
        "the journal says how many environments collected, and an update still has the rollout's steps");
    auto const episodes = PublishedEpisodes(oneThread);
    Check(episodes.size() == 4 && std::all_of(episodes.begin(), episodes.end(), [](auto count) { return count > 0; }),
        "the published state keeps the training state of every environment");

    // "auto" needs no option: it times the first steps and takes threads only when they pay.
    // (A machine of one processor has nothing to choose: one thread from the start.)
    fs::path const automatic = MakeEnvironmentsProject(root / "environments-auto", 4);
    Outcome const fourth = Run("train --updates 6 --fresh --threads auto --project \"" + automatic.string() + "\"");
    Check(fourth.code == 0 && SameRun(oneThread, automatic), "--threads auto gives the same run: " + fourth.output);
    bool const oneProcessor = Contains(fourth.output, "Collecting from 4 environments on 1 thread.\n");
    Check(oneProcessor || Contains(fourth.output, "Collection stays on one thread"),
        "steps that cost next to nothing stay on one thread: " + fourth.output);
    fs::path const slow = MakeEnvironmentsProject(root / "environments-auto-slow", 4);
    fs::path const slowOneThread = MakeEnvironmentsProject(root / "environments-slow-1-thread", 4);
    for (fs::path const& project : {slow, slowOneThread}) std::ofstream(project / "slow-step.fixture") << "";
    Outcome const fifth = Run("train --updates 2 --fresh --project \"" + slow.string() + "\"");
    Outcome const sixth = Run("train --updates 2 --fresh --threads 1 --project \"" + slowOneThread.string() + "\"");
    Check(fifth.code == 0 && (oneProcessor || Contains(fifth.output, "Collection goes on on ")),
        "steps that cost enough take the threads after the first ones: " + fifth.output);
    Check(sixth.code == 0 && SameRun(slow, slowOneThread),
        "taking the threads during the run changes nothing in it: " + fifth.output);
    Check(Run("play --threads 2 --project \"" + automatic.string() + "\"").code == 2,
        "--threads is a training option");

    fs::path const uneven = MakeEnvironmentsProject(root / "environments-uneven", 3);
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + uneven.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "3 environments cannot share 512 rollout steps equally")
            && Contains(refused.output, "rollout_steps 510 or 513")
            && !fs::exists(uneven / "checkpoints" / "latest.ppokit"),
        "a rollout the environments cannot share equally is refused with the nearest ones: " + refused.output);
}

/** @brief A run of one environment writes what it always did: no trace of several environments. */
void OneEnvironmentIsUnchanged(fs::path const& root)
{
    fs::path const implicit = MakeProject(root / "environments-implicit", 100.0);
    fs::path const explicitOne = MakeEnvironmentsProject(root / "environments-explicit-one", 1);
    Outcome const first = Run("train --updates 4 --fresh --project \"" + implicit.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 4 --project \"" + explicitOne.string() + "\"");
    Check(first.code == 0 && second.code == 0 && !Contains(first.output, "Collecting from")
            && !Contains(second.output, "Collecting from"),
        "one environment says nothing of threads: " + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(implicit, explicitOne),
        "\"environments\": 1 is the run without the setting, whatever --threads says");
    Check(!PublishedState(implicit).contains("other_environments"),
        "the published state of one environment has no other environment");
    auto const log = ppokit::runtime::LoadRunLog(implicit / "checkpoints" / "metrics.jsonl");
    bool journaled = false;
    for (auto const& setting : log.header.settings) journaled = journaled || setting.first == "environments";
    Check(!journaled, "the journal of one environment has the settings it always had");
}

/**
 * @brief Resuming with several environments: each one gets its state back; a checkpoint of
 *        a single environment gives it to the first, and the others start afresh; fewer
 *        environments than saved drop the last ones.
 */
void SeveralEnvironmentsResume(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "environments-resume", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const setEnvironments = [&project](std::size_t environments) {
        Json training = ReadJson(project / "training.json");
        training["ppo"]["environments"] = environments;
        WriteJson(project / "training.json", training);
    };
    Check(Run("train --updates 2 --fresh" + at).code == 0, "a run of one environment trains");
    auto const single = PublishedEpisodes(project);
    setEnvironments(4);
    // What the journal's header says of the environments (0: nothing, a run of one).
    auto const journaled = [&project] {
        double environments = 0.0;
        auto const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
        for (auto const& [name, value] : log.header.settings)
        {
            if (name == "environments") environments = value;
        }
        return environments;
    };
    Check(journaled() == 0.0, "the journal of one environment does not mention environments");
    Outcome const widened = Run("train --updates 2" + at);
    auto const four = PublishedEpisodes(project);
    Check(journaled() == 4.0
            && ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl").updates.size() == 4,
        "the resumed journal keeps its history and says how many environments now collect");
    Check(widened.code == 0 && Contains(widened.output, "Resuming from") && single.size() == 1 && four.size() == 4
            && four[0] > single[0] && four[1] < four[0] && four[1] > 0,
        "a single-environment checkpoint resumes with four: the first continues its state, the others start theirs: "
            + widened.output);
    Outcome const continued = Run("train --updates 2" + at);
    auto const later = PublishedEpisodes(project);
    bool grew = continued.code == 0 && later.size() == 4;
    for (std::size_t index = 0; grew && index < 4; ++index) grew = later[index] > four[index];
    Check(grew && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 6,
        "four environments resume each with its own state: " + continued.output);
    setEnvironments(2);
    Outcome const narrowed = Run("train --updates 1" + at);
    auto const two = PublishedEpisodes(project);
    Check(narrowed.code == 0 && two.size() == 2 && two[0] > later[0] && two[1] > later[1] && journaled() == 2.0,
        "fewer environments keep the states of the first ones: " + narrowed.output);
    setEnvironments(1);
    Outcome const back = Run("train --updates 1" + at);
    Check(back.code == 0 && !PublishedState(project).contains("other_environments")
            && PublishedEpisodes(project)[0] > two[0] && journaled() == 0.0,
        "back to one environment, the state is a single environment's again: " + back.output);
}

/** @brief An environment that fails during a step ends the run with its reason, on one thread or several. */
void SeveralEnvironmentsFailure(fs::path const& root)
{
    for (char const* threads : {"1", "3"})
    {
        fs::path const project = MakeEnvironmentsProject(root / (std::string("environments-failure-") + threads), 4);
        if (!(std::ofstream(project / "fail-step.fixture") << 5))
            throw std::runtime_error("cannot write the failing step fixture");
        Outcome const failed = Run(std::string("train --updates 2 --fresh --threads ") + threads + " --project \""
            + project.string() + "\"");
        Check(failed.code == 1 && Contains(failed.output, "the reach environment fails at step 5")
                && !fs::exists(project / "checkpoints" / "latest.ppokit"),
            std::string("a step that fails ends the run with its reason (threads ") + threads + "): " + failed.output);
    }
}

/**
 * @brief The curriculum with several environments. A promotion decided when an episode ends
 *        reaches each other environment at the end of its own episode, and those episodes,
 *        begun under the former stage, do not count for the new one.
 */
void SeveralEnvironmentsCurriculum(fs::path const& root)
{
    constexpr std::size_t FirstWindow = 5;
    Json const stages = Json::array({
        {{"name", "first"}, {"payload", Json::object()},
            {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", FirstWindow}, {"threshold", 0.0}}}},
        {{"name", "second"}, {"payload", Json::object()},
            {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", 100000}, {"threshold", 1.0}}}}});
    // Episodes of the journal, and those the second stage counted, for one and for four environments.
    std::size_t counted[2] = {0, 0};
    std::size_t completed[2] = {0, 0};
    fs::path projects[2];
    for (std::size_t index = 0; index < 2; ++index)
    {
        projects[index] = MakeEnvironmentsProject(root / (index == 0 ? "curriculum-one" : "curriculum-four"),
            index == 0 ? 1 : 4);
        WriteCurriculum(projects[index], stages);
        Outcome const trained = Run("train --updates 4 --fresh --project \"" + projects[index].string() + "\"");
        Check(trained.code == 0 && Contains(trained.output, "Promoted after 5 eligible episodes"),
            "the episodes of the environments promote the stage: " + trained.output);
        if (trained.code != 0) return;
        Json const curriculum = PublishedCurriculum(projects[index]);
        Check(curriculum.at("stage") == "second", "the second stage is the one in force");
        counted[index] = curriculum.at("episodes").get<std::size_t>();
        auto const log = ppokit::runtime::LoadRunLog(projects[index] / "checkpoints" / "metrics.jsonl");
        for (auto const& update : log.updates)
            completed[index] += update.rewards.episodes;
    }
    Check(counted[0] == completed[0] - FirstWindow,
        "one environment: every episode after the promotion counts for the new stage");
    // The three other environments were in an episode begun under the first stage: those do not count.
    Check(counted[1] < completed[1] - FirstWindow && counted[1] + 3 >= completed[1] - FirstWindow,
        "four environments: the episodes begun under the former stage do not count for the new one ("
            + std::to_string(counted[1]) + " of " + std::to_string(completed[1]) + ")");
    fs::path const threads = MakeEnvironmentsProject(root / "curriculum-four-threads", 4);
    WriteCurriculum(threads, stages);
    Outcome const again = Run("train --updates 4 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Check(again.code == 0 && SameRun(projects[1], threads),
        "the curriculum advances the same way on several threads: " + again.output);
}

/**
 * @brief The observers watch one environment and only watch: a run is the same with or
 *        without them, and whichever environment the Studio chooses, even while paused.
 */
void SeveralEnvironmentsObservers(fs::path const& root)
{
    fs::path const watched = MakeEnvironmentsProject(root / "environments-watched", 4);
    fs::path const unwatched = MakeEnvironmentsProject(root / "environments-unwatched", 4);
    Json network = ReadJson(unwatched / "network.json");
    network.erase("observers");
    network.erase("components");
    WriteJson(unwatched / "network.json", network);
    Outcome const first = Run("train --updates 4 --fresh --project \"" + watched.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --project \"" + unwatched.string() + "\"");
    Check(first.code == 0 && second.code == 0,
        "runs with and without observers train: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(watched, unwatched), "a run is the same with its observers attached or without any");

    // The Studio chooses environment 2 while the run is paused at its first step, then lets it go on.
    fs::path const chosen = MakeEnvironmentsProject(root / "environments-chosen", 4);
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 4 --fresh --control " + supervisor.Endpoint() + " --project \"" + chosen.string()
            + "\"");
    });
    Check(supervisor.Request(ppokit::ipc::Command::Pause), "pause can be queued before the run starts");
    bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; });
    Check(paused, "the run pauses before its first collection step");
    auto const applied = [&supervisor](ppokit::ipc::Command command, ppokit::ipc::CommandState state) {
        auto const result = supervisor.LastCommandResult();
        return result && result->command == command && result->state == state;
    };
    bool const waited = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Pause, ppokit::ipc::CommandState::Applied);
    });
    Check(waited && !supervisor.Request(ppokit::ipc::Command::Observe),
        "Observe needs its environment: the plain request is refused");
    Check(supervisor.Observe(9), "an Observe request is queued");
    bool const rejected = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Observe, ppokit::ipc::CommandState::Rejected);
    });
    Check(rejected && Contains(supervisor.LastCommandResult()->message, "4 environment(s)"),
        "an environment the run does not have is refused with their number");
    Check(supervisor.Observe(2), "another Observe request is queued");
    bool const observed = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Observe, ppokit::ipc::CommandState::Applied);
    });
    supervisor.Tick();
    Check(observed && supervisor.LastState() == ppokit::ipc::State::Paused,
        "choosing the watched environment is applied and leaves the run paused");
    supervisor.Request(ppokit::ipc::Command::Resume);
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "the resumed run finishes");
    Outcome const third = child.get();
    Check(third.code == 0 && Contains(third.output, "The observers now watch environment 2."),
        "the run follows the chosen environment: " + third.output);
    if (third.code != 0) return;
    // The learner and the published state tell whether watching changed the training.
    bool sameLearner = true;
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        sameLearner = sameLearner && CheckpointWithoutDate(watched / "checkpoints" / file)
                                         == CheckpointWithoutDate(chosen / "checkpoints" / file);
    }
    Check(sameLearner && ReadJson(watched / "checkpoints" / "generation.json").at("state")
            == ReadJson(chosen / "checkpoints" / "generation.json").at("state"),
        "watching another environment changes nothing in the training");
}

/**
 * @brief Environments of a library that does not declare parallel instances may share state:
 *        they are called in the same order whether observers watch one of them or not.
 */
void SeveralEnvironmentsTakeTurns(fs::path const& root)
{
    fs::path const watched =
        MakeEnvironmentsProject(root / "environments-turns-watched", 2, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    fs::path const unwatched =
        MakeEnvironmentsProject(root / "environments-turns-unwatched", 2, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    Json network = ReadJson(unwatched / "network.json");
    network.erase("observers");
    network.erase("components");
    WriteJson(unwatched / "network.json", network);
    auto const calls = [](fs::path const& project) {
        std::ifstream file(project / "calls.txt");
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };
    for (fs::path const& project : {watched, unwatched})
    {
        std::ofstream(project / "call-order.fixture") << "";
        Outcome const run = Run("train --updates 2 --fresh --project \"" + project.string() + "\"");
        Check(run.code == 0, "environments that take turns train: " + run.output);
    }
    std::string const order = calls(watched);
    Check(order.rfind("0 step\n1 step\n0 begin\n1 begin\n", 0) == 0,
        "environments that take turns all step, then all prepare their next step: " + order.substr(0, 60));
    Check(!order.empty() && order == calls(unwatched),
        "the order of their calls does not depend on the observers");
}

/** @brief A paused run of several environments stops cleanly and publishes every environment's state. */
void SeveralEnvironmentsStop(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "environments-stop", 4);
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --fresh --threads 3 --control " + supervisor.Endpoint() + " --project \""
            + project.string() + "\"");
    });
    // Let it collect and update for a while, then pause it between two steps and stop it.
    bool const running = PollUntil(supervisor, [&] {
        return supervisor.Connected() && supervisor.LastState() == ppokit::ipc::State::Running
            && fs::exists(project / "checkpoints" / "generation.json");
    }, std::chrono::seconds(60));
    Check(running, "the run of four environments trains under supervision");
    supervisor.Request(ppokit::ipc::Command::Pause);
    bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; },
        std::chrono::seconds(60));
    Check(paused, "the run pauses between two steps of its environments");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "stop during pause ends the run");
    Outcome const stopped = child.get();
    Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at update"),
        "a stopped run of several environments saves and exits: " + stopped.output);
    if (stopped.code != 0) return;
    auto const header = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit");
    Check(header.updates >= 1 && ReadJson(project / "checkpoints" / "generation.json").at("update") == header.updates
            && PublishedEpisodes(project).size() == 4,
        "the checkpoint of the stop is a complete update with the state of every environment");
    Outcome const resumed = Run("train --updates 1 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from"), "the stopped run resumes: " + resumed.output);
}

/** @brief The team_line task with a centralized critic, trained by the PPOKit graph networks (MAPPO). */
fs::path MakeTeamGraphProject(fs::path const& folder, std::size_t environments)
{
    fs::create_directories(folder);
    fs::path const fixture(PPOKIT_TEAM_LINE_GRAPH_PROJECT);
    for (char const* file : {"task.json", "network.json"})
        fs::copy_file(fixture / file, folder / file, fs::copy_options::overwrite_existing);
    Json training = ReadJson(fixture / "training.json");
    training["ppo"]["environments"] = environments;
    WriteJson(folder / "training.json", training);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "team_line_graph";
    project["libraries"] = {{"environment", PPOKIT_TEAM_LINE_GRAPH_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    return folder;
}

/** @brief Sets the weight task.json gives Progress, the first reward channel of the reach and team_line tasks. */
void SetProgressWeight(fs::path const& project, double weight)
{
    Json task = ReadJson(project / "task.json");
    task["rewards"]["Progress"]["weight"] = weight;
    WriteJson(project / "task.json", task);
}

/** @brief The rewards of update `update` in the project's journal. */
ppokit::runtime::RewardSummary RewardsOfUpdate(fs::path const& project, std::uint64_t update)
{
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    for (ppokit::runtime::UpdateRecord const& record : log.updates)
    {
        if (record.update == update) return record.rewards;
    }
    throw std::runtime_error("the journal has no update " + std::to_string(update));
}

/** @brief Equal up to the rounding of a few sums. */
bool Close(double left, double right)
{
    return std::abs(left - right) <= 1e-9 * std::max({1.0, std::abs(left), std::abs(right)});
}

/**
 * @brief task.json is the only source of the reward weights, for a learner of one agent (PPO,
 *        the reach project) and for a team (MAPPO, the team_line project with the PPOKit graph
 *        networks) alike: a run that starts, a run that resumes, an evaluation and a play all
 *        take its weights, and the ones recorded with a checkpoint are shown when they differ,
 *        never restored.
 * @param make Makes the project of one of the two learners in a folder, with a suite "campaign".
 * @param summedReward Whether the learner's reward is the sum of the channels (reach); the
 *        team_line environment bounds that sum.
 * @details Progress, the first channel of both tasks, goes from 0.2 to 0.1 in task.json after
 * two updates. Two projects make the same start: `changed` then resumes with the edited
 * task.json and no option, `kept` resumes as it is. The dynamics do not depend on the weights,
 * so update 3 collects the same steps in both: only what Progress pays differs.
 */
template<class MakeProjectIn>
void TaskWeightsRule(fs::path const& root, std::string const& learner, MakeProjectIn make, bool summedReward)
{
    // Static: the lambdas below read them without a capture, which MSVC requires otherwise.
    static constexpr double SavedWeight = 0.2;
    static constexpr double TaskWeight = 0.1;
    static constexpr double LaterWeight = 0.05;
    static constexpr std::size_t Progress = 0;
    std::string const sameWeights = "Reward weights (task.json):\n  Progress ";
    std::string const changedWeights =
        "Reward weights (task.json), 1 changed since the checkpoint was saved (its weights are not restored):\n  Progress ";
    auto const weightOf = [](fs::path const& project) {
        return ReadJson(project / "checkpoints" / "generation.json").at("reward_weights").at(Progress).get<double>();
    };
    auto const changes = [](fs::path const& project) {
        return ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl").weightChanges;
    };
    auto const paysOnce = [](fs::path const& project, std::uint64_t update, double weight) {
        ppokit::runtime::ChannelSummary const channel = RewardsOfUpdate(project, update).channels.at(Progress);
        return channel.stepMean != 0.0 && Close(channel.weightedStepMean, weight * channel.stepMean);
    };

    fs::path const changed = make(root / (learner + "-weights-changed"));
    fs::path const kept = make(root / (learner + "-weights-kept"));
    for (fs::path const* project : {&changed, &kept})
    {
        SetProgressWeight(*project, SavedWeight);
        Outcome const first = Run("train --fresh --updates 2 --project \"" + project->string() + "\"");
        Check(first.code == 0 && Contains(first.output, sameWeights + "0.2\n") && weightOf(*project) == SavedWeight
                && changes(*project).empty() && paysOnce(*project, 1, SavedWeight) && paysOnce(*project, 2, SavedWeight),
            learner + ": a run that starts trains with the weights of task.json and says them: " + first.output);
    }

    // The reference case: the checkpoint was saved with 0.2, task.json now says 0.1.
    std::string const at = " --project \"" + changed.string() + "\"";
    SetProgressWeight(changed, TaskWeight);
    Outcome const resumed = Run("train --resume --updates 1" + at);
    std::vector<ppokit::runtime::WeightChange> journaled = changes(changed);
    Check(resumed.code == 0 && Contains(resumed.output, changedWeights + "0.1  (was 0.2 in the checkpoint)\n")
            && weightOf(changed) == TaskWeight && journaled.size() == 1 && journaled.front().fromUpdate == 3
            && journaled.front().previous.at(Progress) == SavedWeight
            && journaled.front().weights.at(Progress) == TaskWeight,
        learner + ": a resumed run takes the weight of task.json without any option, shows the difference, journals"
            " and saves it: " + resumed.output);
    Outcome const same = Run("train --resume --updates 1 --project \"" + kept.string() + "\"");
    Check(same.code == 0 && Contains(same.output, sameWeights + "0.2\n") && !Contains(same.output, "changed since")
            && weightOf(kept) == SavedWeight && changes(kept).empty(),
        learner + ": a resumed run whose task.json did not change reports no difference: " + same.output);

    // Update 3 played the same steps with and without the edit: the raw channel is the same and
    // each run weighs it once, with the weight of its task.json.
    ppokit::runtime::RewardSummary const paid = RewardsOfUpdate(changed, 3);
    ppokit::runtime::RewardSummary const reference = RewardsOfUpdate(kept, 3);
    Check(paid.steps == reference.steps && paid.steps != 0 && paid.episodes == reference.episodes
            && Close(paid.channels.at(Progress).stepMean, reference.channels.at(Progress).stepMean),
        learner + ": the edit of a weight does not change the steps played: " + std::to_string(paid.steps) + "/"
            + std::to_string(reference.steps) + " steps, " + std::to_string(paid.episodes) + "/"
            + std::to_string(reference.episodes) + " episodes, raw " + std::to_string(paid.channels.at(Progress).stepMean)
            + "/" + std::to_string(reference.channels.at(Progress).stepMean));
    Check(paysOnce(changed, 3, TaskWeight) && paysOnce(kept, 3, SavedWeight) && paysOnce(changed, 2, SavedWeight),
        learner + ": from the resumed update the channel is weighted once with the weight of task.json, and the"
            " earlier updates keep their history");
    if (summedReward)
    {
        double channelsOfAnEpisode = 0.0;
        for (ppokit::runtime::ChannelSummary const& channel : paid.channels) channelsOfAnEpisode += channel.episodeMean;
        Check(Close(paid.episodeReturnMean, channelsOfAnEpisode),
            learner + ": the learner's reward is the sum of what the channels paid");
    }
    Check(CheckpointBody(changed / "checkpoints" / "latest.ppokit") != CheckpointBody(kept / "checkpoints" / "latest.ppokit"),
        learner + ": the learner trained on the rewards of the edited task.json");

    Outcome const next = Run("train --resume --updates 1" + at);
    Check(next.code == 0 && Contains(next.output, sameWeights + "0.1\n") && !Contains(next.output, "changed since")
            && weightOf(changed) == TaskWeight && changes(changed).size() == 1,
        learner + ": the next resume has nothing more to report: " + next.output);

    // Evaluation and play read task.json too; the model and what was recorded with it stay as saved.
    fs::path const reportPath = changed / "checkpoints" / "evaluation_campaign.json";
    std::string const differs = "Reward weights: those of task.json; they differ from the ones recorded with the model:\n"
                                "  Progress 0.05 (0.1 recorded)\n";
    Outcome const evaluated = Run("eval --suite campaign" + at);
    Check(evaluated.code == 0 && !Contains(evaluated.output, "they differ")
            && ReadJson(reportPath).at("reward_weights").at(Progress) == TaskWeight,
        learner + ": an evaluation plays with the weights of task.json: " + evaluated.output);
    SetProgressWeight(changed, LaterWeight);
    std::string const savedModel = CheckpointBody(changed / "checkpoints" / "policy.ppokit");
    Outcome const reevaluated = Run("eval --suite campaign" + at);
    Check(reevaluated.code == 0 && Contains(reevaluated.output, differs)
            && ReadJson(reportPath).at("reward_weights").at(Progress) == LaterWeight,
        learner + ": an evaluation after an edit of task.json plays with its weights and shows the difference: "
            + reevaluated.output);
    Outcome const played = Run("play --episodes 1" + at);
    Check(played.code == 0 && Contains(played.output, differs),
        learner + ": play shows the same difference: " + played.output);
    Check(weightOf(changed) == TaskWeight && CheckpointBody(changed / "checkpoints" / "policy.ppokit") == savedModel,
        learner + ": evaluation and play leave the model and the weights recorded with it as they were saved");

    // A checkpoint of an earlier ppokit-run has no generation manifest: its journal tells the
    // weights it trained with, and the weights of task.json are still the ones applied.
    fs::remove(changed / "checkpoints" / "generation.json");
    Outcome const former = Run("train --resume --updates 1" + at);
    journaled = changes(changed);
    Check(former.code == 0 && Contains(former.output, changedWeights + "0.05  (was 0.1 in the checkpoint)\n")
            && weightOf(changed) == LaterWeight && journaled.size() == 2 && journaled.back().fromUpdate == 5
            && journaled.back().previous.at(Progress) == TaskWeight && journaled.back().weights.at(Progress) == LaterWeight
            && paysOnce(changed, 5, LaterWeight),
        learner + ": a checkpoint without a manifest resumes with the weights of task.json: " + former.output);
}

/**
 * @brief The rule holds for both learners, and an environment that does not apply the weights
 *        it is given is refused before anything of the former run is touched.
 */
void TaskWeightsAreTheOnlySource(fs::path const& root)
{
    TaskWeightsRule(root, "ppo", [](fs::path const& folder) {
        fs::path const project = MakeProject(folder, 100.0);
        WriteSuite(project, "campaign", ">= 0", 100);
        return project;
    }, true);
    TaskWeightsRule(root, "mappo", [](fs::path const& folder) {
        fs::path const project = MakeTeamGraphProject(folder, 1);
        WriteSuite(project, "campaign", ">= 0", 100, {}, false);
        return project;
    }, false);

    fs::path const deaf = MakeProject(root / "weights-not-applied", 100.0);
    WriteSuite(deaf, "campaign", ">= 0", 100);
    std::string const at = " --project \"" + deaf.string() + "\"";
    Check(Run("train --fresh --updates 1" + at).code == 0, "a run with the weights of task.json trains");
    auto const before = Fingerprint(deaf / "checkpoints");
    SetProgressWeight(deaf, 0.2);
    std::ofstream(deaf / "keep-weights.fixture") << "the environment keeps the weights it started with";
    for (std::string const command : {"train --fresh --updates 1", "train --resume --updates 1",
             "eval --suite campaign", "play --episodes 1"})
    {
        Outcome const refused = Run(command + at);
        Check(refused.code == 1
                && Contains(refused.output, "the environment does not apply the weight of reward channel 'Progress' of"
                                            " task.json: it reports 1.0 instead of 0.2"),
            "an environment that keeps other weights than those of task.json is refused (" + command + "): "
                + refused.output);
    }
    Check(Fingerprint(deaf / "checkpoints") == before, "the refused commands leave the former run as it was");
}

/**
 * @brief A team (MAPPO, PPOKit graph networks) on several environments: the threads change
 *        nothing; curriculum stages that change the team reach every environment between two
 *        of its episodes; a network library of a single environment refuses several.
 * @details The team_line environment refuses a step after a stage without a new episode: a
 * stage given to an environment in the middle of an episode, or an environment left without
 * its reset, fails the run.
 */
void TeamOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeTeamGraphProject(root / "team-environments-1-thread", 2);
    fs::path const threads = MakeTeamGraphProject(root / "team-environments-2-threads", 2);
    Outcome const first = Run("train --updates 6 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 6 --fresh --threads 2 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && second.code == 0
            && Contains(second.output, "Collecting from 2 environments on 2 threads."),
        "a team trains on two environments: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "a team's run does not depend on the number of threads");
    auto const log = ppokit::runtime::LoadRunLog(oneThread / "checkpoints" / "metrics.jsonl");
    Check(log.updates.size() == 6 && log.updates.front().rewards.steps > 0,
        "the journal of a team on several environments has its updates");

    // At an update: two agents, then one, then three, in both environments at once.
    fs::path const budgeted = MakeTeamGraphProject(root / "team-environments-budget", 2);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget =
        Run("train --until-curriculum --fresh --threads 2 --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'solo'")
            && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team on two environments trains across stages of other team sizes: " + byBudget.output);

    // When an episode ends: the other environment takes the new team at the end of its own episode.
    fs::path const promoted = MakeTeamGraphProject(root / "team-environments-episodes", 2);
    Json const episodes{{"source", "episode"}, {"metric", "reached"}, {"window", 3}, {"threshold", 0.0}};
    Json const forever{{"source", "updates"}, {"updates", 100000}};
    WriteCurriculum(promoted, Json::array({TeamStage("pair", 2, episodes), TeamStage("solo", 1, forever)}));
    Outcome const byEpisodes = Run("train --updates 8 --fresh --threads 2 --project \"" + promoted.string() + "\"");
    Check(byEpisodes.code == 0 && Contains(byEpisodes.output, "Promoted after 3 eligible episodes")
            && PublishedCurriculum(promoted).at("stage") == "solo",
        "a stage decided at the end of an episode reaches each environment between two of its episodes: "
            + byEpisodes.output);

    // The test team network (team_sdk.hpp) follows one environment.
    fs::path const native = MakeTeamProject(root / "team-environments-native", 3);
    WriteJson(native / "training.json",
        Json{{"schema", "ppokit.train/1"}, {"ppo", {{"rollout_steps", 16}, {"environments", 2}}}});
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + native.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "asks for 2 environments")
            && Contains(refused.output, "collects from 1") && !fs::exists(native / "checkpoints" / "latest.ppokit"),
        "a network library of a single environment refuses several: " + refused.output);
}

/**
 * @brief The team_line project whose actor block "embed", the one the centralized critic is
 *        built from, is a memory (gru block), trained through sequences of 4 steps.
 */
fs::path MakeTeamMemoryProject(fs::path const& folder, std::size_t environments)
{
    fs::path const project = MakeTeamGraphProject(folder, environments);
    Json network = ReadJson(project / "network.json");
    network["actor"]["nodes"]["embed"] = Json{{"type", "gru"}, {"width", 4}};
    WriteJson(project / "network.json", network);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["sequence_length"] = 4;
    WriteJson(project / "training.json", training);
    return project;
}

/**
 * @brief A team whose actor remembers, through ppokit-run: every agent of every environment
 *        keeps its memory and the threads change nothing; the training resumes; the saved
 *        policy plays, its memory cleared at each episode; stages that change the team start
 *        from cleared memories; a memory in the critic is refused with its reason.
 */
void TeamMemoryOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeTeamMemoryProject(root / "team-memory-1-thread", 2);
    fs::path const threads = MakeTeamMemoryProject(root / "team-memory-2-threads", 2);
    Outcome const first = Run("train --updates 4 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 2 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && second.code == 0 && Contains(first.output, "update 4/4"),
        "a team with memory trains on two environments: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "a team with memory: the number of threads changes no weight, state or journal value");

    Outcome const resumed = Run("train --resume --updates 2 --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const alsoResumed = Run("train --resume --updates 2 --threads 2 --project \"" + threads.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "update 6/6") && alsoResumed.code == 0
            && SameRun(oneThread, threads),
        "a team training with memory resumes, the same on one thread and on two: " + resumed.output);
    std::string const at = " --project \"" + oneThread.string() + "\"";
    Outcome const played = Run("play --episodes 3" + at);
    Outcome const again = Run("play --episodes 3" + at);
    Check(played.code == 0 && Contains(played.output, "episode 3:") && played.output == again.output,
        "a team policy with memory plays its episodes, the same each time: " + played.output);

    // Two agents, then one, then three: every stage opens its episodes from cleared memories.
    fs::path const budgeted = MakeTeamMemoryProject(root / "team-memory-curriculum", 2);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget = Run("train --until-curriculum --fresh --threads 2 --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team with memory trains across stages of other team sizes: " + byBudget.output);

    fs::path const critic = MakeTeamMemoryProject(root / "team-memory-critic", 1);
    Json network = ReadJson(critic / "network.json");
    network["critic"]["nodes"]["trunk"] = Json{{"type", "gru"}, {"width", 16}};
    WriteJson(critic / "network.json", network);
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + critic.string() + "\"");
    Check(refused.code != 0 && Contains(refused.output, "the critic of a team keeps no memory")
            && !fs::exists(critic / "checkpoints" / "latest.ppokit"),
        "a memory in the critic of a team is refused with its reason: " + refused.output);
}

/**
 * @brief The reach project with a memory (gru block) after the trunk of the actor and of the
 *        critic, trained through sequences of 8 steps on `environments` environments.
 */
fs::path MakeMemoryProject(fs::path const& folder, std::size_t environments)
{
    fs::path const project = MakeEnvironmentsProject(folder, environments);
    Json network = ReadJson(project / "network.json");
    for (auto const& [section, head] : {std::pair<char const*, char const*>{"actor", "policy"}, {"critic", "value"}})
    {
        network[section]["nodes"]["memory"] = Json{{"type", "gru"}, {"width", 8}};
        network[section]["edges"] = Json::array({Json::array({"target", "features.in1"}),
            Json::array({"clock", "features.in2"}), Json::array({"features", "trunk"}),
            Json::array({"trunk", "memory"}), Json::array({"memory", head})});
    }
    WriteJson(project / "network.json", network);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["sequence_length"] = 8;
    WriteJson(project / "training.json", training);
    return project;
}

/**
 * @brief Networks with a memory through ppokit-run: several environments each keep their
 *        memory and the threads change nothing; the training resumes; the saved policy plays
 *        and is evaluated, its memory cleared at each episode.
 */
void MemoryOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeMemoryProject(root / "memory-1-thread", 4);
    fs::path const threads = MakeMemoryProject(root / "memory-3-threads", 4);
    Outcome const first = Run("train --updates 4 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && Contains(first.output, "update 4/4"), "networks with memory train: " + first.output);
    Check(second.code == 0 && Contains(second.output, "Collecting from 4 environments on 3 threads."),
        "networks with memory train on three threads: " + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "with memories too, the number of threads changes no weight, state or journal value");

    std::string const at = " --project \"" + oneThread.string() + "\"";
    Outcome const resumed = Run("train --resume --updates 2 --threads 1" + at);
    Outcome const alsoResumed = Run("train --resume --updates 2 --threads 3 --project \"" + threads.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "update 6/6") && alsoResumed.code == 0
            && SameRun(oneThread, threads),
        "a training with memories resumes, the same on one thread and on three: " + resumed.output);
    Outcome const played = Run("play --episodes 3" + at);
    Outcome const again = Run("play --episodes 3" + at);
    Check(played.code == 0 && Contains(played.output, "episode 3:") && played.output == again.output,
        "a policy with memory plays its episodes, the same each time: " + played.output);

    // A single environment takes the same path as several.
    fs::path const single = MakeMemoryProject(root / "memory-single", 1);
    Outcome const alone = Run("train --updates 2 --fresh --project \"" + single.string() + "\"");
    Check(alone.code == 0 && Contains(alone.output, "update 2/2"),
        "networks with memory train on one environment: " + alone.output);
}

/** @brief An explicit manifest keeps its checkpoints and journal separate from the default run. */
void SeparateManifestRuns(fs::path const& root)
{
    fs::path const project = MakeProject(root / "separate_manifests", 100.0);
    Json alternate = ReadJson(project / "project.json");
    alternate["checkpoints"] = {{"root", "checkpoints/alternate"}};
    fs::path const manifest = project / "project.legacy.json";
    WriteJson(manifest, alternate);
    std::string const atAlternate = " --project \"" + manifest.string() + "\"";
    std::string const atDefault = " --project \"" + project.string() + "\"";
    Outcome const first = Run("train --fresh --updates 1" + atAlternate);
    auto const alternateCheckpoint = project / "checkpoints/alternate/latest.ppokit";
    auto const defaultCheckpoint = project / "checkpoints/latest.ppokit";
    Check(first.code == 0 && fs::exists(alternateCheckpoint)
            && fs::exists(project / "checkpoints/alternate/metrics.jsonl") && !fs::exists(defaultCheckpoint),
        "explicit manifest trains into its own checkpoint root: " + first.output);
    if (first.code != 0 || !fs::exists(alternateCheckpoint)) return;
    Outcome const normal = Run("train --fresh --updates 1" + atDefault);
    Check(normal.code == 0 && fs::exists(defaultCheckpoint), "default project trains independently: " + normal.output);
    if (normal.code != 0 || !fs::exists(defaultCheckpoint)) return;
    auto const defaultDigest = ppokit::artifacts::Sha256OfFile(defaultCheckpoint);
    Outcome const resumed = Run("train --resume --updates 1" + atAlternate);
    Check(resumed.code == 0 && ppokit::artifacts::ReadArtifactHeader(alternateCheckpoint).updates == 2
            && ppokit::artifacts::Sha256OfFile(defaultCheckpoint) == defaultDigest,
        "resuming the explicit manifest leaves the default checkpoint untouched: " + resumed.output);
}

/** @brief The same declared actor is verified by role and by explicit path; LATEST stays independent. */
void ModelRoles(fs::path const& project, std::string const& at)
{
    auto const fixed = project / "packaged.ppokit";
    fs::copy_file(project / "checkpoints/policy.ppokit", fixed);
    auto const digest = ppokit::artifacts::Sha256OfFile(fixed);
    Json const ref = {{"path", "packaged.ppokit"}, {"sha256", digest}, {"suite", "smoke"},
        {"source", {{"commit", std::string(40, 'a')}, {"path", "original"}, {"sha256", digest}, {"update", 4}}}};
    WriteJson(project / "models.json", {{"schema", "ppokit.models/1"}, {"policies", {{"PROD", ref}}}});
    auto const policy = Run("play --model PROD --episodes 1" + at);
    Check(policy.code == 0 && Contains(policy.output, "Model PROD") && Contains(policy.output, digest),
        "selected reference exposes its confirmed digest: " + policy.output);
    Check(Run("train --model PROD --updates 1" + at).code == 2, "train refuses an inference-only reference");
    Check(Run("play --model NONEXISTENT" + at).code == 2, "unknown role fails before inference");
    auto original = ReadJson(project / "project.json");
    auto manifest = original;
    manifest["program"]["inference"].push_back("--model");
    manifest["program"]["inference"].push_back("PROD");
    WriteJson(project / "project.json", manifest);
    auto const bare = Run("play --episodes 1" + at);
    Check(bare.code == 0 && Contains(bare.output, "Model PROD"), "bare CLI follows the declared inference model");
    std::ofstream(fixed, std::ios::app) << "modified";
    Check(Run("play --episodes 1" + at).code == 1, "a bad declared policy cannot silently fall back to LATEST");
    Check(Run("play --model PROD" + at).code == 1 && Run("play --policy packaged.ppokit" + at).code == 1,
        "both ways of naming a modified immutable actor are rejected");
    Check(Run("play --model LATEST --episodes 1" + at).code == 0, "mutable training actor has its own selection");
    fs::remove(project / "models.json");
    WriteJson(project / "project.json", original);
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_run_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        CliNumbersAreStrict();
        fs::path const project = MakeProject(root / "reach", 100.0);
        std::string const at = " --project \"" + project.string() + "\"";

        Outcome const usage = Run("trian" + at);
        Check(usage.code == 2 && Contains(usage.output, "unknown command 'trian'"), "a usage error: " + usage.output);

        Outcome const absent = Run("train --resume --updates 1" + at);
        Check(absent.code == 1 && Contains(absent.output, "--resume requires")
                && !fs::exists(project / "checkpoints/latest.ppokit"),
            "explicit resume cannot create a random learner");
        Check(Run("train --fresh --resume" + at).code == 2, "contradictory training modes are refused");
        Check(Run("play --fresh" + at).code == 2, "training mode is refused for inference");

        Outcome const trained = Run("train --updates 3 --fresh" + at);
        Check(trained.code == 0 && Contains(trained.output, "update 3/3"), "ppokit-run trains: " + trained.output);
        Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 3,
            "the training checkpoint holds 3 updates");
        ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
        Check(log.updates.size() == 3 && log.header.channels.size() == 3,
            "the journal has the updates and the task's channels");

        Outcome const resumed = Run("train --resume --updates 1" + at);
        Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "update 4/4"),
            "a second session resumes: " + resumed.output);
        auto const continuedLog = ppokit::runtime::LoadRunLog(project / "checkpoints/metrics.jsonl");
        auto const& currentRewards = continuedLog.updates.back().rewards;
        for (std::size_t i = 0; i < currentRewards.channels.size(); ++i)
        {
            auto const& channel = currentRewards.channels[i];
            double const expected = log.updates.back().rewards.channels[i].cumulative
                + channel.weightedStepMean * static_cast<double>(currentRewards.steps);
            Check(std::abs(channel.cumulative - expected) < 1e-9, "the CLI continues each weighted channel total after resume");
        }

        ModelRoles(project, at);
        Outcome const played = Run("play --episodes 2" + at);
        Check(played.code == 0 && Contains(played.output, "episode 2:") && !Contains(played.output, "stopped"),
            "play runs the policy and the observer sees what it expects: " + played.output);

        // A paused, real-time play must accept Stop before even the first episode ends.
        ppokit::ipc::Supervisor supervisor;
        auto child = std::async(std::launch::async, [&] {
            return Run("play --episodes 1 --realtime --step-seconds 0.1 --control " + supervisor.Endpoint() + at);
        });
        Check(supervisor.Request(ppokit::ipc::Command::Pause), "pause can be queued before HELLO");
        bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; });
        Check(paused, "the child confirms pause at a simulation boundary");
        supervisor.Request(ppokit::ipc::Command::Stop);
        Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }),
            "stop during pause exits at the next safe point");
        auto const stopped = child.get();
        Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at a simulation step")
            && !Contains(stopped.output, "episode 1:"), "a partial episode is never reported: " + stopped.output);

        // The observer receives the world: with a tiny limit, the target position exceeds it.
        fs::path const strict = MakeProject(root / "strict", 1.0e-6);
        fs::copy(project / "checkpoints", strict / "checkpoints", fs::copy_options::recursive);
        Outcome const watched = Run("play --episodes 1 --project \"" + strict.string() + "\"");
        Check(watched.code == 0 && Contains(watched.output, "observer 'watch' stopped")
                && Contains(watched.output, "above the limit"),
            "the observer is called with the world and switched off when it fails: " + watched.output);

        DecisionBootstrap(root);
        Evaluations(root);
        CurriculumEndsTraining(root);
        CurriculumIsOptional(root);
        BestFollowsTheCurriculumStage(root);
        CurriculumProgressSurvivesAPause(root);
        NoCurriculumOptionKeepsTheProgress(root);
        RefusedFreshRunKeepsTheFormerRun(root);
        CampaignEndsTraining(root);
        RunState(root);
        TaskWeightsAreTheOnlySource(root);
        FreshAfterSuiteEdits(root);
        ConcurrentWriters(root);
        Contracts(root);
        ActionKindChange(root);
        Team(root);
        TeamCurriculumChangesTheTeam(root);
        PlayAndEvalAtAStage(root);
        EvaluationReplay(root);
        OneEnvironmentIsUnchanged(root);
        SeveralEnvironmentsThreads(root);
        SeveralEnvironmentsResume(root);
        SeveralEnvironmentsFailure(root);
        SeveralEnvironmentsCurriculum(root);
        SeveralEnvironmentsObservers(root);
        SeveralEnvironmentsTakeTurns(root);
        SeveralEnvironmentsStop(root);
        TeamOnSeveralEnvironments(root);
        MemoryOnSeveralEnvironments(root);
        TeamMemoryOnSeveralEnvironments(root);
        SeparateManifestRuns(root);

        fs::remove(project / "project.json");
        Outcome const missing = Run("play" + at);
        Check(missing.code == 1 && Contains(missing.output, "not a PPOKit project"), "a folder without project.json");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " ppokit-run check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "ppokit-run tests passed\n";
    return EXIT_SUCCESS;
}
