/**
 * @file PPOKit/tests/curriculum_tests.cpp
 * @brief The curriculum engine (promotion by episodes, evaluations and updates, rehearsal,
 *        persistence, pauses), the scenario parameters of task.json and the generated typed Scenario.
 */
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "sample_task_layout.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ppokit::schema::ParseTrainingPlan;
using ppokit::schema::SchemaError;
using ppokit::schema::TaskSchema;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

TaskSchema SampleTask()
{
    return ppokit::schema::LoadTaskSchema(PPOKIT_SAMPLE_TASK);
}

/** @brief Whether parsing `text` as a train.json fails with a message containing `expected`. */
void ExpectError(std::string const& text, std::string const& expected, char const* description)
{
    try
    {
        ParseTrainingPlan(text, "train.json");
    }
    catch (SchemaError const& error)
    {
        bool const matches = std::string(error.what()).find(expected) != std::string::npos;
        if (!matches)
        {
            std::cerr << "  message was: " << error.what() << '\n';
        }
        Check(matches, description);
        return;
    }
    Check(false, description);
}

/** @brief task.json declares the scenario parameters; train.json declares no curriculum. */
void ValidatesFiles()
{
    auto const task = SampleTask();
    Check(task.scenario.size() == 4 && task.scenario[1].values.size() == 2, "scenario parameters read in order");
    Check(task.scenario[1].defaultValue == 1.0, "enum default stored as its index");
    ExpectError(R"({"schema": "ppokit.train/1", "curriculum": {"stages": [{"name": "s", "sample": {}}]}})",
        "train.json: curriculum: a curriculum is not declared in this file: its stages go in the curriculum file "
        "of the project (project.json \"externalCurriculum\": \"curriculum.json\")",
        "a train.json with stages is refused, with where they go");
    Check(ParseTrainingPlan(R"({"schema": "ppokit.train/1", "probes": {"every": 5}})", "train.json").probeEvery == 5,
        "a train.json without stages is read");
}

void CommonEngineDecisions()
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "deterministic";
    plan.primaryUpdates = 3;
    plan.priorUpdates = 1;
    OrchestrationStage first;
    first.name = "warmup";
    first.payload = R"({"difficulty":0})";
    first.promotion.source = PromotionSource::Updates;
    first.promotion.updates = 4;
    plan.stages.push_back(first);
    OrchestrationStage gate;
    gate.name = "gate";
    gate.payload = R"({"difficulty":1})";
    gate.promotion.source = PromotionSource::Evaluation;
    gate.promotion.suite = "validation";
    gate.promotion.metric = "success.rate";
    gate.promotion.threshold = 0.75;
    plan.stages.push_back(gate);

    CurriculumEngine uninterrupted(plan);
    Check(!uninterrupted.RecordUpdate(3).changed, "update stage remains before its exact quota");
    auto const promoted = uninterrupted.RecordUpdate(4);
    Check(promoted.changed && uninterrupted.StageName() == "gate", "update quota promotes through the common engine");
    Check(uninterrupted.ActiveStage() == 1, "a new phase begins on its primary stage");
    uninterrupted.RecordUpdate(7);
    Check(uninterrupted.ActiveStage() == 0, "deterministic quota rehearsal selects a prior stage");
    std::string const state = uninterrupted.StateJson();
    CurriculumEngine resumed(plan);
    resumed.RestoreJson(state);
    Check(resumed.Stage() == uninterrupted.Stage() && resumed.ActiveStage() == uninterrupted.ActiveStage()
            && resumed.StageStartUpdate() == uninterrupted.StageStartUpdate(),
        "resume restores stage, update frontier and rehearsal exactly");
    auto const kept = resumed.RecordEvaluation("validation", {{"success.rate", 0.70}}, false);
    Check(!kept.changed && kept.reason.find("Maintained") != std::string::npos,
        "frozen evaluation below threshold keeps the stage with a reason");
    auto const completed = resumed.RecordEvaluation("validation", {{"success.rate", 0.75}}, true);
    Check(completed.completed && resumed.Completed(), "frozen evaluation at threshold completes the final stage");
    Check(resumed.StatusJson().find("last_evaluation") != std::string::npos,
        "Studio status contains criteria, evaluation and decision reason");

    OrchestrationPlan episodePlan;
    episodePlan.id = "episodes";
    OrchestrationStage episode;
    episode.name = "landing";
    episode.promotion.source = PromotionSource::Episode;
    episode.promotion.window = 4;
    episode.promotion.threshold = 0.75;
    episodePlan.stages = {episode, OrchestrationStage{"full", "{}", episode.promotion}};
    CurriculumEngine episodes(episodePlan);
    episodes.RecordEpisode(true, true);
    episodes.RecordEpisode(false, false);
    episodes.RecordEpisode(true, false);
    episodes.RecordEpisode(true, true);
    std::string const interrupted = episodes.StateJson();
    CurriculumEngine continued(episodePlan);
    continued.RestoreJson(interrupted);
    Check(continued.WindowEpisodes() == 3 && continued.WindowSuccesses() == 2,
        "ignored episodes and an interrupted window resume exactly");
    Check(continued.RecordEpisode(true, true).changed, "the resumed episode window makes the same promotion decision");

    CurriculumEngine failedWindow(episodePlan);
    failedWindow.RecordEpisode(true, false);
    failedWindow.RecordEpisode(true, false);
    failedWindow.RecordEpisode(true, true);
    auto const maintained = failedWindow.RecordEpisode(true, true);
    Check(!maintained.changed && maintained.reason.find("2/4") != std::string::npos,
        "a failed complete window keeps its decision counters in the reason");

    OrchestrationPlan manualPlan = episodePlan;
    manualPlan.stages.front().autoAdvance = false;
    CurriculumEngine manual(manualPlan);
    for (int episodeIndex = 0; episodeIndex < 4; ++episodeIndex) manual.RecordEpisode(true, true);
    Check(manual.Stage() == 0 && manual.LastReason().find("disabled") != std::string::npos,
        "a stage with automatic promotion disabled remains selected");

    OrchestrationPlan weightedPlan;
    weightedPlan.id = "weighted-rehearsal";
    weightedPlan.blockUpdates = 1;
    OrchestrationStage prior;
    prior.name = "prior";
    prior.promotion.source = PromotionSource::Evaluation;
    OrchestrationStage current = prior;
    current.name = "current";
    current.rehearsalWeights = {1, 2};
    weightedPlan.stages = {prior, current};
    CurriculumEngine weighted(weightedPlan);
    weighted.Restore(1, 0, 0, 0, 0);
    Check(weighted.ActiveStageName() == "current", "weighted rehearsal begins on the primary stage");
    weighted.RecordUpdate(1);
    Check(weighted.ActiveStageName() == "prior", "smooth weighted rehearsal selects the configured prior share");
    weighted.RecordUpdate(2);
    Check(weighted.ActiveStageName() == "current", "smooth weighted rehearsal returns to the primary share");

    bool incompatiblePlanRejected = false;
    try
    {
        OrchestrationPlan altered = weightedPlan;
        altered.blockUpdates = 2;
        CurriculumEngine incompatible(altered);
        incompatible.RestoreJson(weighted.StateJson());
    }
    catch (std::invalid_argument const&)
    {
        incompatiblePlanRejected = true;
    }
    Check(incompatiblePlanRejected, "resume rejects a changed rehearsal schedule");

    bool preciseThresholdRejected = false;
    try
    {
        OrchestrationPlan precise = weightedPlan;
        precise.stages[1].promotion.threshold = 0.12345671;
        precise.stages[1].maximumSeconds = 12.5;
        CurriculumEngine saved(precise);
        saved.Restore(1, 0, 0, 0, 0);
        Check(saved.MaximumSeconds() == 12.5, "the engine exposes the current stage time budget");
        precise.stages[1].promotion.threshold = 0.12345672;
        CurriculumEngine changed(precise);
        changed.RestoreJson(saved.StateJson());
    }
    catch (std::invalid_argument const&)
    {
        preciseThresholdRejected = true;
    }
    Check(preciseThresholdRejected, "resume distinguishes close floating-point plan values");

    bool inconsistentActiveStageRejected = false;
    try
    {
        std::string corrupted = weighted.StateJson();
        std::string const expected = "\"active_stage\":\"current\"";
        std::size_t const active = corrupted.find(expected);
        if (active == std::string::npos) throw std::runtime_error("test state has no active stage");
        corrupted.replace(active, expected.size(), "\"active_stage\":\"prior\"");
        CurriculumEngine inconsistent(weightedPlan);
        inconsistent.RestoreJson(corrupted);
    }
    catch (std::invalid_argument const&)
    {
        inconsistentActiveStageRejected = true;
    }
    Check(inconsistentActiveStageRejected, "resume rejects an inconsistent active rehearsal stage");

    bool completedWindowRejected = false;
    try
    {
        CurriculumEngine invalidWindow(episodePlan);
        invalidWindow.Restore(0, 4, 3);
    }
    catch (std::invalid_argument const&)
    {
        completedWindowRejected = true;
    }
    Check(completedWindowRejected, "resume rejects an episode window that already crossed its decision boundary");
}

using Scenario = ppokit::tests::sample::TaskLayout::Scenario;
static_assert(Scenario::Count == 4);
static_assert(static_cast<std::size_t>(Scenario::Start::Airborne) == 1);

/**
 * @brief Updates trained while the curriculum was switched off count for no stage: the update
 *        budget and the rehearsal schedule continue where they stopped.
 */
void PausedUpdatesCountForNoStage()
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "paused";
    plan.primaryUpdates = 3;
    plan.priorUpdates = 1;
    for (char const* name : {"first", "second"})
    {
        OrchestrationStage stage;
        stage.name = name;
        stage.promotion.source = PromotionSource::Updates;
        stage.promotion.updates = 10;
        plan.stages.push_back(stage);
    }
    CurriculumEngine paused(plan);
    paused.Restore(1, 0, 0, 20, 22);
    CurriculumEngine continuous(plan);
    continuous.Restore(1, 0, 0, 20, 22);
    // 50 updates of standard training, then the curriculum is switched on again.
    CurriculumEngine resumed(plan);
    resumed.RestoreJson(paused.StateJson());
    resumed.SkipUpdates(50);
    Check(resumed.StageName() == "second" && resumed.StageStartUpdate() == 70 && resumed.ActiveStage() == paused.ActiveStage(),
        "a pause keeps the stage and its rehearsal, and moves its start by the updates trained without it");
    bool same = true;
    for (std::uint64_t update = 23; update <= 29; ++update)
    {
        auto const expected = continuous.RecordUpdate(update);
        auto const actual = resumed.RecordUpdate(update + 50);
        same = same && expected.changed == actual.changed && continuous.ActiveStage() == resumed.ActiveStage()
            && continuous.Stage() == resumed.Stage();
    }
    Check(same && !resumed.Completed(), "after a pause the stage runs as if it had never stopped: same rehearsals, no early end");
    Check(continuous.RecordUpdate(30).completed && resumed.RecordUpdate(80).completed,
        "the update budget of the stage ends after as many curriculum updates, with or without a pause");
}

void GeneratedScenarioIsTyped()
{
    std::vector<double> const values{12.5, 1.0, 1.0, 3.0};
    auto const scenario = Scenario::From(values);
    Check(scenario.windKt == 12.5 && scenario.start == Scenario::Start::Airborne && scenario.gusts
            && scenario.opponents == 3,
        "typed fields from scenario values");
    Check(std::string(Scenario::Names[0]) == "wind_kt", "parameter names");
}

} // namespace

int main()
{
    try
    {
        ValidatesFiles();
        CommonEngineDecisions();
        PausedUpdatesCountForNoStage();
        GeneratedScenarioIsTyped();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    if (failures != 0)
    {
        std::cerr << failures << " curriculum check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit curriculum tests passed\n";
    return EXIT_SUCCESS;
}
