/**
 * @file PPOKit/studio/tests/evaluation_view_tests.cpp
 * @brief The Evaluation page, run headless: suites read with the task's metrics, added from
 *        the page, edited, refused when ppokit-run would refuse them, saved (and renamed);
 *        results before rules, the rules as sentences, the campaigns of a journal (latest
 *        first, the missed condition in plain words, the BEST marked) and "Evaluate now".
 */
#include "evaluation_view.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppokit::studio::EvaluationView;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief Set by Frame when "Evaluate now" was clicked in the frame. */
bool evaluateAsked = false;

/** @brief Draws one frame of the page; returns its text, as ImGui logs it. */
std::string Frame(EvaluationView& view, ppokit::runtime::RunLog const* journal)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("evaluation", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(2);
    evaluateAsked = view.Draw(journal, true) || evaluateAsked;
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
void Click(EvaluationView& view, ppokit::runtime::RunLog const* journal, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view, journal);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view, journal);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view, journal);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view, journal);
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

std::vector<ppokit::schema::EpisodeMetric> LandingMetrics()
{
    std::string const task = R"({ "schema": "ppokit.task/1", "name": "landing",
      "observation": { "state": { "fields": ["x"] } },
      "actions": { "move": { "head": "gaussian", "names": ["dx"] } },
      "rewards": { "R": {} },
      "metrics": { "stopped": { "kind": "flag" }, "stop_m": { "kind": "number", "unit": "m" } } })";
    return ppokit::schema::ParseTaskSchema(task, "task.json").metrics;
}

/** @brief A journal with one campaign of `suite`. */
ppokit::runtime::RunLog Journal(std::string const& suite)
{
    ppokit::runtime::RunLog log;
    ppokit::runtime::EvaluationRecord record;
    record.update = 10;
    record.suite = suite;
    record.episodes = 20;
    record.passed = true;
    record.promoted = true;
    record.metrics = {{"stopped.rate", 0.95}};
    record.gates = {{"stopped.rate", ">=", 0.92, 0.95, true}};
    log.evaluations.push_back(record);
    return log;
}

/**
 * @brief A journal of eight campaigns of `suite`, at updates 10 to 80: the first ones fail
 *        on stopped.rate, the campaign of update 10 is the one that was promoted.
 */
ppokit::runtime::RunLog LongJournal(std::string const& suite)
{
    ppokit::runtime::RunLog log;
    for (std::uint64_t index = 1; index <= 8; ++index)
    {
        ppokit::runtime::EvaluationRecord record;
        record.update = index * 10;
        record.suite = suite;
        record.episodes = 20;
        record.passed = index == 1 || index >= 7;
        record.promoted = index == 1;
        double const rate = record.passed ? 0.95 : 0.80;
        record.gates = {{"stopped.rate", ">=", 0.92, rate, record.passed}, {"stop_m.mean", "<=", 450.0, 500.0, record.passed}};
        record.goal = {{"stop_m.mean", "<=", 400.0, 410.0, false}};
        log.evaluations.push_back(record);
    }
    return log;
}

int Run()
{
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    fs::path const root = fs::temp_directory_path() / "ppokit_evaluation_view";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::path const folder = root / "eval";
    fs::path const checkpoints = root / "checkpoints";
    auto const metrics = LandingMetrics();
    {
        fs::create_directories(root);
        ppokit::schema::PolicyReference reference;
        reference.role = "HISTORICAL_BEST";
        reference.suite = "validation";
        reference.sourceUpdate = 610;
        reference.file = root / "historical.ppokit";
        std::ofstream(reference.file) << "packaged actor";
        reference.sha256 = ppokit::artifacts::Sha256OfFile(reference.file);
        EvaluationView view(folder, checkpoints, metrics, {reference});
        auto const empty = Frame(view, nullptr);
        Check(view.Document().Suites().empty() && !view.Dirty(), "a project without eval/ has no suite");
        Check(Has(empty, "Checks the agent on scenarios it never trained on") && Has(empty, "[ Evaluate now ]")
                && Has(empty, "No evaluation suite yet") && Has(empty, "+ Add suite") && !Has(empty, "Results"),
            "the empty evaluation view says what it is for and how to create a suite: " + empty);

        Click(view, nullptr, view.LastHotspots().addSuite);
        Check(view.Document().Suites().size() == 1, "\"+ Add suite\" adds a suite");
        std::size_t const added = 0;
        auto const fresh = Frame(view, nullptr);
        Check(Has(fresh, "Unsaved changes") && Has(fresh, "ppokit-run accepts this suite.")
                && fresh.find("Results") < fresh.find("Rules"),
            "a new suite is selected, valid, and its results come before its rules: " + fresh);
        Check(Has(fresh, "Play") && Has(fresh, "scenarios, from seed") && Has(fresh, "episode(s) each") && Has(fresh, "10 episodes per campaign.")
                && Has(fresh, "The campaign passes when") && Has(fresh, "+ condition")
                && Has(fresh, "[ ] During training, run it every") && !Has(fresh, "Training is finished when"),
            "the rules read as sentences; a suite that does not run during training has no end condition: " + fresh);
        Check(Has(fresh, "No campaign has been played for this suite yet."), "a suite never played says so");
        Check(view.Dirty() && view.Document().Problem(added).empty(), "a new suite is valid as it is");
        auto const& names = view.Document().MetricNames();
        Check(names.back() == "stop_m.mean" && names[names.size() - 2] == "stopped.rate",
            "the gates may use the task's episode metrics");

        ppokit::editor::EditableSuite& suite = view.Document().Suite(added);
        suite.name = "validation";
        suite.firstSeed = 4342;
        suite.seedCount = 20;
        suite.gates = {{"stopped.rate", true, 0.92}};
        suite.duringTraining = true;
        suite.everyUpdates = 10;
        suite.goal = {{"stop_m.mean", false, 450.0}};
        suite.ranking = {{"stopped.rate", true}, {"stop_m.mean", false}};
        auto const edited = Frame(view, nullptr);
        Check(view.Document().Problem(added).empty(), "the T-6 validation is a valid suite");
        Check(Has(edited, "[x] During training, run it every") && Has(edited, "Training is finished when the campaign passes")
                && Has(edited, "--until-passed validation")
                && Has(edited, "A passing campaign becomes BEST when it is better on, in order:")
                && Has(edited, "stopped.rate \xE2\x86\x91 \xC2\xB7 stop_m.mean \xE2\x86\x93") && Has(edited, "Change")
                && !Has(edited, "Add a criterion"),
            "frequency, end condition and BEST criteria are sentences; the criteria editor is behind Change: " + edited);
        view.SetRankingShown(true);
        Check(Has(Frame(view, nullptr), "Add a criterion"), "Change opens the editor of the BEST criteria");
        view.SetRankingShown(false);

        suite.gates.clear();
        Check(!view.Save() && !fs::exists(folder / "validation.json"), "a suite without gate is not saved");
        auto const refused = Frame(view, nullptr);
        Check(Has(refused, "ppokit-run would refuse this suite.") && Has(refused, "The suites were not saved."),
            "the refusal is a status line of the rules, and the failed Save one of the header: " + refused);
        suite.gates = {{"stopped.rate", true, 0.92}};
        suite.name = "not a name";
        Check(!view.Document().Problem(added).empty() && !view.Save(), "a name that is not an identifier is refused");
        suite.name = "validation";
        Check(view.Save() && !view.Dirty() && fs::exists(folder / "validation.json"), "the suite is saved");

        auto const parsed = ppokit::eval::LoadEvaluationSuite(folder / "validation.json", metrics);
        Check(parsed.seeds.size() == 20 && parsed.seeds.front() == 4342 && parsed.everyUpdates == 10
                && parsed.best.size() == 2 && !parsed.best[1].higher && parsed.gates[0].threshold == 0.92
                && parsed.goal.size() == 1 && parsed.goal[0].comparison == ppokit::eval::Comparison::LessOrEqual,
            "ppokit-run reads the saved suite as edited");

        auto const packaged = Frame(view, nullptr);
        Check(packaged.find("Packaged BEST") != std::string::npos && packaged.find("update 610") != std::string::npos,
            "a suite with a packaged historical BEST shows its update before any promotion");
        auto const written = fs::last_write_time(reference.file);
        std::ofstream(reference.file) << "changed";
        fs::last_write_time(reference.file, written + std::chrono::seconds(3));
        Check(Frame(view, nullptr).find("SHA-256 differs") != std::string::npos,
            "a packaged BEST whose bytes changed is reported");
        std::ofstream(reference.file) << "packaged actor";
        fs::last_write_time(reference.file, written + std::chrono::seconds(6));

        // Results of a standalone evaluation and a separate training campaign with its own BEST.
        fs::create_directories(checkpoints);
        std::ofstream(checkpoints / "policy.ppokit") << "policy";
        ppokit::eval::EvaluationReport report;
        report.suite = "validation";
        report.policySha256 = ppokit::artifacts::Sha256OfFile(checkpoints / "policy.ppokit");
        report.successRate = 1.0;
        report.aggregates = {{"stopped.rate", 0.95}, {"stop_m.mean", 410.0}};
        report.gates = {{parsed.gates[0], 0.95, true}};
        report.episodes = {{4342, 4.0, 12, true, {1, 410}}, {4343, 3.0, 9, true, {1, 396}}};
        auto standalone = nlohmann::json::parse(report.ToJson());
        standalone["update"] = 610;
        standalone["policy_role"] = "HISTORICAL_BEST";
        auto const resultFile = checkpoints / "evaluation_validation.json";
        std::ofstream(resultFile) << standalone.dump();
        auto const rendered = Frame(view, nullptr);
        Check(rendered.find("Last evaluation on demand: passed") != std::string::npos
                && rendered.find("HISTORICAL_BEST") != std::string::npos && rendered.find("update 610") != std::string::npos
                && rendered.find("2 episodes") != std::string::npos && rendered.find("stopped.rate") != std::string::npos,
            "a standalone evaluation displays its actor, update, episodes and metrics without a training journal");
        fs::remove(resultFile);
        Check(Frame(view, nullptr).find("Last evaluation on demand") == std::string::npos,
            "removing the report clears its old result");
        standalone["suite"] = "another_suite";
        std::ofstream(resultFile) << standalone.dump();
        Check(Frame(view, nullptr).find("another_suite") != std::string::npos, "a report filed under the wrong suite is identified");
        standalone["suite"] = "validation";
        standalone["seeds"] = {4342, 4343};
        standalone["episodes_per_seed"] = 2;
        std::ofstream(resultFile) << standalone.dump();
        view.RefreshResults();
        Check(Frame(view, nullptr).find("incomplete campaign") != std::string::npos,
            "a partial seed schedule cannot show a successful campaign");
        standalone.erase("seeds");
        standalone.erase("episodes_per_seed");
        standalone.erase("policy_role");
        standalone["update"] = nullptr;
        std::ofstream(resultFile) << standalone.dump();
        view.RefreshResults();
        Check(Frame(view, nullptr).find("Last evaluation on demand: passed") != std::string::npos,
            "older standalone reports without actor attribution still display their results");
        fs::remove(resultFile);
        std::ofstream(checkpoints / "latest.ppokit") << "training";
        ppokit::eval::BestCandidate const candidate{checkpoints / "policy.ppokit", checkpoints / "latest.ppokit",
            ppokit::artifacts::Sha256OfFile(checkpoints / "latest.ppokit")};
        Check(ppokit::eval::OfferBest(checkpoints, parsed, 10, candidate, report),
            "a passing campaign becomes the BEST");
        ppokit::runtime::RunLog const journal = Journal("validation");
        auto const promoted = Frame(view, &journal);
        Check(promoted.find("update 10") != std::string::npos && promoted.find("Packaged BEST") == std::string::npos,
            "a newly promoted local BEST takes precedence for its suite");
        // The campaigns of the journal: latest first, the condition that failed in plain words, the BEST marked.
        {
            ppokit::runtime::RunLog const campaigns = LongJournal("validation");
            view.RefreshResults();
            auto const latest = Frame(view, &campaigns);
            Check(Has(latest, "update 80") && Has(latest, "update 40") && !Has(latest, "update 30")
                    && latest.find("update 80") < latest.find("update 40") && Has(latest, "Show all 8 campaigns"),
                "the five latest campaigns are listed, latest first, the others behind a link: " + latest);
            Check(Has(latest, "failed: stopped.rate below 0.92 (+1 more)") && Has(latest, "passed") && Has(latest, "not yet")
                    && Has(latest, "stopped.rate >= 0.92") && Has(latest, "stop_m.mean <= 450"),
                "a failed campaign names the condition it missed; the conditions head the columns: " + latest);
            view.SetAllCampaignsShown(true);
            auto const all = Frame(view, &campaigns);
            Check(Has(all, "update 10") && Has(all, "Show the latest campaigns only"), "\"Show all\" lists every campaign");
            if (auto const best = ppokit::eval::ReadBest(checkpoints, "validation"))
            {
                std::string const row = all.substr(all.rfind("update 10"));
                Check(best->update == 10 && row.find("BEST") < row.find('\n'),
                    "the campaign whose policy is the BEST is marked: " + row.substr(0, row.find('\n')));
            }
            view.SetAllCampaignsShown(false);
        }

        if (auto const best = ppokit::eval::ReadBest(checkpoints, parsed.name))
        {
            auto const promotionTime = fs::last_write_time(best->policy);
            std::ofstream(best->policy) << "wrong weights";
            fs::last_write_time(best->policy, promotionTime + std::chrono::seconds(3));
            auto const damaged = Frame(view, &journal);
            Check(damaged.find("SHA-256 differs") != std::string::npos && damaged.find("Packaged BEST") == std::string::npos,
                "a damaged promoted actor is identified without silently selecting the archive");
        }

        // "Evaluate now" asks the caller to start the evaluation; the view starts nothing itself.
        evaluateAsked = false;
        Frame(view, nullptr);
        Click(view, nullptr, ppokit::studio::ViewActionCenter(0));
        Check(evaluateAsked, "a click on Evaluate now is reported to the caller");

        std::size_t const copy = view.Document().Duplicate(0);
        Check(view.Document().Suites()[copy].name == "validation_copy", "a duplicate gets a free name");
        view.Document().Suite(copy).name = "landing";
        view.Document().Remove(0);
        Check(view.Save() && fs::exists(folder / "landing.json") && !fs::exists(folder / "validation.json"),
            "saving removes the files of the suites renamed or removed");
    }
    {
        EvaluationView reopened(folder, checkpoints, metrics);
        Check(reopened.Document().Suites().size() == 1 && reopened.Document().Suites()[0].name == "landing"
                && !reopened.Dirty(),
            "the folder reads back");
        std::ofstream(folder / "broken.json") << R"({ "schema": "ppokit.eval/1", "suite": "broken",
          "seeds": [1], "episodes": 1, "gates": { "landed.rate": ">= 1" } })";
        bool refused = false;
        try
        {
            EvaluationView broken(folder, checkpoints, metrics);
        }
        catch (std::exception const&)
        {
            refused = true;
        }
        Check(refused, "a suite on an unknown metric is reported when the project opens");
    }
    fs::remove_all(root, ignored);
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " evaluation view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio evaluation view tests passed\n";
    return 0;
}

} // namespace

int main()
{
    try
    {
        return Run();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
