/**
 * @file PPOKit/tests/settings_layout_tests.cpp
 * @brief The studio's settings forms: which values become rows, tables or groups, how they
 *        are worded, and the curriculum progress in sentences.
 */
#include "ppokit/editor/settings_layout.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using ppokit::editor::CompactValue;
using ppokit::editor::FieldCaption;
using ppokit::editor::KindOf;
using ppokit::editor::LayOutRecords;
using ppokit::editor::RecordNamed;
using ppokit::editor::SettingsJson;
using ppokit::editor::SettingsKind;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void CaptionsReadAsWords()
{
    Check(FieldCaption("thresholdPercent") == "Threshold percent", "camel case becomes words");
    Check(FieldCaption("max_seconds") == "Max seconds", "underscores become spaces");
    Check(FieldCaption("gear-up-share") == "Gear up share", "dashes become spaces");
    Check(FieldCaption("id") == "Id" && FieldCaption("").empty(), "short and empty keys");
    Check(FieldCaption("targetKL") == "Target KL" && FieldCaption("KLLimit") == "KL limit"
            && FieldCaption("useGAE") == "Use GAE" && FieldCaption("planB") == "Plan B",
        "acronyms keep their capitals");
    Check(FieldCaption("stage2Updates") == "Stage2 updates", "a digit ends a word");
    Check(FieldCaption("Already Words") == "Already Words", "a caption with spaces is left alone");
}

void ValuesReadOnOneLine()
{
    Check(CompactValue(7000.0) == "7000" && CompactValue(0.92) == "0.92" && CompactValue(30) == "30",
        "numbers as a person writes them");
    Check(CompactValue(true) == "yes" && CompactValue(false) == "no", "switches");
    Check(CompactValue("approach") == "approach" && CompactValue("") == "-" && CompactValue(nullptr) == "-",
        "texts without quotes, nothing as a dash");
    Check(CompactValue(SettingsJson::parse("[8.0, 12.0]")) == "[8, 12]"
            && CompactValue(SettingsJson::array()) == "-", "a list of plain values");
    Check(CompactValue(SettingsJson::parse(R"({"start_distance": [0.2, 0.5], "wind": false})"))
            == "start_distance [0.2, 0.5], wind no", "an object as its fields");
    Check(CompactValue(SettingsJson::parse(R"({"a": {"b": 1}, "c": {}})")) == "a (b 1), c -",
        "a nested object is bracketed");
    using ppokit::editor::SummaryIsComplete;
    Check(SummaryIsComplete(3) && SummaryIsComplete(SettingsJson::parse("[1, 2]"))
            && SummaryIsComplete(SettingsJson::parse(R"({"a": {"b": [1, 2]}})")), "plain values, lists and objects are said in full");
    Check(!SummaryIsComplete(SettingsJson::parse(R"([{"a": 1}])"))
            && !SummaryIsComplete(SettingsJson::parse(R"({"agents": [{"role": "leader"}]})")),
        "a list of structures is only counted, wherever it is");
    Check(CompactValue(SettingsJson::parse(R"([{"a": 1}, {"a": 2}])")) == "2 entries"
            && CompactValue(SettingsJson::parse("[[1, 2]]")) == "1 entry", "a list of structures is counted");
}

void LongTextsAreCut()
{
    using ppokit::editor::ShortenText;
    Check(ShortenText("short", 10) == "short" && ShortenText("exactly 10", 10) == "exactly 10",
        "a text within the limit is whole");
    Check(ShortenText("0123456789abcdef", 10) == "0123456789... (16 characters)", "a long text is cut and counted");
    // "é" is two bytes: a cut in its middle moves back before it.
    Check(ShortenText("abc\xC3\xA9" "def", 4) == "abc... (8 characters)", "a UTF-8 character is never cut in two");
    Check(ShortenText("\xC3\xA9\xC3\xA9", 1) == "... (4 characters)" && ShortenText("", 0).empty(), "edge cases");
}

void ShapesChooseTheLayout()
{
    Check(KindOf(3) == SettingsKind::Field && KindOf("text") == SettingsKind::Field
            && KindOf(SettingsJson::parse("[1500, 3000]")) == SettingsKind::Field
            && KindOf(SettingsJson::object()) == SettingsKind::Field
            && KindOf(SettingsJson::array()) == SettingsKind::Field, "plain values and short lists are rows");
    SettingsJson const stages = SettingsJson::parse(R"([
        {"bearingDegrees": [8, 12], "kind": "approach", "name": "offset"},
        {"bearingDegrees": [0, 12], "kind": "approach", "name": "high-far", "gearUpShare": 0.5}])");
    Check(KindOf(stages) == SettingsKind::Records, "a list of objects is a table");
    auto const table = LayOutRecords(stages);
    Check(!table.keyed && table.rows == std::vector<std::string>{"0", "1"}, "rows of a list are its indexes");
    Check(table.columns == std::vector<std::string>{"name", "bearingDegrees", "kind", "gearUpShare"},
        "the naming field comes first, then the fields in the order of the file, whichever record has them");
    Check(RecordNamed(stages, "high-far") == std::size_t{1} && !RecordNamed(stages, "absent"),
        "a record is found by its name");

    SettingsJson const gates = SettingsJson::parse(R"([{"id": "1v0", "blue": 1}, {"id": "2v0", "blue": 2}])");
    Check(LayOutRecords(gates).columns.front() == "id" && RecordNamed(gates, "2v0") == std::size_t{1},
        "\"id\" names a record when there is no \"name\"");

    SettingsJson const entities = SettingsJson::parse(R"({
        "blue_objective": {"type": "Objective", "side": "Friend"},
        "red_template": {"type": "Mobile", "side": "Foe", "speed": 12}})");
    Check(KindOf(entities) == SettingsKind::Records, "an object of similar objects is a table");
    auto const keyed = LayOutRecords(entities);
    Check(keyed.keyed && keyed.rows == std::vector<std::string>{"blue_objective", "red_template"}
            && keyed.columns == std::vector<std::string>{"type", "side", "speed"}, "its member keys name the rows");
    Check(RecordNamed(entities, "red_template") == std::size_t{1}, "a keyed record is found by its key");

    SettingsJson const sections = SettingsJson::parse(R"({"ppo": {"epochs": 4}, "curriculum": {"levels": 6}})");
    Check(KindOf(sections) == SettingsKind::Group, "objects with nothing in common are groups, not a table");
    Check(KindOf(SettingsJson::parse(R"({"only": {"a": 1}})")) == SettingsKind::Group, "one object is a group");
    Check(KindOf(SettingsJson::parse(R"([[1, 2], [3, 4]])")) == SettingsKind::Group
            && KindOf(SettingsJson::parse(R"([1, {"a": 2}])")) == SettingsKind::Group, "mixed lists are groups");

    SettingsJson wide = SettingsJson::array({SettingsJson::object()});
    for (std::size_t field = 0; field <= ppokit::editor::MaximumRecordColumns; ++field)
    {
        wide[0]["field" + std::to_string(field)] = field;
    }
    Check(KindOf(wide) == SettingsKind::Group, "a record too wide for a table is a group");

    // Stages of different kinds: more fields than columns, a few of them shared by all.
    SettingsJson varied = SettingsJson::array();
    for (std::size_t stage = 0; stage < 4; ++stage)
    {
        SettingsJson record{{"gearUpShare", 0.5}, {"kind", "approach"}, {"name", "stage" + std::to_string(stage)}};
        for (std::size_t field = 0; field < 4; ++field)
        {
            record["own" + std::to_string(stage) + "Field" + std::to_string(field)] = {1.0, 2.0};
        }
        varied.push_back(record);
    }
    varied[1]["deckMotion"] = {{"speedMps", 6.0}};
    Check(KindOf(varied) == SettingsKind::Records, "varied records with shared fields are still a table");
    auto const shared = LayOutRecords(varied);
    Check(shared.others && shared.columns == std::vector<std::string>{"name", "gearUpShare", "kind"},
        "its columns are the fields every record has, the naming field first");
    Check(ppokit::editor::OtherFields(varied[0], shared)
            == "Own0 field0 [1, 2], Own0 field1 [1, 2], Own0 field2 [1, 2], Own0 field3 [1, 2]"
            && ppokit::editor::OtherFields(varied[1], shared).find("Deck motion (speedMps 6)") != std::string::npos,
        "the other fields of a record are said on one line");
    Check(!table.others && ppokit::editor::OtherFields(stages[0], table) == "-",
        "a table with a column per field has no other fields");
    bool refused = false;
    try { (void)LayOutRecords(sections); }
    catch (std::invalid_argument const&) { refused = true; }
    Check(refused && !RecordNamed(sections, "ppo"), "only a collection of records is laid out as a table");
}

void ProgressIsSaidInSentences()
{
    using ppokit::editor::ReadCurriculumProgress;
    SettingsJson status = SettingsJson::parse(R"({
        "schema": "ppokit.curriculum-status/1", "plan": "reach-distance", "stage": "near", "active_stage": "near",
        "index": 0, "count": 2, "completed": false, "window": {"episodes": 31, "successes": 22},
        "updates": {"stage_start": 0, "last": 12},
        "criterion": {"source": "episode", "threshold": 0.8, "window": 50, "updates": 0, "suite": "", "metric": "success",
            "auto_advance": true, "max_seconds": 0.0},
        "last_evaluation": "", "reason": "Maintained: 22/31 successes; validation requires 80% over 50 episodes."})");
    auto progress = ReadCurriculumProgress(status);
    Check(progress && progress->position == "Stage 1 of 2: near" && progress->stage == "near" && progress->index == 0
            && progress->count == 2 && !progress->completed, "the stage and its place");
    Check(progress && progress->rule == "Moves on when 80 % of 50 episodes succeed."
            && progress->window == "Current window: 22 successes in 31 episodes."
            && progress->reason.find("Maintained: 22/31") == 0, "an episode rule, its window and the last decision");
    Check(progress && progress->summary == "curriculum stage 1 of 2 (near) \xC2\xB7 71 % success, next stage at 80 %",
        "the standing in a few words, with the success of the window and the threshold");

    status["stage"] = "2v1";
    status["active_stage"] = "1v0";
    status["index"] = 3;
    status["count"] = 14;
    status["criterion"] = SettingsJson::parse(R"({"source": "evaluation", "threshold": 0.75, "window": 1, "updates": 0,
        "suite": "validation", "metric": "mission_success.rate", "auto_advance": false, "max_seconds": 14400.0})");
    progress = ReadCurriculumProgress(status);
    Check(progress && progress->position == "Stage 4 of 14: 2v1 (now rehearsing 1v0)", "a rehearsed stage is named");
    Check(progress && progress->summary == "curriculum stage 4 of 14 (2v1)", "without an episode window the summary keeps the stage");
    Check(progress && progress->rule == "Moves on when mission_success.rate reaches 0.75 in the 'validation' "
            "evaluation. Automatic promotion is off: the stage is held. Time limit: 4 h." && progress->window.empty(),
        "an evaluation rule, a held stage and a time limit; no episode window");

    status["criterion"] = SettingsJson::parse(R"({"source": "updates", "updates": 200, "max_seconds": 90.0})");
    progress = ReadCurriculumProgress(status);
    Check(progress && progress->rule == "Moves on after 200 updates. Time limit: 1.5 min.", "an update budget");

    status["completed"] = true;
    progress = ReadCurriculumProgress(status);
    Check(progress && progress->completed && progress->position == "Completed: all 14 stages validated"
            && progress->rule.empty() && progress->summary == "curriculum completed (14 stages)",
        "a completed curriculum has no rule left");

    Check(!ReadCurriculumProgress(SettingsJson::parse(R"({"schema": "ppokit.curriculum-state/1"})"))
            && !ReadCurriculumProgress(SettingsJson::array()) && !ReadCurriculumProgress(nullptr),
        "another document is not a status");
    Check(!ReadCurriculumProgress(SettingsJson::parse(R"({"schema": "ppokit.curriculum-status/1", "index": "two"})")),
        "a status with a field of another type is refused, not guessed");

    // The rule of a stage of a plan, with the words of the rule of a status.
    ppokit::runtime::OrchestrationStage stage;
    stage.name = "near";
    stage.promotion.source = ppokit::runtime::PromotionSource::Episode;
    stage.promotion.window = 50;
    stage.promotion.threshold = 0.8;
    Check(ppokit::editor::PromotionRule(stage) == "Moves on when 80 % of 50 episodes succeed.",
        "the rule of a stage that counts episodes");
    stage.promotion.source = ppokit::runtime::PromotionSource::Evaluation;
    stage.promotion.suite = "validation";
    stage.promotion.metric = "mission_success.rate";
    stage.promotion.threshold = 0.75;
    stage.autoAdvance = false;
    stage.maximumSeconds = 14400.0;
    Check(ppokit::editor::PromotionRule(stage) == "Moves on when mission_success.rate reaches 0.75 in the 'validation' "
            "evaluation. Automatic promotion is off: the stage is held. Time limit: 4 h.",
        "the rule of a stage validated by an evaluation, held, with a time limit");
    stage.promotion.source = ppokit::runtime::PromotionSource::Updates;
    stage.promotion.updates = 200;
    stage.autoAdvance = true;
    stage.maximumSeconds = 0.0;
    Check(ppokit::editor::PromotionRule(stage) == "Moves on after 200 updates.", "the rule of a stage with an update budget");
}

} // namespace

int main()
{
    CaptionsReadAsWords();
    ValuesReadOnOneLine();
    LongTextsAreCut();
    ShapesChooseTheLayout();
    ProgressIsSaidInSentences();
    if (failures != 0)
    {
        std::cerr << failures << " settings layout check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit settings layout tests passed\n";
    return EXIT_SUCCESS;
}
