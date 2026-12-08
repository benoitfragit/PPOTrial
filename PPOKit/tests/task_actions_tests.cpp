/**
 * @file PPOKit/tests/task_actions_tests.cpp
 * @brief Changing the kind of an action of task.json (ppokit/editor/task_actions.hpp): the
 *        group is rewritten for its new head, the rest of the file is kept, the result is a
 *        task ppokit-run accepts, and the task shapes change (former checkpoints no longer fit).
 */
#include "ppokit/editor/task_actions.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppokit::editor::ActionKind;
using ppokit::editor::WithActionKind;
using ppokit::schema::ActionHead;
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

/** @brief True when `call` throws a std::exception whose message contains `expected`. */
template<typename Call>
bool Throws(Call&& call, std::string const& expected)
{
    try
    {
        call();
    }
    catch (std::exception const& error)
    {
        bool const matches = std::string(error.what()).find(expected) != std::string::npos;
        if (!matches)
        {
            std::cerr << "  message was: " << error.what() << '\n';
        }
        return matches;
    }
    return false;
}

/** @brief A task with a continuous group of two components and an on/off group. */
std::string const Task = R"({
  "schema": "ppokit.task/1",
  "name": "landing",
  "observation": { "state": { "fields": ["x", "v"] } },
  "actions": {
    "controls": { "head": "gaussian", "names": ["elevator", "throttle"], "bounds": [-1, 1], "map": "clip" },
    "gear": { "head": "bernoulli", "on_zero": true, "names": ["gear"] }
  },
  "rewards": { "Path": { "weight": 4.0 }, "Crash": {} }
})";

Json Action(std::string const& text, std::string const& group)
{
    return Json::parse(text).at("actions").at(group);
}

std::string Read(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void Write(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

/** @brief Each kind keeps only the keys its head accepts, and the result is a valid task. */
void ChangesTheGroup()
{
    // On/off becomes continuous: "on_zero" goes, the bounds of every project come.
    std::string const continuous = WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Gaussian});
    Json const gear = Action(continuous, "gear");
    Check(gear.at("head") == "gaussian" && !gear.contains("on_zero") && gear.at("bounds") == Json::array({-1.0, 1.0})
            && gear.at("map") == "clip" && gear.at("names") == Json::array({"gear"}),
        "an on/off action becomes continuous, clipped to [-1, 1], with its component names");

    // Continuous becomes on/off: bounds and mapping go.
    std::string const onOff = WithActionKind(Task, "task.json", "controls", ActionKind{ActionHead::Bernoulli});
    Json const controls = Action(onOff, "controls");
    Check(controls.at("head") == "bernoulli" && !controls.contains("bounds") && !controls.contains("map")
            && controls.at("names").size() == 2,
        "a continuous action becomes on/off without bounds or mapping");

    // On/off becomes a choice among three, then a choice among four, then continuous again.
    std::string const choice = WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Categorical, 3});
    Check(Action(choice, "gear").at("head") == "categorical" && Action(choice, "gear").at("categories") == 3
            && !Action(choice, "gear").contains("on_zero"),
        "an on/off action becomes a choice among the categories asked for");
    std::string const wider = WithActionKind(choice, "task.json", "gear", ActionKind{ActionHead::Categorical, 4});
    Check(Action(wider, "gear").at("categories") == 4, "the number of categories of a choice can be changed");
    std::string const back = WithActionKind(wider, "task.json", "gear", ActionKind{ActionHead::Gaussian});
    Check(!Action(back, "gear").contains("categories"), "a choice that becomes continuous loses its categories");

    // The rest of the file is untouched, in the order of the file.
    Json const before = Json::parse(Task);
    Json after = Json::parse(continuous);
    Check(after.at("actions").at("controls") == before.at("actions").at("controls")
            && after.at("rewards") == before.at("rewards") && after.at("observation") == before.at("observation")
            && after.begin().key() == "schema" && std::next(after.at("actions").begin()).key() == "gear",
        "the other groups and sections of task.json are kept, in the order of the file");

    // The task shapes change: a checkpoint saved for the former kind no longer fits.
    auto const formerShapes = ppokit::schema::ShapeHash(ppokit::schema::ParseTaskSchema(Task, "task.json"));
    auto const newShapes = ppokit::schema::ShapeHash(ppokit::schema::ParseTaskSchema(continuous, "task.json"));
    Check(formerShapes != newShapes, "changing the kind of an action changes the shape hash of the task");
}

/** @brief Nothing is rewritten for the kind a group already has; what the parser refuses is not returned. */
void RefusesAndNoOps()
{
    Check(WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Bernoulli}) == Task
            && WithActionKind(Task, "task.json", "controls", ActionKind{ActionHead::Gaussian}) == Task,
        "the kind a group already has leaves the text as it is, byte for byte");
    Check(Throws([] { WithActionKind(Task, "task.json", "flaps", ActionKind{ActionHead::Bernoulli}); },
              "no action group 'flaps'"),
        "an unknown group is refused");
    Check(Throws([] { WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Categorical, 1}); }, "categories"),
        "a choice with fewer than 2 categories is refused by the task parser");
    Check(Throws([] { WithActionKind("not json", "task.json", "gear", ActionKind{}); }, "no action group"),
        "a text that is not a task is refused");
}

/** @brief The project's file is rewritten once, whole; its saved models are listed for the confirmation. */
void SavesInTheProject(fs::path const& root)
{
    ppokit::schema::Project project;
    project.root = root;
    Write(project.Task(), Task);
    Check(ppokit::editor::ModelsBoundToTask(project).empty(), "a project without saved models has none to warn about");
    Write(project.LatestCheckpoint(), "training");
    Write(project.Policy(), "policy");
    Write(project.Checkpoints() / "best" / "policy.ppokit", "best policy");
    Write(project.Checkpoints() / "best" / "training.ppokit", "best training");
    Write(project.Checkpoints() / "best" / "validation.json", "{}");
    Write(project.Checkpoints() / "metrics.jsonl", "journal");
    auto const models = ppokit::editor::ModelsBoundToTask(project);
    Check(models.size() == 4, "the latest checkpoint and policy and the two files of the BEST are bound to the task");

    ppokit::editor::SaveActionKind(project, "gear", ActionKind{ActionHead::Gaussian});
    ppokit::schema::TaskSchema const saved = ppokit::schema::LoadTaskSchema(project.Task());
    bool continuous = false;
    for (ppokit::schema::ActionGroup const& group : saved.actions)
    {
        continuous = continuous || (group.name == "gear" && group.head == ActionHead::Gaussian
            && ppokit::editor::ActionKindOf(group).head == ActionHead::Gaussian);
    }
    Check(continuous, "the saved task.json is read back with the new kind");
    std::size_t files = 0;
    for (auto const& entry : fs::directory_iterator(root))
    {
        files += entry.is_regular_file() ? 1U : 0U;
    }
    Check(files == 1, "task.json is replaced whole, leaving no temporary file");

    std::string const text = Read(project.Task());
    Check(Throws([&] { ppokit::editor::SaveActionKind(project, "flaps", ActionKind{}); }, "no action group")
            && Read(project.Task()) == text,
        "a refused change leaves task.json as it was");
    ppokit::editor::SaveActionKind(project, "gear", ActionKind{ActionHead::Gaussian});
    Check(Read(project.Task()) == text, "saving the kind a group already has does not rewrite the file");
    Check(std::string(ppokit::editor::ActionKindLabel(ActionHead::Gaussian)) == "continuous"
            && std::string(ppokit::editor::ActionKindLabel(ActionHead::Bernoulli)) == "on/off"
            && std::string(ppokit::editor::ActionKindLabel(ActionHead::Categorical)) == "choice",
        "each kind has its label");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path()
        / ("ppokit_task_actions_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try
    {
        ChangesTheGroup();
        RefusesAndNoOps();
        SavesInTheProject(root);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " task action check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit task action tests passed\n";
    return EXIT_SUCCESS;
}
