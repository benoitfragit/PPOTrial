/**
 * @file PPOKit/tests/task_rewards_tests.cpp
 * @brief Changing the reward weights of task.json (ppokit/editor/task_rewards.hpp): only the
 *        weights that differ are written, the rest of the file is kept, the result is a task
 *        ppokit-run accepts with the same shapes, and a bad request leaves the file alone.
 */
#include "ppokit/editor/task_rewards.hpp"

#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppokit::editor::WithRewardWeights;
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

/** @brief A task of three channels: a weight, a label with a weight, and the default weight. */
std::string const Task = R"({
  "schema": "ppokit.task/1",
  "name": "landing",
  "observation": { "state": { "fields": ["x", "v"] } },
  "actions": { "controls": { "head": "gaussian", "names": ["elevator"], "bounds": [-1, 1], "map": "clip" } },
  "rewards": { "Path": { "weight": 0.2 }, "Crash": { "label": "Crash on landing", "weight": -5.0 }, "Stop": {} }
})";

std::string Read(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/** @brief The weights that differ are written, and nothing else of the task changes. */
void ChangesTheWeights()
{
    std::string const text = WithRewardWeights(Task, "task.json", {0.1, -5.0, 2.0});
    Json const rewards = Json::parse(text).at("rewards");
    Check(rewards.at("Path").at("weight") == 0.1 && rewards.at("Crash").at("weight") == -5.0
            && rewards.at("Stop").at("weight") == 2.0,
        "each channel takes its weight, a channel that had none included");
    Check(rewards.at("Crash").at("label") == "Crash on landing" && rewards.size() == 3
            && rewards.begin().key() == "Path",
        "labels, channels and their order are kept");
    ppokit::schema::TaskSchema const before = ppokit::schema::ParseTaskSchema(Task, "task.json");
    ppokit::schema::TaskSchema const after = ppokit::schema::ParseTaskSchema(text, "task.json");
    Check(after.rewards[0].weight == 0.1 && after.rewards[2].weight == 2.0 && after.shapeHash == before.shapeHash,
        "the task parser reads the new weights, and the task shapes are the same: saved models still load");
    Json const original = Json::parse(Task);
    Json edited = Json::parse(text);
    edited["rewards"] = original.at("rewards");
    Check(edited == original, "every other section of the task is unchanged");
}

/** @brief The same weights rewrite nothing; a wrong count or a non-finite weight is refused. */
void RefusesAndNoOps()
{
    Check(WithRewardWeights(Task, "task.json", {0.2, -5.0, 1.0}) == Task,
        "the weights the task already has (the default 1 included) return the text unchanged");
    Check(Throws([] { (void)WithRewardWeights(Task, "task.json", {0.1, -5.0}); }, "3 reward weights expected, 2 given"),
        "a wrong number of weights is refused");
    Check(Throws([] {
        (void)WithRewardWeights(Task, "task.json", {0.1, std::numeric_limits<double>::quiet_NaN(), 1.0});
    }, "'Crash' is not a finite number"),
        "a weight that is not a number is refused, with its channel");
    Check(Throws([] { (void)WithRewardWeights("{ not json", "task.json", {1.0}); }, "task.json"),
        "a task that does not parse is refused, with its file");
}

/** @brief The project's file is rewritten atomically; a refused change leaves it alone. */
void SavesInTheProject(fs::path const& root)
{
    fs::create_directories(root);
    std::ofstream(root / "task.json", std::ios::binary) << Task;
    ppokit::schema::Project project;
    project.root = root;
    ppokit::editor::SaveRewardWeights(project, {0.1, -5.0, 1.0});
    Check(Json::parse(Read(project.Task())).at("rewards").at("Path").at("weight") == 0.1,
        "the task.json of the project holds the new weight");
    std::string const saved = Read(project.Task());
    ppokit::editor::SaveRewardWeights(project, {0.1, -5.0, 1.0});
    Check(Read(project.Task()) == saved, "saving the weights the task already has does not rewrite the file");
    Check(Throws([&project] { ppokit::editor::SaveRewardWeights(project, {0.1}); }, "3 reward weights expected")
            && Read(project.Task()) == saved,
        "a refused change leaves the file as it was");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path()
        / ("ppokit_task_rewards_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try
    {
        ChangesTheWeights();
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
        std::cerr << failures << " task reward check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit task reward tests passed\n";
    return EXIT_SUCCESS;
}
