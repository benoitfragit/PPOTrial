/**
 * @file PPOKit/src/editor/task_actions.cpp
 * @brief Changing the kind of an action group of task.json.
 */
#include "ppokit/editor/task_actions.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <system_error>

namespace ppokit::editor {
namespace {

/** @brief Keeps the keys of task.json in the order of the file. */
using OrderedJson = nlohmann::ordered_json;

/** @brief Bounds a group gets when it becomes continuous: the convention of every project. */
constexpr double DefaultLowerBound = -1.0;
constexpr double DefaultUpperBound = 1.0;

/** @brief Removes from `group` the keys that the head `head` does not accept (task_schema.cpp, ReadActionGroup). */
void EraseKeysOfOtherKinds(OrderedJson& group, schema::ActionHead head)
{
    if (head != schema::ActionHead::Gaussian)
    {
        group.erase("bounds");
        group.erase("map");
    }
    if (head != schema::ActionHead::Bernoulli)
    {
        group.erase("on_zero");
    }
    if (head != schema::ActionHead::Categorical)
    {
        group.erase("categories");
        group.erase("mask");
    }
}

/** @brief Whether the group of the file already has `kind`. */
bool HasKind(OrderedJson const& group, ActionKind const& kind)
{
    if (!group.contains("head") || group.at("head") != schema::ActionHeadName(kind.head))
    {
        return false;
    }
    return kind.head != schema::ActionHead::Categorical
        || (group.contains("categories") && group.at("categories") == kind.categories);
}

std::string ReadText(std::filesystem::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("cannot read " + file.string());
    }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

} // namespace

char const* ActionKindLabel(schema::ActionHead head) noexcept
{
    switch (head)
    {
    case schema::ActionHead::Gaussian:
        return "continuous";
    case schema::ActionHead::Bernoulli:
        return "on/off";
    case schema::ActionHead::Categorical:
        return "choice";
    }
    return "";
}

ActionKind ActionKindOf(schema::ActionGroup const& group) noexcept
{
    ActionKind kind;
    kind.head = group.head;
    if (group.head == schema::ActionHead::Categorical)
    {
        kind.categories = group.categories;
    }
    return kind;
}

std::string WithActionKind(std::string const& taskText, std::string const& source, std::string const& group,
    ActionKind const& kind)
{
    OrderedJson document = OrderedJson::parse(taskText, nullptr, false);
    if (!document.is_object() || !document.contains("actions") || !document.at("actions").is_object()
        || !document.at("actions").contains(group) || !document.at("actions").at(group).is_object())
    {
        throw std::runtime_error(source + ": no action group '" + group + "'");
    }
    OrderedJson& action = document.at("actions").at(group);
    if (HasKind(action, kind))
    {
        return taskText;
    }
    action["head"] = schema::ActionHeadName(kind.head);
    EraseKeysOfOtherKinds(action, kind.head);
    if (kind.head == schema::ActionHead::Gaussian && !action.contains("bounds"))
    {
        action["bounds"] = {DefaultLowerBound, DefaultUpperBound};
        action["map"] = "clip";
    }
    if (kind.head == schema::ActionHead::Categorical)
    {
        action["categories"] = kind.categories;
    }
    std::string text = document.dump(2) + "\n";
    // The parser of ppokit-run decides: a task it refuses is never returned.
    (void)schema::ParseTaskSchema(text, source);
    return text;
}

void SaveActionKind(schema::Project const& project, std::string const& group, ActionKind const& kind)
{
    std::filesystem::path const file = project.Task();
    std::string const current = ReadText(file);
    std::string const changed = WithActionKind(current, file.filename().string(), group, kind);
    if (changed == current)
    {
        return;
    }
    artifacts::WriteFileAtomically(
        file, [&changed](std::ostream& out) { out << changed; }, artifacts::AtomicWriteOptions::Binary(), "task.json");
}

std::vector<std::filesystem::path> ModelsBoundToTask(schema::Project const& project)
{
    std::vector<std::filesystem::path> candidates{project.LatestCheckpoint(), project.Policy(), project.TrainingPolicy()};
    std::error_code error;
    std::filesystem::path const best = project.Checkpoints() / "best";
    if (std::filesystem::is_directory(best, error))
    {
        for (std::filesystem::directory_entry const& entry : std::filesystem::directory_iterator(best, error))
        {
            // Manifests describe the BEST; its policy and training checkpoint are the models.
            if (entry.is_regular_file(error) && entry.path().extension() != ".json")
            {
                candidates.push_back(entry.path());
            }
        }
    }
    std::vector<std::filesystem::path> models;
    for (std::filesystem::path const& file : candidates)
    {
        bool const known = std::find(models.begin(), models.end(), file) != models.end();
        if (!known && std::filesystem::is_regular_file(file, error))
        {
            models.push_back(file);
        }
    }
    std::sort(models.begin(), models.end());
    return models;
}

} // namespace ppokit::editor
