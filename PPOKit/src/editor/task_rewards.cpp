/**
 * @file PPOKit/src/editor/task_rewards.cpp
 * @brief Changing the reward weights of task.json.
 */
#include "ppokit/editor/task_rewards.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace ppokit::editor {
namespace {

/** @brief Keeps the keys of task.json in the order of the file. */
using OrderedJson = nlohmann::ordered_json;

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

std::string WithRewardWeights(std::string const& taskText, std::string const& source,
    std::vector<double> const& weights)
{
    // The parser of ppokit-run reads the channels and their weights: the order and the
    // defaults are its own.
    schema::TaskSchema const task = schema::ParseTaskSchema(taskText, source);
    if (weights.size() != task.rewards.size())
    {
        throw std::runtime_error(source + ": " + std::to_string(task.rewards.size()) + " reward weights expected, "
            + std::to_string(weights.size()) + " given");
    }
    OrderedJson document = OrderedJson::parse(taskText);
    bool changed = false;
    for (std::size_t channel = 0; channel < weights.size(); ++channel)
    {
        if (!std::isfinite(weights[channel]))
        {
            throw std::runtime_error(source + ": the weight of reward channel '" + task.rewards[channel].name
                + "' is not a finite number");
        }
        if (weights[channel] != task.rewards[channel].weight)
        {
            document.at("rewards").at(task.rewards[channel].name)["weight"] = weights[channel];
            changed = true;
        }
    }
    if (!changed)
    {
        return taskText;
    }
    std::string text = document.dump(2) + "\n";
    (void)schema::ParseTaskSchema(text, source);
    return text;
}

void SaveRewardWeights(schema::Project const& project, std::vector<double> const& weights)
{
    std::filesystem::path const file = project.Task();
    std::string const current = ReadText(file);
    std::string const changed = WithRewardWeights(current, file.filename().string(), weights);
    if (changed == current)
    {
        return;
    }
    artifacts::WriteFileAtomically(
        file, [&changed](std::ostream& out) { out << changed; }, artifacts::AtomicWriteOptions::Binary(), "task.json");
}

} // namespace ppokit::editor
