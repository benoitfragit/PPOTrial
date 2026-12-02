/**
 * @file PPOKit/src/schema/train_schema.cpp
 * @brief Parsing and validation of `train.json` (PPO parameters, optimizer and probes).
 */
#include "ppokit/schema/train_schema.hpp"

#include "json_validation.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::schema {
namespace {

using detail::ErrorReporter;
using detail::Json;
using detail::RequireFiniteNumber;
using detail::RequireKnownKeys;
using detail::RequireObject;
using detail::RequirePositiveInteger;

/** @brief Format identifier accepted in the "schema" key. */
constexpr char const* TrainingSchemaVersion = "ppokit.train/1";

/** @brief Edit distance between two short names, for "did you mean" hints. */
std::size_t EditDistance(std::string_view a, std::string_view b)
{
    std::vector<std::size_t> previous(b.size() + 1);
    std::vector<std::size_t> current(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j)
    {
        previous[j] = j;
    }
    for (std::size_t i = 1; i <= a.size(); ++i)
    {
        current[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j)
        {
            std::size_t const substitution = previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            current[j] = std::min({previous[j] + 1, current[j - 1] + 1, substitution});
        }
        std::swap(previous, current);
    }
    return previous[b.size()];
}

/** @brief "unknown PPO parameter", with the closest name when it is a likely typo. */
std::string UnknownParameterMessage(std::string const& name)
{
    std::string closest;
    std::size_t best = 4; // farther than three edits is not a typo
    for (core::PpoParameterSpec const& spec : core::PpoParameterSpecs)
    {
        std::size_t const distance = EditDistance(name, spec.name);
        if (distance < best)
        {
            best = distance;
            closest = spec.name;
        }
    }
    std::string message = "unknown PPO parameter";
    if (!closest.empty())
    {
        message += " (did you mean '" + closest + "'?)";
    }
    return message;
}

/** @brief A number as a user would write it (0.0003, 4096). */
std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(10) << value;
    return text.str();
}

/**
 * @brief The environments stepped together share the rollout equally: its steps are a
 *        multiple of their number. The message proposes the nearest rollouts that are.
 */
void RequireSharedRollout(core::PpoParameterValues const& values, ErrorReporter const& errors)
{
    std::size_t const rollout = values.RolloutSteps();
    std::size_t const environments = values.Environments();
    if (rollout % environments == 0)
    {
        return;
    }
    std::size_t const below = rollout - rollout % environments;
    std::string proposal = "rollout_steps " + std::to_string(below + environments);
    if (below != 0)
    {
        proposal = "rollout_steps " + std::to_string(below) + " or " + std::to_string(below + environments);
    }
    errors.Fail("ppo.environments", std::to_string(environments) + " environments cannot share "
        + std::to_string(rollout) + " rollout steps equally: use " + proposal
        + ", or a number of environments that divides the rollout");
}

/** @brief The "ppo" object: known names only, each value finite, in range and whole when needed. */
core::PpoParameterValues ReadPpoSection(Json const& section, ErrorReporter const& errors)
{
    RequireObject(section, "ppo", errors);
    core::PpoParameterValues values;
    for (auto const& [name, value] : section.items())
    {
        std::string const path = detail::ChildPath("ppo", name);
        auto const parameter = core::FindPpoParameter(name);
        if (!parameter)
        {
            errors.Fail(path, UnknownParameterMessage(name));
        }
        core::PpoParameterSpec const& spec = core::SpecOf(*parameter);
        double const number = RequireFiniteNumber(value, path, errors);
        if (number < spec.minimum || number > spec.maximum)
        {
            errors.Fail(path, Shown(number) + " is outside [" + Shown(spec.minimum) + ", " + Shown(spec.maximum) + "]");
        }
        if (spec.integral && std::floor(number) != number)
        {
            errors.Fail(path, "expected a whole number, got " + Shown(number));
        }
        values.Set(*parameter, number);
    }
    try
    {
        core::ValidatePpoSettings(values.Settings());
    }
    catch (std::invalid_argument const& error)
    {
        errors.Fail("ppo", error.what());
    }
    RequireSharedRollout(values, errors);
    return values;
}

/** @brief The "probes" object: `every`, a positive number of updates. */
std::size_t ReadProbeEvery(Json const& section, ErrorReporter const& errors)
{
    RequireObject(section, "probes", errors);
    RequireKnownKeys(section, {"every"}, "probes", errors);
    if (!section.contains("every"))
    {
        errors.Fail("probes", "set \"every\": the number of updates between two probed updates");
    }
    return RequirePositiveInteger(section.at("every"), "probes.every", errors);
}

/**
 * @brief The "optimizer" object: `adam` ("reference" or "rltools") and an optional `epsilon`,
 *        which defaults to that arithmetic's own (1e-8, or rl_tools' 1e-7).
 */
void ReadOptimizer(Json const& section, core::PpoParameterValues& values, ErrorReporter const& errors)
{
    RequireObject(section, "optimizer", errors);
    RequireKnownKeys(section, {"adam", "epsilon"}, "optimizer", errors);
    core::AdamArithmetic arithmetic = core::AdamArithmetic::Reference;
    if (section.contains("adam"))
    {
        Json const& adam = section.at("adam");
        if (adam == "rltools")
        {
            arithmetic = core::AdamArithmetic::RlTools;
        }
        else if (adam != "reference")
        {
            errors.Fail("optimizer.adam", "expected \"reference\" or \"rltools\"");
        }
    }
    double epsilon = arithmetic == core::AdamArithmetic::RlTools ? core::RlToolsAdamEpsilon
                                                                 : core::PpoSettings{}.adamEpsilon;
    if (section.contains("epsilon"))
    {
        epsilon = RequireFiniteNumber(section.at("epsilon"), "optimizer.epsilon", errors);
    }
    values.SetAdam(arithmetic, epsilon);
    try
    {
        core::ValidatePpoSettings(values.Settings());
    }
    catch (std::invalid_argument const& error)
    {
        errors.Fail("optimizer", error.what());
    }
}

/** @brief Checks the "schema" key of a train.json root. */
void RequireTrainingSchema(Json const& root, ErrorReporter const& errors)
{
    if (!root.contains("schema") || root.at("schema") != TrainingSchemaVersion)
    {
        errors.Fail("schema", std::string("expected \"") + TrainingSchemaVersion + "\"");
    }
}

} // namespace

core::PpoParameterValues ParsePpoParameters(std::string_view text, std::string_view sourceName)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    RequireTrainingSchema(root, errors);
    return root.contains("ppo") ? ReadPpoSection(root.at("ppo"), errors) : core::PpoParameterValues{};
}

std::size_t ParseProbeEvery(std::string_view text, std::string_view sourceName)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    RequireTrainingSchema(root, errors);
    return root.contains("probes") ? ReadProbeEvery(root.at("probes"), errors) : 0;
}

TrainingPlan ParseTrainingPlan(std::string_view text, std::string_view sourceName)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    if (root.contains("curriculum"))
    {
        errors.Fail("curriculum", "a curriculum is not declared in this file: its stages go in the curriculum file "
            "of the project (project.json \"externalCurriculum\": \"curriculum.json\")");
    }
    RequireKnownKeys(root, {"schema", "ppo", "optimizer", "probes"}, "", errors);
    RequireTrainingSchema(root, errors);
    TrainingPlan plan;
    if (root.contains("ppo"))
    {
        plan.ppo = ReadPpoSection(root.at("ppo"), errors);
    }
    if (root.contains("optimizer"))
    {
        ReadOptimizer(root.at("optimizer"), plan.ppo, errors);
    }
    if (root.contains("probes"))
    {
        plan.probeEvery = ReadProbeEvery(root.at("probes"), errors);
    }
    return plan;
}

TrainingPlan LoadTrainingPlan(std::filesystem::path const& path)
{
    return ParseTrainingPlan(detail::ReadTextFile(path), path.filename().string());
}

} // namespace ppokit::schema
