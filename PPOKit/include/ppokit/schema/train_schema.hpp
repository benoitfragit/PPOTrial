/**
 * @file PPOKit/include/ppokit/schema/train_schema.hpp
 * @brief Training plan read from `train.json`: PPO hyper-parameters, optimizer and probes.
 *
 * @code{.json}
 * {
 *   "schema": "ppokit.train/1",
 *   "ppo": { "gamma": 0.995, "rollout_steps": 4096, "actor_learning_rate": 1e-4 },
 *   "optimizer": { "adam": "reference" },
 *   "probes": { "every": 10 }
 * }
 * @endcode
 *
 * A PPO parameter the file does not set takes its default (ppokit/core/ppo_parameters.hpp
 * lists them all). Probes (ppokit/graph/probes.hpp) measure the network blocks every `every`
 * updates; they are off without the section. A curriculum is not declared here: it is the
 * curriculum file of the project (ppokit/runtime/curriculum.hpp).
 */
#pragma once

#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::schema {

/** @brief Validated content of train.json. */
struct TrainingPlan final
{
    /** @brief PPO hyper-parameters: the file's values, defaults for the others. */
    core::PpoParameterValues ppo;
    /** @brief Updates between two probed updates; 0 when the probes are off. */
    std::size_t probeEvery = 0;
};

/** @brief Whether update `update` (counted from 1) is probed with probes every `every` updates. */
constexpr bool ProbesDue(std::size_t every, std::uint64_t update) noexcept
{
    return every != 0 && update % every == 0;
}

/**
 * @brief Reads only the "ppo" section of a train.json text (no task needed).
 * @throws SchemaError naming the faulty key, e.g.
 *         "train.json: ppo.gama: unknown PPO parameter (did you mean 'gamma'?)".
 */
core::PpoParameterValues ParsePpoParameters(std::string_view text, std::string_view sourceName);

/**
 * @brief Reads only the "probes" section of a train.json text (no task needed).
 * @return Updates between two probed updates, 0 when the section is absent.
 */
std::size_t ParseProbeEvery(std::string_view text, std::string_view sourceName);

/**
 * @brief Parses and validates a training plan.
 * @throws SchemaError naming the faulty key, e.g.
 *         "train.json: ppo.gama: unknown PPO parameter (did you mean 'gamma'?)".
 */
TrainingPlan ParseTrainingPlan(std::string_view text, std::string_view sourceName);

/** @brief Reads and parses a training plan file. */
TrainingPlan LoadTrainingPlan(std::filesystem::path const& path);

} // namespace ppokit::schema
