/**
 * @file Examples/Cloudbreak/Tools/task_weights.hpp
 * @brief The reward weights an audit tool weighs with: those of the audited project's task.json.
 */
#pragma once

#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppo::examples::cloudbreak {

/**
 * @brief The reward weights of a project's task.json, the only place they are read from (what
 *        ppokit-run gives the environment), for a tool built with `Channels` reward channels.
 * @throws std::runtime_error when task.json declares another number of channels;
 *         ppokit::schema::SchemaError when it cannot be read.
 */
template <std::size_t Channels>
std::array<double, Channels> TaskWeights(std::string const& project)
{
    std::vector<double> const values =
        ppokit::schema::RewardWeights(ppokit::schema::LoadTaskSchema(project + "/task.json"));
    if (values.size() != Channels)
    {
        throw std::runtime_error(project + "/task.json does not declare the reward channels this tool was built with");
    }
    std::array<double, Channels> weights{};
    std::copy(values.begin(), values.end(), weights.begin());
    return weights;
}

} // namespace ppo::examples::cloudbreak
