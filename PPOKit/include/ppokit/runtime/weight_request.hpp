/**
 * @file PPOKit/include/ppokit/runtime/weight_request.hpp
 * @brief Changing reward weights while a run trains: the request and its answer.
 * @details The studio sends a request on the control channel of the run it supervises
 * (ppokit/ipc/control.hpp). Only the channels to change are listed. At its next update
 * boundary the run applies the request or refuses it, and answers with the same id,
 * whether it was applied and why not. An applied change is also a `weights` event of the
 * journal, so the dashboard draws it.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::runtime {

/** @brief One weight to change: channel index (journal order) and new weight. */
using ChannelWeight = std::pair<std::size_t, double>;

/** @brief A request the run has taken. */
struct WeightRequest final
{
    std::uint64_t id = 0;
    std::vector<ChannelWeight> weights;
};

/** @brief The run's answer to a request. */
struct WeightAnswer final
{
    std::uint64_t id = 0;
    bool applied = false;
    /** @brief Why it was refused, or a short confirmation. */
    std::string message;
};

} // namespace ppokit::runtime
