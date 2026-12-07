/**
 * @file flight_reward_tuning.hpp
 * @brief Replacement of the reward channel weights by those of the project's task.json.
 *
 * Role in the chain: task.json -> ppokit-run (before the first episode of a training, a
 * resumed one, an evaluation or play) -> environment DLL -> **tuning** -> environment. A
 * weight is validated against the full configuration and recorded in the checkpoint
 * signature. Only the existing weights are replaced: no channel, formula or normalization
 * is added.
 *
 * Read next: flight_reward_tuning.cpp, Environment/flight_environment_library.cpp (SetWeights).
 */
#pragma once

#include "flight_config.hpp"

namespace ppo::examples::flight {

/**
 * @brief Validate the weight of one channel and update the checkpoint contract.
 * @param current Active configuration.
 * @param index Existing channel index, in Reward order.
 * @param value Weight of task.json for that channel.
 * @return Updated validated configuration.
 * @throws std::invalid_argument for an unknown index, a non-finite value or an invalid configuration.
 */
Config WithRewardTuning(Config const& current, std::size_t index, double value);

} // namespace ppo::examples::flight
