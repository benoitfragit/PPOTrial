// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_reward_tuning.hpp
 * @brief Editing of the existing reward channel weights while a run trains.
 *
 * Role in the chain: PPOKit Studio weight request -> ppokit-run -> environment DLL ->
 * **tuning** -> environment. An edit is validated against the full configuration (so a sign
 * that is not allowed is refused) and written into Config::checkpointSignature, which keeps
 * that text consistent with the active weights. Only the existing weights can be edited: no
 * channel, formula or normalization is added.
 *
 * Read next: flight_reward_tuning.cpp, RL/Environment/flight_environment_library.cpp (SetWeights).
 */
#pragma once

#include "flight_config.hpp"

namespace ppo::examples::flight {

/**
 * @brief Validate a single adjustment and update the checkpoint signature.
 * @param current Active configuration.
 * @param index Existing channel index, in Reward order.
 * @param value Requested value.
 * @return Updated validated configuration.
 * @throws std::invalid_argument for an unknown index, a non-finite value or an invalid configuration.
 */
Config WithRewardTuning(Config const& current, std::size_t index, double value);

} // namespace ppo::examples::flight
