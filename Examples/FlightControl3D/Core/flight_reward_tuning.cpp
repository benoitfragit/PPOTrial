// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_reward_tuning.cpp
 * @brief Validation of a weight edit and update of the checkpoint signature.
 *
 * Read next: flight_reward_tuning.hpp, flight_config.cpp (Signature).
 */
#include "flight_reward_tuning.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <stdexcept>

namespace ppo::examples::flight {

Config WithRewardTuning(Config const& current, std::size_t index, double value)
{
    if (index >= RewardCount || !std::isfinite(value))
    {
        throw std::invalid_argument("Invalid reward setting");
    }
    // Edit a copy: a refused value leaves the caller's configuration untouched.
    Config next = current;
    next.reward.weights[index] = value;
    Validate(next);
    // The signature carries the reward section, so a weight edit changes it (not the contract string).
    auto signature = nlohmann::json::parse(next.checkpointSignature);
    signature.at("reward").at("weights").at(RewardNames[index]) = value;
    next.checkpointSignature = signature.dump();
    return next;
}
} // namespace ppo::examples::flight
