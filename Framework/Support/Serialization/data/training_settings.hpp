// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Support/Serialization/data/training_settings.hpp
 * @brief Application-independent training settings parsed from the version 2 JSON.
 *
 * Reward channel identities are supplied by the model in their actual order.
 */
#pragma once
#include <filesystem>
#include <string>
#include <vector>

namespace ppo::serialization {

/** @brief The training settings of an Airspace agent (config/rewards.json of its project). */
struct TrainingSettings
{
    /** @brief Steps of one rollout: the episode's step limit under ppokit-run. */
    long long rolloutSteps{ 0 };
    /** @brief Bound of the step's reward, |reward| <= rewardClamp. */
    float rewardClamp{ 0.F };
    /** @brief Weights of the reward channels, in the model's order. */
    std::vector<float> rewardWeights{};
};

/**
 * @brief The settings of a rewards.json.
 * @param file The file, whose weights have exactly the names of the channels.
 * @param rewardNames The reward channels of the model, in their order.
 * @throws std::runtime_error naming the file, the key and the value it refuses.
 */
TrainingSettings LoadTrainingSettings(
    std::filesystem::path const& file, std::vector<std::string> const& rewardNames);

} // namespace ppo::serialization
