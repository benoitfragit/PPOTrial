// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Support/Serialization/src/training_settings.cpp
 * @brief Single-format typed PPO parameter serialization, C++17.
 */
#include "training_settings.hpp"

#include "settings_object.hpp"

#include <stdexcept>
#include <unordered_set>

namespace ppo::serialization {

namespace {
/** @brief Refuses reward channels without a name or with the same name. */
void CheckRewardContract(std::vector<std::string> const& names)
{
    if (names.empty())
        throw std::invalid_argument("reward channel names must be provided");

    std::unordered_set<std::string> unique;
    for (auto const& name : names)
        if (name.empty() || !unique.insert(name).second)
            throw std::invalid_argument("reward channel names must be unique and nonempty");
}

/** @brief A number of the file, where true and false also stand for 1 and 0. */
template<typename Number>
Number ReadNumber(SettingsObject const& object, std::string const& key)
{
    nlohmann::json const& value = object.Value(key);
    if (!value.is_number() && !value.is_boolean())
        object.Fail(key, "is not a number");
    return value.get<Number>();
}
}

TrainingSettings LoadTrainingSettings(
    std::filesystem::path const& file, std::vector<std::string> const& rewardNames)
{
    CheckRewardContract(rewardNames);
    SettingsObject const document = SettingsObject::Open(file);

    TrainingSettings settings{};
    SettingsObject const training = document.Object("training");
    settings.rolloutSteps = ReadNumber<long long>(training, "rolloutSteps");
    if (settings.rolloutSteps <= 0)
        training.Fail("rolloutSteps", "is not above 0");

    SettingsObject const rewards = document.Object("rewards");
    settings.rewardClamp = ReadNumber<float>(rewards, "clamp");
    SettingsObject const weights = rewards.Object("weights");
    for (auto const& name : rewardNames)
        settings.rewardWeights.push_back(ReadNumber<float>(weights, name));
    weights.Finish();
    return settings;
}
} // namespace ppo::serialization
