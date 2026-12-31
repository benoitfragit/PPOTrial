// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Support/Serialization/tests/training_settings_tests.cpp
 * @brief The training settings of RLSNA and RLMission keep their exact values, and a file with a missing or an
 *        unknown setting is refused.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "training_settings.hpp"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace {

using ppo::serialization::LoadTrainingSettings;
using ppo::shared::testing::Check;
using ppo::shared::testing::Json;

/**
 * @brief Reads config/rewards.json of a project, then the same document with one mistake at a time.
 * @param project Name of the project.
 * @param rewardNames Reward channels of its agent.
 * @param rewardWeights Expected weights, in the same order.
 * @param rolloutSteps Expected step limit of an episode.
 * @param rewardClamp Expected bound of a step's reward.
 */
void TestProject(std::string const& project, std::vector<std::string> const& rewardNames,
    std::vector<float> const& rewardWeights, long long rolloutSteps, float rewardClamp)
{
    auto const rewards = std::filesystem::path(PPO_AIRSPACE_PROJECTS) / project / "config" / "rewards.json";
    auto const settings = LoadTrainingSettings(rewards, rewardNames);
    Check(settings.rolloutSteps == rolloutSteps, project + ": rollout changed");
    Check(settings.rewardClamp == rewardClamp, project + ": reward clamp changed");
    Check(settings.rewardWeights == rewardWeights, project + ": reward weights changed");

    ppo::shared::testing::ScratchFolder const folder("ppo_training_settings");
    auto const file = folder.Path() / "rewards.json";
    auto const load = [&](std::function<void(Json&)> const& change)
    {
        Json document = ppo::shared::testing::ReadJson(rewards);
        change(document);
        ppo::shared::testing::WriteJson(file, document);
        return LoadTrainingSettings(file, rewardNames);
    };
    auto const refuses = [&](std::function<void(Json&)> const& mistake, std::string const& message)
    {
        ppo::shared::testing::RejectsNaming([&] { (void)load(mistake); }, file.string() + ": " + message,
            project + ": a mistake is refused");
    };
    std::string const& channel = rewardNames.front();
    refuses([](Json& wrong) { wrong.erase("formatVersion"); }, "formatVersion: missing key");
    refuses([](Json& wrong) { wrong["training"].erase("rolloutSteps"); }, "training.rolloutSteps: missing key");
    refuses([](Json& wrong) { wrong["training"]["rolloutSteps"] = 0; }, "training.rolloutSteps: 0 is not above 0");
    refuses([](Json& wrong) { wrong["rewards"]["clamp"] = "high"; }, "rewards.clamp: \"high\" is not a number");
    refuses([](Json& wrong) { wrong["rewards"]["weights"]["unexpected"] = 0.0; },
        "rewards.weights.unexpected: unknown key");
    refuses([&](Json& wrong) { wrong["rewards"]["weights"].erase(channel); },
        "rewards.weights." + channel + ": missing key");

    auto const other = load([&](Json& document)
        {
            document["training"]["rolloutSteps"] = 800.0;
            document["rewards"]["weights"][channel] = true;
        });
    Check(other.rolloutSteps == 800 && other.rewardWeights.front() == 1.F, project + ": 800.0 is 800 and true is 1");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("training settings", []
        {
            TestProject("RLSNA",
                { "Target destruction", "Target in EZ", "Ownship destruction", "Closing", "NavPN", "NavAPN", "Fuel",
                    "MissionFailure" },
                { 1.F, 0.2160000056028366F, 1.F, 0.07999999821186066F, 0.7910000085830688F, 0.5529999732971191F,
                    0.007000000216066837F, 1.F },
                800, 10.F);
            TestProject("RLMission",
                { "Main target destruction", "Secondary target destruction", "Ownship destruction",
                    "Wingmen destruction", "Civilian destruction", "MissionFailure", "Intercept", "Danger",
                    "Out Of Area", "Range", "Fuel", "NearDanger" },
                { 1.F, 0.15000000596046448F, 1.100000023841858F, 0.800000011920929F, 0.8999999761581421F, 1.F, 1.F,
                    0.699999988079071F, 0.25F, 0.8999999761581421F, 0.019999999552965164F, 0.4000000059604645F },
                2021, 60.F);
        });
}
