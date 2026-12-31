// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/tests/scenario_refusal_tests.cpp
 * @brief A mistake in a training or evaluation scenario of RLMission is refused with the file, the key and the
 *        value, instead of a game that starts without an entity or a target. A project without a training
 *        scenario is refused too, or only plays its evaluation cases (RLSNA).
 */
#include "airspace_environment.hpp"
#include "airspaceexample.hpp"
#include "environment.hpp"
#include "evaluation_campaign.hpp"
#include "interception.hpp"
#include "targetselector.hpp"

#include "check.hpp"
#include "end_to_end.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppo::shared::testing::Json;

/** @brief A copied scenario finds the agent profiles where they are. */
void UseSharedProfiles(Json& scenario)
{
    scenario["agentProfiles"] = (fs::path(PPO_SHARED_SETTINGS) / "AgentProfiles.json").generic_string();
}

/** @brief A copy of the RLMission project's config folder. */
class ConfigCopy final
{
public:
    ConfigCopy() : folder_("ppo_airspace_refusals")
    {
        fs::copy(fs::path(PPO_AIRSPACE_PROJECTS) / "RLMission" / "config", folder_.Path());
        for (char const* scenario : { "scenario.json", "evaluation.json" })
            ppo::shared::testing::EditJson(folder_.Path() / scenario, &UseSharedProfiles);
    }

    fs::path File(std::string const& name) const { return folder_.Path() / name; }

private:
    ppo::shared::testing::ScratchFolder folder_;
};

void LoadTraining(ConfigCopy const& config)
{
    ppo::model::Environment world;
    (void)ppo::examples::airspace::LoadExternalScenario(config.File("scenario.json"), world);
}

/** @brief An agent that does nothing, in the place of the evaluated one. */
class IdleAgent final : public ppo::model::IAgent
{
public:
    void Init() override {}
    void ChooseAction() override {}
    bool SetNewState() override { return false; }
};

void LoadEvaluation(ConfigCopy const& config)
{
    ppo::evaluation::EvaluationCampaign campaign;
    campaign.Load(config.File("evaluation.json"),
        [](ppo::model::BaseEntity&) { return std::make_shared<IdleAgent>(); });
}

/** @brief `load` refuses the configuration whose `file` has the mistake, with this message on this file. */
void CheckRefused(std::function<void(ConfigCopy const&)> const& load, std::string const& file,
    std::function<void(Json&)> const& mistake, std::string const& message)
{
    ConfigCopy const config;
    load(config);
    ppo::shared::testing::EditJson(config.File(file), mistake);
    ppo::shared::testing::RejectsNaming([&] { load(config); }, config.File(file).string() + ": " + message,
        "a mistake in " + file + " is refused");
}

void TestTrainingScenario()
{
    CheckRefused(LoadTraining, "scenario.json", [](Json& file) { file["entities"]["sam1"]["type"] = "Submarine"; },
        "entities.sam1.type: \"Submarine\" is not \"Mobile\", \"RestrictedZone\" or \"Objective\"");
    CheckRefused(LoadTraining, "scenario.json", [](Json& file) { file["entities"]["sam1"]["platform"] = ""; },
        "entities.sam1.platform: the type \"SAM\" needs a platform");
    CheckRefused(LoadTraining, "scenario.json", [](Json& file) { file["entities"]["red1"]["target"] = "obj9"; },
        "entities.red1.target: \"obj9\" is not an entity of the scenario");
    CheckRefused(LoadTraining, "scenario.json",
        [](Json& file) { file["entities"]["blue"]["agents"][0]["mode"] = "production"; },
        "entities: no agent in training mode");
    CheckRefused(LoadTraining, "scenario.json",
        [](Json& file) { file["entities"]["red1"]["agents"][0]["profile"] = "RLSNA"; },
        "entities.red1.agents: \"SNAProdAgent\" is neither an agent of RLMission nor the training agent of RLSNA");
}

void TestEvaluationScenario()
{
    CheckRefused(LoadEvaluation, "evaluation.json", [](Json& file) { file.erase("evaluation"); },
        "evaluation: missing key");
    CheckRefused(LoadEvaluation, "evaluation.json", [](Json& file) { file["evaluation"]["evaluatedEntity"] = "green"; },
        "evaluation.evaluatedEntity: \"green\" is not an entity of the scenario");
    CheckRefused(LoadEvaluation, "evaluation.json", [](Json& file) { file["entities"]["blue"].erase("agents"); },
        "entities.blue.agents: the evaluated entity needs an agent");
    CheckRefused(LoadEvaluation, "evaluation.json", [](Json& file) { file["entities"]["blue"]["target"] = ""; },
        "entities.blue.target: the evaluated entity needs a target");
    CheckRefused(LoadEvaluation, "evaluation.json", [](Json& file) { file["entities"]["blue"]["target"] = "obj9"; },
        "entities.blue.target: \"obj9\" is not an entity of the scenario");
    CheckRefused(LoadEvaluation, "evaluation.json", [](Json& file) { file["entities"]["sam1"]["type"] = "Submarine"; },
        "entities.sam1.type: \"Submarine\" is not \"Mobile\", \"RestrictedZone\" or \"Objective\"");
    CheckRefused(LoadEvaluation, "evaluation.json",
        [](Json& file) { file["entities"]["red1"]["agents"][0]["mode"] = "training"; },
        "entities.red1.agents: \"TargetSelectorTrainingAgent\" is not the production agent of RLMission");
    CheckRefused(LoadEvaluation, "evaluation.json",
        [](Json& file) { file["entities"]["red1"]["agents"][0]["profile"] = "RLSNA"; },
        "entities.red1.agents: \"SNAProdAgent\" is not the production agent of RLMission");
    CheckRefused(LoadEvaluation, "evaluation_cases.json",
        [](Json& file) { file["tests"][7]["entities"].erase("sam2"); },
        "tests[7].entities.sam2: this entity needs its north and east");
    CheckRefused(LoadEvaluation, "evaluation_cases.json",
        [](Json& file) { file["tests"][7]["entities"]["blue"].erase("speed"); },
        "tests[7].entities.blue: a mobile needs its north, east, heading and speed");
}

/** @brief A copy of a project without its training scenario (project.json "settings"). */
void RemoveTrainingScenario(fs::path const& project, fs::path const& copy)
{
    fs::create_directories(copy);
    fs::copy(project / "config", copy / "config", fs::copy_options::recursive);
    for (char const* file : { "project.json", "task.json", "network.json", "training.json" })
        fs::copy_file(project / file, copy / file);
    ppo::shared::testing::EditJson(copy / "project.json", [](Json& document) { document.erase("settings"); });
    ppo::shared::testing::EditJson(copy / "config" / "evaluation.json", &UseSharedProfiles);
}

void TestProjectWithoutScenario()
{
    using namespace ppo::examples::airspace;
    using Mission = AirspaceEnvironment<rl::StatesAndActionsForMission, rl::TargetSelectorProdAgent,
        PlayedEpisodes::Training>;
    using Interception = AirspaceEnvironment<rl::StatesAndActions, rl::SNAProdAgent, PlayedEpisodes::EvaluationCases>;

    ppo::shared::testing::ScratchFolder const folder("ppo_airspace_no_scenario");
    RemoveTrainingScenario(fs::path(PPO_AIRSPACE_PROJECTS) / "RLMission", folder.Path() / "RLMission");
    RemoveTrainingScenario(fs::path(PPO_AIRSPACE_PROJECTS) / "RLSNA", folder.Path() / "RLSNA");
    std::string const refusal = "project.json names no training scenario (\"settings\")";

    ppo::shared::testing::RejectsNaming([&] { Mission environment(folder.Path() / "RLMission", 1); }, refusal,
        "RLMission needs its training scenario");

    Interception environment(folder.Path() / "RLSNA", 1);
    ppo::shared::testing::RejectsNaming([&] { environment.SetLearning(true); }, refusal,
        "RLSNA does not train without its training scenario");

    // It plays the evaluation cases, in turn.
    environment.SetLearning(false);
    std::array<float, Interception::ObservationSize> first{};
    std::array<float, Interception::ObservationSize> second{};
    std::array<float, Interception::ObservationSize> expected{};
    std::array<float, tactical::WorldSize> world{};
    std::uint8_t available = 0;
    environment.Reset(first.data(), &available, world.data());
    environment.Reset(second.data(), &available, world.data());
    environment.ResetEvaluation(1, 0, 1, expected.data(), &available, world.data());
    ppo::shared::testing::Check(first != second && second == expected, "RLSNA plays its evaluation cases in turn");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("airspace scenario refusals", []
        {
            TestTrainingScenario();
            TestEvaluationScenario();
            TestProjectWithoutScenario();
        });
}
