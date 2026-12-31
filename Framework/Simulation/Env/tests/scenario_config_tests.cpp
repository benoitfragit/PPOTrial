// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Simulation/Env/tests/scenario_config_tests.cpp
 * @brief The versioned scenarios, evaluation cases and shared settings keep their content, and a mistake in
 *        such a file is refused with the file, the key and the value.
 */
#include "scenarioconfig.hpp"

#include "check.hpp"
#include "end_to_end.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ppo::shared::testing::Check;
using ppo::shared::testing::Json;
using ppo::shared::testing::ReadJson;
using ppo::shared::testing::RejectsNaming;

fs::path const Settings{PPO_SHARED_SETTINGS};
fs::path const Projects{PPO_AIRSPACE_PROJECTS};

/** @brief What a versioned scenario must hold. */
struct ExpectedScenario final
{
    fs::path file;
    std::size_t entities;
    /** @brief The agent type of the entity "blue". */
    std::string agent;
    /** @brief Steps of an evaluation case, 0 for a training scenario. */
    int evaluationSteps;
};

void CheckEvaluation(ppo::config::EvaluationDefinition const& evaluation, ExpectedScenario const& expected)
{
    Check(evaluation.m_enabled == (expected.evaluationSteps != 0), "evaluation enabled flag changed");
    if (!evaluation.m_enabled)
        return;

    Check(evaluation.m_evaluatedEntity == "blue", "evaluated entity changed");
    Check(evaluation.m_nbTests == 100 && evaluation.m_nbSteps == expected.evaluationSteps
            && evaluation.m_timeStep == 0.2F,
        "evaluation budgets changed");
    auto const cases = ppo::config::LoadEvaluationBufferDefinition(evaluation.m_casesFile);
    Check(cases.m_tests.size() == 100, "evaluation case count changed");
    for (auto const& test : cases.m_tests)
        Check(test.m_entities.size() == expected.entities, "evaluation case entity count changed");
}

void CheckScenario(ExpectedScenario const& expected)
{
    auto const scenario = ppo::config::LoadScenarioDefinition(expected.file);
    Check(scenario.m_entities.size() == expected.entities, expected.file.string() + ": entity count changed");

    bool blueFound = false;
    for (auto const& entity : scenario.m_entities)
    {
        if (entity.m_name != "blue")
            continue;
        blueFound = true;
        Check(entity.m_side == ppo::model::eEntitySide::Friend, "blue side changed");
        Check(entity.m_agents.size() == 1 && entity.m_agents.front() == expected.agent, "resolved agent changed");
    }
    Check(blueFound, "blue entity disappeared");
    CheckEvaluation(scenario.m_evaluation, expected);
}

void TestVersionedScenarios()
{
    CheckScenario({ Projects / "RLMission" / "config" / "scenario.json", 7, "TargetSelectorTrainingAgent", 0 });
    CheckScenario({ Projects / "RLMission" / "config" / "evaluation.json", 7, "TargetSelectorProdAgent", 1024 });
    CheckScenario({ Projects / "RLSNA" / "config" / "scenario.json", 2, "SNATrainingAgent", 0 });
    CheckScenario({ Projects / "RLSNA" / "config" / "evaluation.json", 2, "SNAProdAgent", 512 });
}

void TestEnvironmentAndProfiles()
{
    auto const world = ReadJson(Settings / "Environment.json");
    Check(world.at("formatVersion") == 2, "world formatVersion changed");
    auto const& environment = world.at("environment");
    Check(environment.at("maxNorth").get<float>() == 44658.75F
        && environment.at("maxEast").get<float>() == 71454.F
        && environment.at("timeStep").get<double>() == 0.20000000298023224,
        "environment state changed during migration");

    auto const profiles = ReadJson(Settings / "AgentProfiles.json");
    Check(profiles.at("formatVersion").get<int>() == 2, "wrong agent profile format");
    auto const& mapping = profiles.at("profiles");
    Check(mapping.at("RLMission").at("training") == "TargetSelectorTrainingAgent"
        && mapping.at("RLMission").at("production") == "TargetSelectorProdAgent"
        && mapping.at("RLSNA").at("training") == "SNATrainingAgent"
        && mapping.at("RLSNA").at("production") == "SNAProdAgent",
        "agent profile bindings changed");
}

/** @brief The numbers of the platforms, exactly: the published models were trained on them. */
void TestPlatforms()
{
    auto const platform = [](char const* file)
    {
        auto const profile = ReadJson(Settings / "Platforms" / file);
        Check(profile.at("formatVersion").get<int>() == 2 && profile.at("parameters").is_object(),
            std::string(file) + ": invalid platform format");
        return profile.at("parameters");
    };

    for (char const* file : { "Mobile/aircraft.json", "Mobile/evalaircraft.json" })
        Check(platform(file).at("FlightModel").at("MaxRotAcceleration").get<double>() == 0.4000000059604645
                && platform(file).at("SNA").at("MaxShootAngle").get<double>() == 1.0471980571746826,
            std::string(file) + ": V2 platform numerical precision changed");

    auto const training = platform("Mobile/trainingaircraft.json");
    Check(training.at("FlightModel").at("MaxRotAcceleration").get<double>() == 0.70000059604645
            && training.at("SNA").at("MaxShootAngle").get<double>() == 3.1471980571746827,
        "trainingaircraft.json: V2 training platform numerical precision changed");

    for (char const* file : { "RestrictedZone/sam.json", "RestrictedZone/restrictedzone.json" })
        Check(platform(file).at("SNA").at("MaxShootAngle").get<double>() == 3.14159178,
            std::string(file) + ": V2 ground platform numerical precision changed");
}

/** @brief A mistake in a copy of a versioned file, and what the refusal must say. */
struct Mistake final
{
    std::string what;
    std::function<void(Json&)> make;
    std::string message;
};

/** @brief A copy of `source` with each mistake is refused by `load`, naming the file, the key and the value. */
template<typename Load>
void CheckRefused(Json const& source, std::vector<Mistake> const& mistakes, Load&& load)
{
    ppo::shared::testing::ScratchFolder const folder("ppo_scenario_mistakes");
    fs::path const file = folder.Path() / "mistake.json";
    ppo::shared::testing::WriteJson(file, source);
    load(file);

    for (Mistake const& mistake : mistakes)
    {
        Json document = source;
        mistake.make(document);
        ppo::shared::testing::WriteJson(file, document);
        RejectsNaming([&] { load(file); }, file.string() + ": " + mistake.message, mistake.what + " is refused");
    }

    std::ofstream(file) << "{ \"formatVersion\": 2, ";
    RejectsNaming([&] { load(file); }, file.string() + ": not valid JSON: ", "a damaged file is refused");
    fs::remove(file);
    RejectsNaming([&] { load(file); }, file.string() + ": cannot open the file", "a missing file is refused");
}

void TestScenarioMistakes()
{
    Json source = ReadJson(Projects / "RLMission" / "config" / "evaluation.json");
    source["agentProfiles"] = (Settings / "AgentProfiles.json").generic_string();
    std::vector<Mistake> const mistakes{
        { "another format", [](Json& file) { file["formatVersion"] = 1; }, "formatVersion: 1 is not supported" },
        { "a file without a format", [](Json& file) { file.erase("formatVersion"); },
            "formatVersion: missing key" },
        { "a scenario without entities", [](Json& file) { file.erase("entities"); },
            "entities: missing key" },
        { "an empty scenario", [](Json& file) { file["entities"] = Json::object(); },
            "entities: {} has no entity" },
        { "an entity that is not an object", [](Json& file) { file["entities"]["blue"] = "Aircraft"; },
            "entities.blue: \"Aircraft\" is not an object" },
        { "an entity without a type", [](Json& file) { file["entities"]["blue"].erase("type"); },
            "entities.blue.type: missing key" },
        { "an unknown side", [](Json& file) { file["entities"]["red1"]["side"] = "hostile"; },
            "entities.red1.side: \"hostile\" is not \"Friend\", \"Hostile\" or \"Unknown\"" },
        { "a target that is not a name", [](Json& file) { file["entities"]["blue"]["target"] = 2; },
            "entities.blue.target: 2 is not a text" },
        { "agents that are not a list", [](Json& file) { file["entities"]["blue"]["agents"] = "RLMission"; },
            "entities.blue.agents: \"RLMission\" is not an array" },
        { "an unknown profile", [](Json& file) { file["entities"]["blue"]["agents"][0]["profile"] = "nonexistent"; },
            "entities.blue.agents[0].profile: \"nonexistent\" is not a profile of the scenario's agentProfiles file" },
        { "an unknown mode", [](Json& file) { file["entities"]["blue"]["agents"][0]["mode"] = "live"; },
            "entities.blue.agents[0].mode: \"live\" is not a mode of the profile \"RLMission\"" },
        { "an evaluation that is not an object", [](Json& file) { file["evaluation"] = true; },
            "evaluation: true is not an object" },
        { "an evaluation without its cases", [](Json& file) { file["evaluation"].erase("casesFile"); },
            "evaluation.casesFile: missing key" },
        { "a step limit that is not an integer", [](Json& file) { file["evaluation"]["nbSteps"] = "many"; },
            "evaluation.nbSteps: \"many\" is not an integer" },
    };
    CheckRefused(source, mistakes, [](fs::path const& file) { (void)ppo::config::LoadScenarioDefinition(file); });

    // The profiles are another file, which the refusal names.
    ppo::shared::testing::ScratchFolder const folder("ppo_scenario_profiles");
    source["agentProfiles"] = "profiles.json";
    ppo::shared::testing::WriteJson(folder.Path() / "scenario.json", source);
    RejectsNaming([&] { (void)ppo::config::LoadScenarioDefinition(folder.Path() / "scenario.json"); },
        (folder.Path() / "profiles.json").string() + ": cannot open the file", "missing agent profiles are refused");
}

void TestCaseMistakes()
{
    Json const source = ReadJson(Projects / "RLSNA" / "config" / "evaluation_cases.json");
    std::vector<Mistake> const mistakes{
        { "another format", [](Json& file) { file["formatVersion"] = 3; }, "formatVersion: 3 is not supported" },
        { "a file without cases", [](Json& file) { file.erase("tests"); },
            "tests: missing key" },
        { "an empty list of cases", [](Json& file) { file["tests"] = Json::array(); },
            "tests: [] has no evaluation case" },
        { "a case that is not an object", [](Json& file) { file["tests"][3] = 12; },
            "tests[3]: 12 is not an object" },
        { "a case without entities", [](Json& file) { file["tests"][3].erase("entities"); },
            "tests[3].entities: missing key" },
        { "a position that is not a number", [](Json& file) { file["tests"][3]["entities"]["red"]["north"] = "far"; },
            "tests[3].entities.red.north: \"far\" is not a finite number" },
    };
    CheckRefused(source, mistakes,
        [](fs::path const& file) { (void)ppo::config::LoadEvaluationBufferDefinition(file); });
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("scenario configuration", []
        {
            TestVersionedScenarios();
            TestEnvironmentAndProfiles();
            TestPlatforms();
            TestScenarioMistakes();
            TestCaseMistakes();
        });
}
