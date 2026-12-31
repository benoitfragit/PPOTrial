// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/world_settings_tests.cpp
 * @brief The loader of the environment DLL (LoadExternalScenario): the world it creates, and its refusals.
 * @details The world steps with the time step and limits of the shared Environment.json. Without them, it
 * keeps the defaults of sEnvironmentState (0.02 s instead of 0.2 s): the mobiles would cover a tenth of
 * their path per step.
 */
#include "bluedefenseexample.hpp"
#include "check.hpp"
#include "components.hpp"
#include "end_to_end.hpp"
#include "environment.hpp"

#include <filesystem>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppo::shared::testing::Check;
using ppo::shared::testing::EditJson;
using ppo::shared::testing::Json;
using ppo::shared::testing::ReadJson;
using ppo::shared::testing::RejectsNaming;
using ppo::shared::testing::ScratchFolder;

/** @brief Loads a scenario document as the environment DLL does; the world is `world`. */
void Load(fs::path const& scenario, ppo::model::Environment& world)
{
    using namespace ppo::examples::bluedefense;
    Check(LoadExternalScenario(scenario, ReadBlueDefense(scenario), world) != nullptr,
        "a scenario that is loaded has a blue controller");
}

/** @brief The settings of the BluePatrol project in `folder`, with its agent profiles' absolute path. */
fs::path CopyScenario(fs::path const& folder)
{
    fs::path const original = fs::path(PPO_BLUEDEFENSE_PROJECT) / "config";
    fs::create_directories(folder);
    for (char const* const file : {"scenario.json", "patrol.json"})
        fs::copy_file(original / file, folder / file, fs::copy_options::overwrite_existing);
    // The scenario names its agent profiles relative to its folder.
    EditJson(folder / "scenario.json", [](Json& scenario) {
        scenario["agentProfiles"] = (fs::path(PPO_SHARED_SETTINGS) / "AgentProfiles.json").generic_string();
    });
    return folder / "scenario.json";
}

/** @brief The world of the versioned project. */
void TestVersionedProject(fs::path const& folder)
{
    ppo::model::Environment world;
    Load(CopyScenario(folder), world);
    Json const settings = ReadJson(fs::path{PPO_SHARED_SETTINGS} / "Environment.json").at("environment");
    auto const& state = world.SteppedWorld().ctx().get<ppo::model::sEnvironmentState>();
    Check(state.m_dt == settings.at("timeStep").get<float>()
            && state.m_maxNorth == settings.at("maxNorth").get<float>()
            && state.m_maxEast == settings.at("maxEast").get<float>(),
        "the DLL's world steps with the time step and limits of Environment.json");
}

/** @brief A personal copy of an older project still loads: former file name, settings that nobody reads any more. */
void TestFormerProject(fs::path const& folder)
{
    fs::path const scenario = CopyScenario(folder);
    EditJson(folder / "patrol.json", [](Json& patrol) {
        patrol["training"].update(
            {{"rolloutSteps", 512}, {"maxUpdates", 500}, {"checkpointEvery", 10}, {"saveEveryUpdates", 10}});
        patrol["evaluation"].update({{"episodes", 8}, {"seed", 7}, {"minimumTrackingFraction", 0.9F}});
        patrol["rewards"]["shaping"].update({{"patrolProgressWeight", 0.5F}, {"patrolCrossTrackWeight", 0.75F},
            {"patrolCrossTrackScaleMeters", 4000.F}});
        patrol["patrol"]["defense"]["teammateVulnerabilityWeight"] = 0.75F;
    });
    fs::rename(folder / "patrol.json", folder / "blue_patrol_training.json");
    ppo::model::Environment world;
    Load(scenario, world);
}

/** @brief Checks that the project with `value` at `pointer` of `file` is refused by its file and by `error`. */
void Refuses(fs::path const& folder, char const* const file, char const* const pointer, Json const& value,
    std::string const& error)
{
    fs::path const scenario = CopyScenario(folder);
    EditJson(folder / file, [&](Json& document) { document[Json::json_pointer(pointer)] = value; });
    std::string const name = std::string{file} + " with " + pointer + " = " + value.dump();
    auto const load = [&scenario] {
        ppo::model::Environment world;
        Load(scenario, world);
    };
    RejectsNaming(load, error, name + " is refused by its cause");
    RejectsNaming(load, (folder / file).string() + ": ", name + " is refused by its file");
}

void TestRefusals(fs::path const& folder)
{
    char const* const scenario = "scenario.json";
    Refuses(folder, scenario, "/blueDefense/redTeam/activeCount", 11U,
        "blueDefense.redTeam.activeCount: 11 is not from 0 to 10");
    Refuses(folder, scenario, "/blueDefense/redSpawn/minimumSeparation", 1000000.F,
        "blueDefense: redTeam: unable to place red_2");
    Refuses(folder, scenario, "/blueDefense/restrictedZones/items/0/id", "blue_1",
        "blueDefense.restrictedZones: \"blue_1\" is the id of another entity");
    Refuses(folder, scenario, "/blueDefense/restrictedZones/items/0/platform", "no_such_platform", "no_such_platform");
    Refuses(folder, scenario, "/entities/blue_template/target", "red_1",
        "entities.blue_template.target: \"red_1\" is not supported");
    Refuses(folder, scenario, "/entities/red_template/target", "blue_1",
        "entities.red_template.target: \"blue_1\" is not supported, only \"blue_objective\" is");
    Refuses(folder, scenario, "/entities/red_template/agents", Json::array(),
        "entities.red_template.agents: \"\" is not supported, only \"TargetSelectorProdAgent\" is");
    Refuses(folder, scenario, "/entities/red_template/side", "Unknown",
        "entities.red_template.side: neither \"Friend\" nor \"Hostile\"");
    Refuses(folder, scenario, "/entities/red_template/type", "Objective",
        "entities.red_template: a \"Objective\" can only be blue_objective or blue_restricted_zone");
    Refuses(folder, scenario, "/entities/blue_objective/type", "RestrictedZone",
        "entities.blue_objective.type: \"RestrictedZone\" is not supported, only \"Objective\" is");
    Refuses(folder, scenario, "/entities", Json::object(), "entities: {} has no entity");
    Refuses(folder, "patrol.json", "/training/epochs", 4U, "training.epochs: unknown key");
    Refuses(folder, "patrol.json", "/patrol/racetrack/widthMeters", {{"min", 500}, {"max", 500}},
        "patrol.racetrack and patrol.formation: no circuit fits the world");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense world settings", [] {
        ScratchFolder const scratch("blue_world_settings");
        TestVersionedProject(scratch.Path());
        TestFormerProject(scratch.Path() / "former");
        TestRefusals(scratch.Path());
    });
}
