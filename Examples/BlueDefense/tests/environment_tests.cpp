// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/environment_tests.cpp
 * @brief The environment DLL of BluePatrol as ppokit-run drives it: curriculum stages, edited scenarios, and the
 *        model of the reds.
 */
#include "check.hpp"
#include "end_to_end.hpp"

#include "ppokit/environment/environment_library.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ppo::shared::testing::Check;
using ppo::shared::testing::Json;
using ppo::shared::testing::ReadJson;
using ppo::shared::testing::RejectsNaming;
using ppo::shared::testing::ScratchFolder;
using ppo::shared::testing::WriteJson;
using ppokit::environment::Environment;
using ppokit::environment::EnvironmentLibrary;

/** @brief How many blues an episode of the environment has. */
std::ptrdiff_t BluesOf(Environment& environment)
{
    PpokitEnvironmentInfo const& info = environment.Info();
    std::vector<float> observations(info.agentCapacity * info.observationSize);
    std::vector<float> world(info.agentCapacity * info.worldSize);
    std::vector<std::uint8_t> available(info.agentCapacity);
    environment.Reset(observations.data(), available.data(), world.data());
    return std::count(available.begin(), available.end(), std::uint8_t{1});
}

/** @brief A stage changes the teams of the world, keeps the weights and refuses what it does not know. */
void TestCurriculumStage(std::shared_ptr<EnvironmentLibrary const> const& library)
{
    Environment environment(library, PPO_BLUEDEFENSE_PROJECT, 1U);
    Check(BluesOf(environment) == 4, "the project plays with four blues");
    std::vector<double> weights(environment.Info().rewardChannels);
    environment.Weights(weights.data());
    weights.front() = 3.0;
    environment.SetWeights(weights.data());

    environment.ApplyCurriculumStage("two", R"({"blue": 2, "red": 1, "hostileZones": false})");
    Check(BluesOf(environment) == 2, "a stage changes the number of blues");
    std::vector<double> kept(weights.size());
    environment.Weights(kept.data());
    Check(kept == weights, "a stage keeps the reward weights");
    environment.ApplyCurriculumStage(
        "nine", R"({"blue": 9, "red": 10, "hostileZones": true, "objectiveLayout": "randomized"})");
    Check(BluesOf(environment) == 9, "a stage starts from the project, not from the stage before");

    auto const refuses = [&environment](char const* const payload, std::string const& error) {
        RejectsNaming([&] { environment.ApplyCurriculumStage("bad", payload); }, "curriculum stage \"bad\"." + error,
            std::string{"the stage "} + payload + " is refused by its name");
    };
    refuses(R"({"blue": 10, "red": 1, "hostileZones": false})", "blue: 10 is not from 1 to 9");
    refuses(R"({"blue": 1, "hostileZones": false})", "red: missing key");
    refuses(R"({"blue": 1, "red": 1, "hostileZones": "no"})", "hostileZones: \"no\" is neither true nor false");
    refuses(R"({"blue": 1, "red": 1, "hostileZones": false, "zones": 2})", "zones: unknown key");
    for (char const* const error : {"curriculum stage \"bad\": ", "objectiveSpawn.mode: \"middle\" is neither"})
        RejectsNaming(
            [&environment] {
                environment.ApplyCurriculumStage(
                    "bad", R"({"blue": 1, "red": 1, "hostileZones": false, "objectiveLayout": "middle"})");
            },
            error, "a stage with an unknown layout of the objective is refused by its name");
    Check(BluesOf(environment) == 9, "a refused stage leaves the world as it was");
}

/** @brief An edited scenario is checked by its world; only its "blueDefense" can be edited. */
void TestEditedScenario(std::shared_ptr<EnvironmentLibrary const> const& library, fs::path const& folder)
{
    fs::path const candidate = folder / "candidate.json";
    auto const validate = [&](char const* const pointer, Json const& value) {
        Json document = ReadJson(fs::path{PPO_BLUEDEFENSE_PROJECT} / "config" / "scenario.json");
        document[Json::json_pointer(pointer)] = value;
        WriteJson(candidate, document);
        library->ValidateScenario(PPO_BLUEDEFENSE_PROJECT, candidate);
    };
    validate("/blueDefense/redTeam/activeCount", 7U);
    RejectsNaming([&] { validate("/blueDefense/redTeam/activeCount", 11U); },
        "blueDefense.redTeam.activeCount: 11 is not from 0 to 10", "an invalid candidate is refused by its key");
    RejectsNaming([&] { validate("/blueDefense/redSpawn/minimumSeparation", 1000000.F); },
        "unable to place red_2", "a candidate whose world cannot start is refused by its cause");
    RejectsNaming([&] { validate("/entities/red_template/platform", "defender_car"); },
        "only \"blueDefense\"", "a candidate with other entities is refused");
}

/** @brief The reds play the BEST of RLMission: when it is damaged or missing, the refusal names it. */
void TestRefusedRedModel(fs::path const& root)
{
    fs::path const examples = fs::path{PPO_BLUEDEFENSE_PROJECT}.parent_path().parent_path().parent_path();
    for (char const* const folder : {"Airspace/projects/RLMission", "BlueDefense/projects/BluePatrol", "Shared/settings"})
    {
        fs::create_directories(root / "Examples" / folder);
        fs::copy(examples / folder, root / "Examples" / folder, fs::copy_options::recursive);
    }
    fs::path const project = root / "Examples/BlueDefense/projects/BluePatrol";
    auto const library
        = EnvironmentLibrary::Open((project / "runtime" / fs::path{BLUE_ENVIRONMENT_LIBRARY}.filename()).string());
    auto const load = [&] { Environment const environment(library, project, 1U); };
    load();
    fs::path const model = fs::path{"checkpoints"} / "best" / "policy.ppokit";
    std::ofstream(root / "Examples/Airspace/projects/RLMission" / model) << "not a model";
    RejectsNaming(load, model.string() + ": ", "the reds play a model that cannot be read");
    fs::remove(root / "Examples/Airspace/projects/RLMission" / model);
    RejectsNaming(load, model.string() + " is missing: the reds play this model of RLMission",
        "the reds have no pilot without the BEST of RLMission");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense environment DLL", [] {
        auto const library = EnvironmentLibrary::Open(BLUE_ENVIRONMENT_LIBRARY);
        TestCurriculumStage(library);
        ScratchFolder const scratch("blue_environment");
        TestEditedScenario(library, scratch.Path());
        TestRefusedRedModel(scratch.Path());
    });
}
