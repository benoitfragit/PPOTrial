// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/RL/Environment/flight_environment_library.cpp
 * @brief The environment DLL of the projects that fly one aircraft (T6, PC7): its C entry points.
 * @details What the environment does is in flight_environment_library.hpp.
 */
#include "flight_environment_library.hpp"

#include "ppokit/environment/run_profile.h"

#include <string_view>

// The DLL protocol. ppokit-run loads this library and calls a C API: PPOKIT_ENVIRONMENT (end of file)
// generates its environment/1 entry points from FlightEnvironmentLibrary, and four optional symbols are
// written by hand below it (run profile, inference reset, scenario editor). The caller owns every buffer:
// observation ObservationSize floats, action PolicyOutputs floats, world world::Size floats (may be null),
// reward channels RewardCount doubles, weights RewardCount doubles. One episode is Reset (or
// ResetEvaluation / inference reset) then Step until it returns Terminated or Truncated. The SDK turns
// every C++ exception into an error text, so none crosses the C boundary.
using namespace ppo::examples::flight_library;

PPOKIT_ENVIRONMENT(FlightEnvironmentLibrary, "flight_control_3d", ppo::examples::flight::ObservationSize,
    ppo::examples::flight::PolicyOutputs, ppo::examples::flight::RewardCount, ppo::examples::flight::world::Size)

/**
 * @brief Resolve runner defaults from the same validated scenario used by the simulator.
 * @details Takes the project folder and the completed updates of the run (they change the training
 * seed, flight::TrainingSeed); fills `profile` with the training target, checkpoint period, seeds and
 * inference campaign. Returns 0, or 1 with the message in `error` (`errorSize` bytes).
 */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_run_profile_v1(char const* project, std::uint64_t update,
    PpokitRunProfileV1* profile, char* error, std::size_t errorSize)
{
    try
    {
        auto const config = LoadProjectConfig(project, SettingsOf(project));
        auto const& training = config.training;
        *profile = {training.maxUpdates, training.checkpointEvery, flight::TrainingSeed(training.seed, update),
            training.randomizeEnvironmentSeed, training.resume, config.evaluation.seed,
            static_cast<std::uint32_t>(config.evaluation.episodes)};
        return 0;
    }
    catch (std::exception const& failure)
    {
        ppokit::environment::sdk::CopyError(failure.what(), error, errorSize);
    }
    catch (...)
    {
        ppokit::environment::sdk::CopyError("unknown FlightControl3D run profile error", error, errorSize);
    }
    return 1;
}

/**
 * @brief Declare the existing flight scenario editor's allowed fields in the provider.
 * @param pointer JSON pointer of a value of the scenario.
 * @return 1 for the initial, mission, runway, runwayRandomization and start scale values, except the
 *         number of levels; 0 otherwise.
 */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_scenario_editable_v1(char const* pointer)
{
    std::string_view const key(pointer);
    for (std::string_view const prefix : {"/initial/", "/mission/", "/runway/", "/runwayRandomization/"})
        if (key.substr(0, prefix.size()) == prefix) return 1;
    constexpr std::string_view startScale = "/training/startScale/";
    return key.substr(0, startScale.size()) == startScale && key != "/training/startScale/levels" ? 1 : 0;
}

/** @brief Validate a candidate scenario with exactly the checks of the run that will load it. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_validate_scenario_v1(
    char const* project, char const* candidate, char* error, std::size_t errorSize)
{
    try
    {
        (void)LoadProjectConfig(project, candidate);
        return 0;
    }
    catch (std::exception const& failure)
    {
        ppokit::environment::sdk::CopyError(failure.what(), error, errorSize);
    }
    catch (...)
    {
        ppokit::environment::sdk::CopyError("unknown scenario validation error", error, errorSize);
    }
    return 1;
}

/** @brief Apply the inference start without counting it as a training or validation episode. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_reset_inference_v1(PpokitEnvironment* handle,
    std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
    std::uint8_t* available, float* world)
{
    return ppokit::environment::sdk::Guarded<FlightEnvironmentLibrary>(handle, [&](FlightEnvironmentLibrary& env) {
        env.ResetInference(seed, episode, episodes, observations, world);
        available[0] = 1;
    });
}
