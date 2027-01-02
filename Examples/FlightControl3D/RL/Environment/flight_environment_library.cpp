// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/RL/Environment/flight_environment_library.cpp
 * @brief The environment DLL of FlightControl3D: its C entry points.
 * @details What the environment does is in fleet_environment.hpp.
 */
#include "fleet_environment.hpp"

#include "ppokit/environment/run_profile.h"

// The DLL protocol. ppokit-run loads this library and calls a C API: PPOKIT_ENVIRONMENT (end of file)
// generates its environment/1 entry points from FleetEnvironment, and two optional symbols are
// written by hand below it (run profile, inference reset). The caller owns every buffer:
// observation FleetObservationSize floats, action PolicyOutputs floats, world world::Size floats (may be null),
// reward channels RewardCount doubles, weights RewardCount doubles. One episode is Reset (or
// ResetEvaluation / inference reset) then Step until it returns Terminated or Truncated. The SDK turns
// every C++ exception into an error text, so none crosses the C boundary.
using namespace ppo::examples::flight_library;

PPOKIT_ENVIRONMENT(FleetEnvironment, "flight_fleet", FleetObservationSize,
    ppo::examples::flight::PolicyOutputs, ppo::examples::flight::RewardCount, ppo::examples::flight::world::Size)

/**
 * @brief Resolve runner defaults from the first validated scenario of the fleet.
 * @details Takes the project folder and the completed updates of the run (they change the training
 * seed, flight::TrainingSeed); fills `profile` with the training target, checkpoint period, seeds and
 * inference campaign. Returns 0, or 1 with the message in `error` (`errorSize` bytes).
 */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_run_profile_v1(char const* project, std::uint64_t update,
    PpokitRunProfileV1* profile, char* error, std::size_t errorSize)
{
    try
    {
        flight::Config const config = LoadFleet(project).front();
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

/** @brief Apply the inference start without counting it as a training or validation episode. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_reset_inference_v1(PpokitEnvironment* handle,
    std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
    std::uint8_t* available, float* world)
{
    return ppokit::environment::sdk::Guarded<FleetEnvironment>(handle, [&](FleetEnvironment& env) {
        env.ResetInference(seed, episode, episodes, observations, world);
        available[0] = 1;
    });
}
