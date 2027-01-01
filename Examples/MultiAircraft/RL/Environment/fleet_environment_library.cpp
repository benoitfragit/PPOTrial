// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/MultiAircraft/RL/Environment/fleet_environment_library.cpp
 * @brief The environment DLL of the fleet project: one network learns on four aircraft and also flies two it never saw.
 * @details Everything is in mixed_environment_library.hpp; only the aircraft are said here.
 */
#include "mixed_environment_library.hpp"

namespace {

/** @brief The aircraft of the project, in the order of its scenarios and of their metrics. */
struct Fleet final
{
    static constexpr std::array<std::string_view, 6> Aircraft{"c172p", "t6texan2", "pc7", "A4", "T37", "OV10"};
    /** @brief The first ones fly in training. */
    static constexpr std::size_t Taught = 4;
    static constexpr char const* StateSchema = "flight.fleet_state/1";
    static constexpr bool LimitsInFlightOnly = true;
};

using FleetEnvironmentLibrary = ppo::examples::flight_library::MixedEnvironmentLibrary<Fleet>;

} // namespace

PPOKIT_ENVIRONMENT(FleetEnvironmentLibrary, "flight_fleet", ppo::examples::flight_library::MixedObservationSize,
    ppo::examples::flight::PolicyOutputs, ppo::examples::flight::RewardCount, ppo::examples::flight::world::Size)

extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_run_profile_v1(char const* project, std::uint64_t update,
    PpokitRunProfileV1* profile, char* error, std::size_t errorSize)
{
    return ppo::examples::flight_library::FleetRunProfile<Fleet>(project, update, profile, error, errorSize);
}

/** @brief Plays an episode of the full task, whatever the level of the checkpoint. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_reset_inference_v1(PpokitEnvironment* handle,
    std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
    std::uint8_t* available, float* world)
{
    return ppokit::environment::sdk::Guarded<FleetEnvironmentLibrary>(handle, [&](FleetEnvironmentLibrary& env) {
        env.ResetInference(seed, episode, episodes, observations, world);
        available[0] = 1;
    });
}
