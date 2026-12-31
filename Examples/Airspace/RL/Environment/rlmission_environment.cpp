// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Environment/rlmission_environment.cpp
 * @brief RLMission as an environment DLL for ppokit-run (airspace_environment.hpp): training
 *        and play use the training scenario.
 */
#include "airspace_environment.hpp"
#include "targetselector.hpp"

namespace {

using RLMissionEnvironment = ppo::examples::airspace::AirspaceEnvironment<rl::StatesAndActionsForMission,
    rl::TargetSelectorProdAgent, ppo::examples::airspace::PlayedEpisodes::Training>;

} // namespace

PPOKIT_ENVIRONMENT(RLMissionEnvironment, "rl_mission", RLMissionEnvironment::ObservationSize,
    RLMissionEnvironment::ActionSize, RLMissionEnvironment::Channels, ppo::examples::airspace::tactical::WorldSize)
