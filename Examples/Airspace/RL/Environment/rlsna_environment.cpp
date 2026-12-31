// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Environment/rlsna_environment.cpp
 * @brief RLSNA (interception) as an environment DLL for ppokit-run (airspace_environment.hpp):
 *        training uses the training scenario, play shows the evaluation cases in turn.
 */
#include "airspace_environment.hpp"
#include "interception.hpp"

namespace {

using RLSNAEnvironment = ppo::examples::airspace::AirspaceEnvironment<rl::StatesAndActions, rl::SNAProdAgent,
    ppo::examples::airspace::PlayedEpisodes::EvaluationCases>;

} // namespace

PPOKIT_ENVIRONMENT(RLSNAEnvironment, "rl_sna", RLSNAEnvironment::ObservationSize, RLSNAEnvironment::ActionSize,
    RLSNAEnvironment::Channels, ppo::examples::airspace::tactical::WorldSize)
