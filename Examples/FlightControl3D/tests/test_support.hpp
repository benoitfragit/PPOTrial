// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/tests/test_support.hpp
 * @brief What the tests of this example share: the scenarios of its two projects and short builders.
 *
 * The checks (Check, Near, Rejects, Run...) and the scratch folders are those of
 * Examples/Shared/Testing.
 */
#pragma once
#include "check.hpp"
#include "end_to_end.hpp"
#include "flight_config.hpp"

using namespace ppo::examples::flight;
using namespace ppo::shared::testing;

/** @brief Scenario file of the T-6 project. */
inline std::filesystem::path const T6Scenario = PPO_FLIGHT_T6_PROJECT "/config/scenario.json";
/** @brief Scenario file of the PC-7 project. */
inline std::filesystem::path const Pc7Scenario = PPO_FLIGHT_PC7_PROJECT "/config/scenario.json";

inline Config T6Config() { return LoadConfig(PPO_FLIGHT_T6_PROJECT, T6Scenario); }
inline Config Pc7Config() { return LoadConfig(PPO_FLIGHT_PC7_PROJECT, Pc7Scenario); }

/** @brief A mission in flight in the given phase. */
inline MissionState Flying(Phase phase=Phase::Approach)
{
    MissionState mission{};
    mission.phase=phase;
    return mission;
}

/** @brief Reward of one channel of a step. */
inline double Channel(StepResult const& step,Reward reward)
{
    return step.rewards[static_cast<std::size_t>(reward)];
}
