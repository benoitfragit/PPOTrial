// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/RL/Environment/bluedefenseexample.hpp
 * @brief Loads a BlueDefense scenario for the environment DLL (blue_environment): its
 *        entities, red agents, world rules and the blue team's controller.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <memory>

namespace ppo::model {
class Environment;
}

namespace ppo::examples::bluedefense {
namespace defenders {
class GeneralizedPatrolMappoAgent;
}
/**
 * @brief The patrol settings of a scenario: patrol.json beside it (rewards, geometry ranges).
 * @details In a project written before config/, they were blue_patrol_training.json: it is
 *          still read when there is no patrol.json.
 * @param scenario Scenario document.
 */
std::filesystem::path PatrolFileOf(std::filesystem::path const& scenario);

/**
 * @brief The "blueDefense" object of a scenario document: its teams and their placement (ParseSpawnSettings).
 * @throws std::exception naming the file when it cannot be read or has no such key.
 */
nlohmann::json ReadBlueDefense(std::filesystem::path const& scenario);

/**
 * @brief Loads a BlueDefense scenario whose blue team is driven from outside the world:
 *        the environment DLL of ppokit-run.
 * @param path Scenario document (config/scenario.json of a BluePatrol project): its entities are created
 *        with the patrol settings beside it.
 * @param blueDefense The teams and their placement: ReadBlueDefense(path), or an edited copy.
 * @param environment Destination ECS environment, stepped by its caller.
 * @return The blue team's controller, never null.
 * @throws std::exception naming the file, the key and the value that cannot be used.
 * @details The world has the time step and limits of the shared Environment.json.
 */
std::shared_ptr<defenders::GeneralizedPatrolMappoAgent> LoadExternalScenario(
    std::filesystem::path const& path, nlohmann::json const& blueDefense, ppo::model::Environment& environment);
}
