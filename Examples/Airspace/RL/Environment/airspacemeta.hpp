// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Environment/airspacemeta.hpp
 * @brief Creates the entities and agents a scenario names by their type.
 */
#pragma once

#include "baseentity.hpp"
#include "entity.hpp"
#include "entitytypes.hpp"
#include "environment.hpp"
#include "ppo/runtime/iagent.hpp"

#include "entt/entt.hpp"

#include <memory>
#include <string>
#include <string_view>

namespace ppo::examples::airspace {

/**
 * @brief Creates an entity.
 * @param type Its type in the scenario: Mobile (or Aircraft), RestrictedZone (or SAM), Objective.
 * @param world The registry that receives it.
 * @param platform Its platform: the name of a file of Examples/Shared/settings/Platforms (not read for an
 *        Objective).
 * @param side Its side.
 * @return The entity, or null for an unknown type.
 * @throws std::runtime_error when the platform has no valid file.
 */
std::shared_ptr<ppo::model::Entity> CreateEntity(std::string_view type, entt::registry& world,
    std::string const& platform, ppo::model::eEntitySide side);

/** @brief The same entity, stepped and initialized by `environment`. */
std::shared_ptr<ppo::model::Entity> CreateEntity(std::string_view type, ppo::model::Environment& environment,
    std::string const& platform, ppo::model::eEntitySide side);

/**
 * @brief Creates an agent.
 * @param type Its type, as AgentProfiles.json names it: SNATrainingAgent, TargetSelectorTrainingAgent or
 *        TargetSelectorProdAgent, which plays the best model of RLMission.
 * @param entity The entity it controls.
 * @return The agent, or null for an unknown type.
 */
std::shared_ptr<ppo::model::IAgent> CreateAgent(std::string_view type, ppo::model::BaseEntity& entity);

/** @brief The same agent, stepped by `environment`. */
std::shared_ptr<ppo::model::IAgent> CreateAgent(std::string_view type, ppo::model::Environment& environment,
    ppo::model::BaseEntity& entity);

} // namespace ppo::examples::airspace
