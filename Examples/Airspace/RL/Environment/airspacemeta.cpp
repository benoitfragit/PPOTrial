// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Environment/airspacemeta.cpp
 * @brief Creates the entities and agents a scenario names by their type (see the header).
 */
#include "airspacemeta.hpp"

#include "interception.hpp"
#include "mobile.hpp"
#include "objective.hpp"
#include "restrictedzone.hpp"
#include "targetselector.hpp"

namespace ppo::examples::airspace {

std::shared_ptr<ppo::model::Entity> CreateEntity(std::string_view type, entt::registry& world,
    std::string const& platform, ppo::model::eEntitySide side)
{
    if (type == "Mobile" || type == "Aircraft")
        return std::make_shared<ppo::model::Mobile>(&world, platform, side);
    if (type == "RestrictedZone" || type == "SAM")
        return std::make_shared<ppo::model::RestrictedZone>(&world, platform, side);
    if (type == "Objective")
        return std::make_shared<ppo::model::Objective>(&world, side);
    return nullptr;
}

std::shared_ptr<ppo::model::Entity> CreateEntity(std::string_view type, ppo::model::Environment& environment,
    std::string const& platform, ppo::model::eEntitySide side)
{
    auto entity = CreateEntity(type, environment.World(), platform, side);
    if (entity != nullptr)
        environment.AddEntity(entity);
    return entity;
}

std::shared_ptr<ppo::model::IAgent> CreateAgent(std::string_view type, ppo::model::BaseEntity& entity)
{
    if (type == "SNATrainingAgent")
        return std::make_shared<rl::SNATrainingAgent>(entity);
    if (type == "TargetSelectorTrainingAgent")
        return std::make_shared<rl::TargetSelectorTrainingAgent>(entity);
    if (type == "TargetSelectorProdAgent")
        return std::make_shared<rl::TargetSelectorProdAgent>(entity);
    return nullptr;
}

std::shared_ptr<ppo::model::IAgent> CreateAgent(std::string_view type, ppo::model::Environment& environment,
    ppo::model::BaseEntity& entity)
{
    auto agent = CreateAgent(type, entity);
    if (agent != nullptr)
        environment.AddAgent(agent);
    return agent;
}

} // namespace ppo::examples::airspace
