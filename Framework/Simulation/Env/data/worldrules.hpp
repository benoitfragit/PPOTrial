// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Simulation/Env/data/worldrules.hpp
 * @brief What a scenario adds to a step of the world.
 */
#pragma once

#include <entt/entt.hpp>
#include <memory>
#include <vector>

namespace ppo::model {

class Entity;
/** @brief The entities of a world, in the order they were added. */
using WorldEntities = std::vector<std::shared_ptr<Entity>>;

/**
 * @brief The rules of a scenario, which the environment calls in each step without knowing the game.
 */
class IWorldRules
{
public:
    virtual ~IWorldRules() = default;

    /**
     * @brief Before the agents act (Environment::BeginStep).
     * @param entities The entities of the world.
     */
    virtual void BeforeStep(WorldEntities& entities) = 0;
    /**
     * @brief After every entity moved, before the agents observe (Environment::EndStep).
     * @param entities The entities of the world.
     */
    virtual void Resolve(WorldEntities& entities) = 0;
    /**
     * @brief After the agents observed (Environment::EndStep).
     */
    virtual void AfterStep() = 0;
};

} // namespace ppo::model
