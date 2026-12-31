// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Entities/data/entity.hpp
* @brief An entity of the world: how it starts an episode and how it moves in a step.
*/
#pragma once

#include "baseentity.hpp"
#include "components.hpp"

#include "entitytypes.hpp"

namespace ppo::model {

/**
 * @brief Base runtime wrapper for all world entities.
 *
 * Entity instances are ECS-backed objects with optional initialization logic
 * provided by an external initializer callback.
 */
class Entity: public BaseEntity
{
public:
    /**
     * @brief Constructs an entity and attaches side/type metadata.
     * @param registry ECS registry owning the instance.
     * @param side Team or faction side.
     * @param type Functional entity type.
     */
    Entity(entt::registry* registry, eEntitySide side, eEntityType type);

    /** @brief The worlds hold their entities by this class. */
    virtual ~Entity(void) = default;

    /** @brief Entity initialization callback signature. */
    using InitializerSystem = void(*)(Entity&);
    /**
     * @brief Assigns the initializer callback executed by Init().
     * @param system Function pointer to initialization logic.
     */
    void SetInitializerSystem(InitializerSystem system);

    /** @brief Executes entity initialization flow. */
    virtual void Init(void) noexcept;
    /** @brief Executes one runtime step for the entity. */
    virtual void Run (void) noexcept;
    /** @brief Runs one step, unless the entity is destroyed. */
    void Advance(void) noexcept;
protected:
    /** @brief Entity-specific initialization hook. */
    virtual void OnInit(void) noexcept;

    /** @brief Optional initializer callback.
     */
    InitializerSystem p_initializer{ nullptr };
};

} /* ppo::model */
