// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/data/restrictedzone.hpp
* @brief A fixed zone that destroys the hostile mobiles inside it, read from a platform file.
*/
#pragma once

#include <string>

#include "entity.hpp"

namespace ppo::model {

/**
* @brief Stationary restricted zone with the historical range-only elimination behavior.
*/
class RestrictedZone: public Entity {
public:
    /**
    * @brief Creates a RestrictedZone entity from one platform file.
    * @param registry ECS registry owning the entity.
    * @param name Platform configuration file name.
    * @param side Team side assigned to the RestrictedZone.
    */
    RestrictedZone(entt::registry* registry, std::string const& name, eEntitySide side);

    /**
    * @brief Executes one RestrictedZone simulation step.
    */
    void Run    (void) noexcept final;

private:
    /**
    * @brief Initializes the RestrictedZone-specific runtime systems.
    */
    void OnInit(void) noexcept final;
};

}
