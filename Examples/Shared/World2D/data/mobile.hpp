// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/data/mobile.hpp
* @brief A mobile of the 2D world, read from a platform file.
*/
#pragma once

#include <string>

#include "entity.hpp"

namespace ppo::model {

/**
* @brief Mobile entity retaining the historical motion, guidance and control systems.
*/
class Mobile: public Entity {
public:
    /**
    * @brief Creates a mobile entity from one mobile platform file.
    * @param registry ECS registry owning the entity.
    * @param name Platform configuration file name.
    * @param side Team side assigned to the mobile.
    */
    Mobile(entt::registry* registry, std::string const& name, eEntitySide side);

    /**
    * @brief Executes one mobile simulation step.
    */
    void Run    (void) noexcept final;

private:
    /**
    * @brief Initializes the mobile-specific runtime systems.
    */
    void OnInit(void) noexcept final;
};

}
