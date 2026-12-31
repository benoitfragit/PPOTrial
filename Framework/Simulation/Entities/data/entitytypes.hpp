// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Entities/data/entitytypes.hpp
* @brief The sides and the types of the entities.
*/
#pragma once

#include "entt/entity/fwd.hpp"

namespace ppo::model {

/**
* @brief Alias used to store ECS entity identifiers in gameplay components.
*/
using EntityId = entt::entity;

/**
* @brief Team side assigned to one entity.
*/
enum class eEntitySide :
    unsigned char
{
    /**
    * @brief Side is unknown or neutral.
    */
    Unknown = 0,
    /**
    * @brief Entity belongs to the hostile side.
    */
    Hostile = 1,
    /**
    * @brief Entity belongs to the friendly side.
    */
    Friend = 2
};

/**
* @brief Runtime category assigned to one entity.
* @details The world rows of the environment DLLs hold these numbers: do not renumber them.
*/
enum class eEntityType :
    unsigned char
{
    /**
    * @brief Undefined type.
    */
    None = 0,
    /**
    * @brief Static mission objective.
    */
    Objective = 1,
    /**
    * @brief Movable platform.
    */
    Mobile = 3,
    /**
    * @brief Stationary restricted area.
    */
    RestrictedZone = 4
};

} /* ppo::model */
