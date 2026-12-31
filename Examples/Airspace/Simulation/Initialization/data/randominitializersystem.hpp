// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Airspace/Simulation/Initialization/data/randominitializersystem.hpp
* @brief Draws the start of an episode for an entity.
*/
#pragma once

#include "entity.hpp"

namespace ppo::model {

/**
* @brief Default initializer creating randomized initial entity states.
*/
class RandomInitiliazerSystem
{
public:
    /**
    * @brief Applies randomized initialization to one entity.
    * @param entity Entity receiving the initialization.
    */
    static void Init(Entity& entity);
};

} /* ppo::model */
