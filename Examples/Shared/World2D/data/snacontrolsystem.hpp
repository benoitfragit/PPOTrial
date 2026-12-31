// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/data/snacontrolsystem.hpp
* @brief The commands that an agent gives to its mobile (FlightModelSystem applies them).
*/
#pragma once

#include <array>

#include "settings_object.hpp"
#include "baseentity.hpp"
#include "components.hpp"
#include "sharedworldcomponents.hpp"

namespace ppo::model {

/**
* @brief Holds the commands of an agent, which the flight model applies (FlightModelSystem::Run).
*/
class SNAControlSystem
{
public:
    /**
    * @brief Initializes command state for one entity.
    * @param entity Entity receiving the command state.
    */
    static void Init(BaseEntity& entity);
    /**
    * @brief Adds the component that the "SNAControl" of a platform file describes; none without this key.
    * @param entity Entity receiving the component.
    * @param platform The "parameters" of the platform file.
    */
    static void Create(BaseEntity& entity, ppo::serialization::SettingsObject const& platform);
};

} /* ppo::model */
