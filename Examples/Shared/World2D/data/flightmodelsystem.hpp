// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/data/flightmodelsystem.hpp
* @brief The flight of a mobile: its turns, its speed and its fuel.
*/
#pragma once

#include "settings_object.hpp"
#include "components.hpp"
#include "sharedworldcomponents.hpp"

#include "baseentity.hpp"

namespace ppo::model {

/**
* @brief Helper system responsible for flight-model setup and integration.
*/
class FlightModelSystem
{
public:
    /**
    * @brief Integrates one simulation step for the flight model.
    * @param entity Entity receiving the update.
    */
    static void Run(BaseEntity& entity);
    /**
    * @brief Resets flight-model state before an episode starts.
    * @param entity Entity receiving the initialization.
    */
    static void Init(BaseEntity& entity);
    /**
    * @brief Adds the component that the "FlightModel" of a platform file describes; none without this key.
    * @param entity Entity receiving the component.
    * @param platform The "parameters" of the platform file.
    * @throws std::runtime_error naming the file, the key and the value it refuses.
    */
    static void Create(BaseEntity& entity, ppo::serialization::SettingsObject const& platform);
};

} /* ppo::model */
