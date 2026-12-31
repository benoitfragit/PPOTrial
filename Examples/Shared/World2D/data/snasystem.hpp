// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/data/snasystem.hpp
* @brief The engagement of an entity: geometry to its target and probability of kill.
*/
#pragma once

#include "settings_object.hpp"
#include "components.hpp"
#include "sharedworldcomponents.hpp"

#include "baseentity.hpp"

namespace ppo::model {

/**
* @brief Situational awareness and engagement system.
*/
class SNASystem
{
public:
    /**
    * @brief Initializes SNA state before an episode starts.
    * @param entity Entity receiving the initialization.
    */
    static void Init(BaseEntity& entity);
    /**
    * @brief Updates engagement geometry and kill estimates for one step.
    * @param entity Entity receiving the update.
    */
    static void Run(BaseEntity& entity);
    /**
    * @brief Adds the component that the "SNA" of a platform file describes; none without this key.
    * @param entity Entity receiving the component.
    * @param platform The "parameters" of the platform file.
    * @throws std::runtime_error naming the file, the key and the value it refuses.
    */
    static void Create(BaseEntity& entity, ppo::serialization::SettingsObject const& platform);
    /**
    * @brief Evaluates the destruction probability of one entity against another.
    * @param entity Shooter or threat entity.
    * @param OtherEntity Potential victim entity.
    * @return Estimated kill probability.
    */
    static float EvaluateDestruction(BaseEntity& entity, BaseEntity& OtherEntity);
};

} /* ppo::model */
