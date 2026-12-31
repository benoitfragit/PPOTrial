// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/src/snacontrolsystem.cpp
* @brief The commands that an agent gives to its mobile (FlightModelSystem applies them).
*/
#include "snacontrolsystem.hpp"
#include "sharedworldcomponents.hpp"

#include "utils.hpp"

namespace ppo::model {

/**
* @brief Lets an agent command the entity, if its platform says so.
*/
void
SNAControlSystem::Create(BaseEntity& entity, ppo::serialization::SettingsObject const& platform)
{
    if (platform.Has("SNAControl"))
        entity.add<sSNAControlState>();
}

/**
* @brief Resets control commands to a neutral state.
* @param entity Entity that owns the control state.
*/
void
SNAControlSystem::Init(BaseEntity& entity)
{
    if (!entity.has<sSNAControlState>())
        return;

    auto [snaControlState] = entity.get<sSNAControlState>();

    snaControlState.m_accCmd = 0.F;
    snaControlState.m_rotSpeedCmd = 0.F;
}

}
