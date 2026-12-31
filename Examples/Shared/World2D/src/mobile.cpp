// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/src/mobile.cpp
* @brief A mobile of the 2D world, read from a platform file.
*/
#include "mobile.hpp"
#include "sharedworldcomponents.hpp"

#include "snasystem.hpp"
#include "flightmodelsystem.hpp"
#include "snacontrolsystem.hpp"

#include "platform_file.hpp"

namespace ppo::model {

/**
* @brief Builds one aircraft entity from its platform description file.
* @param registry Registry that owns the entity.
* @param name Platform file name without extension.
* @param side Tactical side assigned to the aircraft.
*/
Mobile::Mobile(entt::registry* registry, std::string const& name, eEntitySide side):
    Entity(registry, side, eEntityType::Mobile)
{
    auto const platform = ReadPlatform("Mobile", name);
    FlightModelSystem::Create(*this, platform);
    SNASystem::Create(*this, platform);
    SNAControlSystem::Create(*this, platform);
}

/**
* @brief Initializes control, flight, and weapon subsystems in dependency order.
*/
void
Mobile::OnInit(void) noexcept
{
    if (has<sSNAControlState>())
        SNAControlSystem::Init(*this);

    if (has<sFlightModelState>())
        FlightModelSystem::Init(*this);

    if (has<sSNAState>())
        SNASystem::Init(*this);
}

/**
* @brief Runs control, flight, kinematics, and weapon systems for one step.
*/
void
Mobile::Run(void) noexcept
{
    if (has<sFlightModelState>())
        FlightModelSystem::Run(*this);

    Entity::Run();

    if (has<sSNAState>())
        SNASystem::Run(*this);
}

}
