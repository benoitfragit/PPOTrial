// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/src/restrictedzone.cpp
* @brief A fixed zone that destroys the hostile mobiles inside it, read from a platform file.
*/
#include "restrictedzone.hpp"
#include "sharedworldcomponents.hpp"

#include "snasystem.hpp"

#include "platform_file.hpp"

namespace ppo::model {

/**
* @brief Builds one RestrictedZone entity from its platform description file.
* @param registry Registry that owns the entity.
* @param name Platform file name without extension.
* @param side Tactical side assigned to the RestrictedZone.
*/
RestrictedZone::RestrictedZone(entt::registry* registry, std::string const& name, eEntitySide side):
    Entity(registry, side, eEntityType::RestrictedZone)
{
    SNASystem::Create(*this, ReadPlatform("RestrictedZone", name));
}

/**
* @brief Initializes the RestrictedZone weapon state after base entity initialization.
*/
void
RestrictedZone::OnInit(void) noexcept
{
    if (has<sSNAState>())
        SNASystem::Init(*this);
}

/**
* @brief Advances the RestrictedZone simulation for one environment step.
*/
void
RestrictedZone::Run(void) noexcept
{
    Entity::Run();

    if (has<sSNAState>())
        SNASystem::Run(*this);
}

}
