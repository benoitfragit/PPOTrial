// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/Simulation/airspaceworldrules.hpp
 * @brief Which entities are destroyed during a step.
 */
#pragma once

#include "worldrules.hpp"
#include "components.hpp"
#include "sharedworldcomponents.hpp"

namespace ppo::examples::airspace {

/**
 * @brief The rules of Airspace: an entity whose probability of kill on another is above 0.95 destroys it.
 */
class AirspaceWorldRules final : public ppo::model::IWorldRules
{
public:
    /**
     * @param resolveHostileRestrictedZoneWeapons False when the scenario resolves the hostile restricted
     *        zones itself (BlueDefense): they destroy nothing here.
     */
    explicit AirspaceWorldRules(bool resolveHostileRestrictedZoneWeapons = true) noexcept
        : m_resolveHostileRestrictedZoneWeapons(resolveHostileRestrictedZoneWeapons)
    {
    }

    /** @brief Remembers which entities were destroyed before the step. */
    void BeforeStep(ppo::model::WorldEntities& entities) override;
    void Resolve(ppo::model::WorldEntities& entities) override;
    void AfterStep() override;

private:
    void ResolveDestructions(ppo::model::WorldEntities& entities);

    bool m_resolveHostileRestrictedZoneWeapons{true};
};

} // namespace ppo::examples::airspace
