// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/bluedefenserules.hpp
 * @brief World rules of BlueDefense: collisions, restricted zones and delayed reds.
 */
#pragma once
#include "airspaceworldrules.hpp"

namespace ppo::examples::bluedefense {

/**
 * @brief BlueDefense outcome, collision, sensor, and snapshot rules.
 */
class BlueDefenseWorldRules final : public ppo::model::IWorldRules {
public:
    /** @brief Before the agents choose: the reds whose delay is over enter, then the blues' LiDARs are updated. */
    void BeforeStep(ppo::model::WorldEntities& entities) override;
    /** @brief After the entities moved: collisions, zones and missiles, then the blues' LiDARs are updated. */
    void Resolve(ppo::model::WorldEntities& entities) override;
    void AfterStep() override;
private:
    /**
     * @brief Activates red entities whose training delay has elapsed.
     * @param entities Scenario entities before agent inference and physics.
     */
    static void ActivateScheduledThreats(
        ppo::model::WorldEntities& entities);

    /**
     * @brief Destroys friendly mobiles whose swept trajectories collide.
     * @param entities Scenario entities after the current physics step.
     */
    static void ResolveFriendlyMobileCollisions(
        ppo::model::WorldEntities& entities);

    /**
     * @brief Applies deterministic swept hostile-zone penetration rules.
     * @param entities Scenario entities after the current physics step.
     */
    static void ResolveRestrictedZonePenetrations(
        ppo::model::WorldEntities& entities);

    /** @brief Legacy rules with probabilistic zone weapons disabled here. */
    ppo::examples::airspace::AirspaceWorldRules original_{false};
};
}
