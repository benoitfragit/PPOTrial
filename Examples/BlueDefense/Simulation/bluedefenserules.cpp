// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/bluedefenserules.cpp
 * @brief World rules of BlueDefense: collisions, restricted zones and delayed reds.
 */
#include "bluedefenserules.hpp"
#include "initializer.hpp"
#include "baseentity.hpp"
#include "entity.hpp"
#include "components.hpp"
#include "restrictedzonelidar.hpp"
#include "restrictedzonegeometry.hpp"
#include "sharedworldcomponents.hpp"
#include "patrol_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {

/**
 * @brief Computes the closest relative distance during the latest ECS step.
 * @param first First mobile after integration.
 * @param second Second mobile after integration.
 * @param timeStep Duration of the integration step in seconds.
 * @return Minimum centre-to-centre distance along both swept segments.
 */
float MinimumStepSeparation(ppo::model::sEntityState const& first,
                            ppo::model::sEntityState const& second,
                            float timeStep) noexcept
{
    float const currentNorth = first.m_x - second.m_x;
    float const currentEast = first.m_y - second.m_y;
    float const previousNorth = currentNorth
        - (first.m_dx - second.m_dx) * timeStep;
    float const previousEast = currentEast
        - (first.m_dy - second.m_dy) * timeStep;
    float const deltaNorth = currentNorth - previousNorth;
    float const deltaEast = currentEast - previousEast;
    float const travelledSquared = deltaNorth * deltaNorth
                                 + deltaEast * deltaEast;
    float const closestTime = travelledSquared > 1.e-8F
        ? std::clamp(-(previousNorth * deltaNorth
                     + previousEast * deltaEast) / travelledSquared, 0.F, 1.F)
        : 0.F;
    return std::hypot(previousNorth + closestTime * deltaNorth,
                      previousEast + closestTime * deltaEast);
}

/** @brief The world of the entities, null when none is in a world. */
entt::registry* RegistryOf(ppo::model::WorldEntities const& entities) noexcept
{
    for (auto const& entity : entities)
        if (entity && entity->registry() != nullptr)
            return entity->registry();
    return nullptr;
}

/** @brief What the pseudo-LiDARs of the blues see now. */
void UpdateBlueLidars(ppo::model::WorldEntities const& entities)
{
    constexpr ppo::examples::bluedefense::defenders::Parameters parameters{};
    if (entt::registry* const registry = RegistryOf(entities))
        ppo::model::UpdateRestrictedZonePseudoLidars(*registry, ppo::model::eEntitySide::Friend,
            parameters.cautionDistance, parameters.hardBoundaryScale);
}

/**
 * @brief The time step of the world, in seconds.
 * @return 0 when there is no world or its time step is invalid: no trajectory can then be rebuilt.
 */
float TimeStepOf(ppo::model::WorldEntities const& entities) noexcept
{
    entt::registry const* const registry = RegistryOf(entities);
    if (registry == nullptr || !registry->ctx().contains<ppo::model::sEnvironmentState>())
        return 0.F;
    float const timeStep = registry->ctx().get<ppo::model::sEnvironmentState>().m_dt;
    return std::isfinite(timeStep) && timeStep > 0.F ? timeStep : 0.F;
}

} // namespace

namespace ppo::examples::bluedefense {
void BlueDefenseWorldRules::BeforeStep(ppo::model::WorldEntities& entities)
{
    ActivateScheduledThreats(entities);
    original_.BeforeStep(entities);
    UpdateBlueLidars(entities);
}

void BlueDefenseWorldRules::Resolve(ppo::model::WorldEntities& entities)
{
    // Resolve physical impacts before the legacy SNA rules record destruction
    // events. This makes both wrecks and explosions visible in the same ECS
    // snapshot consumed by the MAPPO feedback.
    ResolveFriendlyMobileCollisions(entities);
    ResolveRestrictedZonePenetrations(entities);
    original_.Resolve(entities);
    UpdateBlueLidars(entities);

    entt::registry* const registry = RegistryOf(entities);
    if (registry != nullptr && registry->ctx().contains<InitializerContext>())
        ++registry->ctx().get<InitializerContext>().elapsedSteps;
}

void BlueDefenseWorldRules::ResolveRestrictedZonePenetrations(
    ppo::model::WorldEntities& entities)
{
    float const timeStep = TimeStepOf(entities);
    if (timeStep == 0.F)
        return;

    for (auto& mobile : entities)
    {
        if (!mobile || !mobile->has<ppo::model::sEntityState>())
            continue;
        auto [mobileState] = mobile->get<ppo::model::sEntityState>();
        if (mobileState.m_destroyed
            || mobileState.m_type != ppo::model::eEntityType::Mobile
            || mobileState.m_side != ppo::model::eEntitySide::Friend)
            continue;
        ppo::model::PlanarPosition const current{
            mobileState.m_x, mobileState.m_y};
        ppo::model::PlanarPosition const previous{
            mobileState.m_x - mobileState.m_dx * timeStep,
            mobileState.m_y - mobileState.m_dy * timeStep};
        for (auto const& zone : entities)
        {
            if (!zone || !zone->has<ppo::model::sEntityState,
                                    ppo::model::sSNAState>())
                continue;
            auto const [zoneState, zoneSna] =
                zone->get<ppo::model::sEntityState, ppo::model::sSNAState>();
            if (zoneState.m_destroyed
                || zoneState.m_type
                    != ppo::model::eEntityType::RestrictedZone
                || zoneState.m_side == mobileState.m_side)
                continue;
            if (!ppo::model::CrossesRestrictedZone(
                    previous, current,
                    ppo::model::PlanarPosition{
                        zoneState.m_x, zoneState.m_y},
                    zoneSna.m_noescapezone))
                continue;
            mobileState.m_destroyed = true;
            mobileState.m_destroyedById = zone->uniqid();
            break;
        }
    }
}

void BlueDefenseWorldRules::ActivateScheduledThreats(
    ppo::model::WorldEntities& entities)
{
    entt::registry* const registry = RegistryOf(entities);
    if (registry == nullptr || !registry->ctx().contains<InitializerContext>())
        return;

    auto const& context = registry->ctx().get<InitializerContext>();
    if (!context.episodeLayout)
        return;

    for (auto const& entity : entities)
    {
        if (!entity || !entity->has<ppo::model::sEntityState,
                                    ppo::model::sEntityMetadata>())
            continue;
        auto const& [metadata] = entity->get<ppo::model::sEntityMetadata>();
        auto [state] = entity->get<ppo::model::sEntityState>();
        if (state.m_type != ppo::model::eEntityType::Mobile
            || state.m_side != ppo::model::eEntitySide::Hostile)
            continue;
        auto const red = TeamIndex(metadata.m_name, "red_");
        if (!red
            || *red >= context.episodeLayout->redActivationSteps.size()
            || context.episodeLayout->redActivationSteps[*red]
                != context.elapsedSteps)
            continue;

        state.m_destroyed = false;
        state.m_prevDestroyed = false;
        state.m_destroyedById = entt::null;
    }
}

void BlueDefenseWorldRules::ResolveFriendlyMobileCollisions(
    ppo::model::WorldEntities& entities)
{
    float const timeStep = TimeStepOf(entities);
    if (timeStep == 0.F)
        return;

    float const collisionDistance =
        defenders::Parameters{}.collisionDistance;
    for (std::size_t i = 0; i < entities.size(); ++i)
    {
        auto& first = entities[i];
        if (!first || !first->has<ppo::model::sEntityState>())
            continue;
        auto [firstState] = first->get<ppo::model::sEntityState>();
        if (firstState.m_destroyed
            || firstState.m_type != ppo::model::eEntityType::Mobile
            || firstState.m_side != ppo::model::eEntitySide::Friend)
            continue;

        for (std::size_t j = i + 1U; j < entities.size(); ++j)
        {
            auto& second = entities[j];
            if (!second || !second->has<ppo::model::sEntityState>())
                continue;
            auto [secondState] = second->get<ppo::model::sEntityState>();
            if (secondState.m_destroyed
                || secondState.m_type != ppo::model::eEntityType::Mobile
                || secondState.m_side != ppo::model::eEntitySide::Friend)
                continue;
            if (MinimumStepSeparation(firstState, secondState, timeStep)
                > collisionDistance)
                continue;

            firstState.m_destroyed = true;
            firstState.m_destroyedById = second->uniqid();
            secondState.m_destroyed = true;
            secondState.m_destroyedById = first->uniqid();
            break;
        }
    }
}

void BlueDefenseWorldRules::AfterStep()
{
    original_.AfterStep();
}

}
