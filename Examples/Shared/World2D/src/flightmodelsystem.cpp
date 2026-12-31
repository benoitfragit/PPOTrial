// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Shared/World2D/src/flightmodelsystem.cpp
* @brief The flight of a mobile: its turns, its speed and its fuel.
*/
#include "flightmodelsystem.hpp"
#include "sharedworldcomponents.hpp"

#include "utils.hpp"

namespace ppo::model {

/**
* @brief Gives the entity the flight model of its platform, if it has one.
*/
void
FlightModelSystem::Create(BaseEntity& entity, ppo::serialization::SettingsObject const& platform)
{
    if (!platform.Has("FlightModel"))
        return;

    auto const section = platform.Object("FlightModel");
    sFlightModelState& state{ entity.add<sFlightModelState>() };
    state.m_maxfuel   = section.Number("MaxFuel");
    state.m_maxSpeed  = section.Number("MaxSpeed");
    state.m_minSpeed  = section.Number("MinSpeed");
    state.m_maxAccRot = section.Number("MaxRotAcceleration");
    state.m_maxAcc    = section.Number("MaxAcceleration");
}

/**
* @brief Restores fuel to the platform maximum before an episode starts.
* @param entity Entity that owns the flight-model state.
*/
void 
FlightModelSystem::Init(BaseEntity& entity)
{
    if (!entity.has<sFlightModelState>())
        return;

    auto [state] = entity.get<sFlightModelState>();

    state.m_fuel        = state.m_maxfuel;
}

/**
* @brief Propagates speed, heading, and fuel consumption for one time step.
*
* The algorithm applies control inputs, clamps the resulting speed, estimates
* fuel burn from cruise and turn-rate terms, and destroys the entity when fuel
* is exhausted or speed drops below the minimum sustainable value.
*
* @param entity Entity that owns the flight-model state.
*/
void
FlightModelSystem::Run(BaseEntity& entity)
{
    entt::registry* registry{ entity.registry() };

    if (registry == nullptr
    || !registry->ctx().contains<sEnvironmentState>()
    || !entity.has<sEntityState, sFlightModelState>())
        return;

    auto const& envState{ registry->ctx().get<sEnvironmentState>() };

    auto [entityState, state] = entity.get<sEntityState, sFlightModelState>();

    if (entity.has<sSNAControlState>())
    {
        auto const& [snaControlState] = entity.get<sSNAControlState>();
        state.m_accpsi = state.m_maxAccRot  * snaControlState.m_rotSpeedCmd;
        state.m_acc    = state.m_maxAcc     * snaControlState.m_accCmd;
    }

    if (!entityState.m_destroyed)
    {
        float const prevRotation{ entityState.m_rotation };
        entityState.m_rotation += state.m_accpsi * envState.m_dt;
        entityState.m_speed += state.m_acc * envState.m_dt;

        if (state.m_maxSpeed < entityState.m_speed)
            entityState.m_speed = state.m_maxSpeed;

        float const diffRotation{ std::fabs(static_cast<float>(wrapMinusPi2Pi(entityState.m_rotation - prevRotation))) };
        float const w{ diffRotation / envState.m_dt };
        float const consumption{ static_cast<float>(C0
                                                  + CV3 * entityState.m_speed * entityState.m_speed * entityState.m_speed
                                                  + CROT * w * w) };

        state.m_fuelconsumption = consumption * envState.m_dt;

        state.m_fuel -= state.m_fuelconsumption;
        state.m_fuel = std::max(state.m_fuel, 0.F);

        if (state.m_fuel < std::numeric_limits<float>::epsilon()
            || (2.F * entityState.m_speed) < state.m_minSpeed)
            entityState.m_destroyed = true;
    }
}

}
