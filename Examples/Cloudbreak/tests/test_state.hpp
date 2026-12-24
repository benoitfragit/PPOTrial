// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/test_state.hpp
 * @brief Game states built by hand for the tests of the rules, the observation and the rewards.
 *
 * Why it matters: a hand-built state isolates one rule or channel, with no flight model to steer
 * into the wanted situation.
 */
#pragma once

#include "game.hpp"
#include "rules.hpp"
#include "state.hpp"
#include "test_project.hpp"

#include <array>
#include <memory>
#include <utility>

namespace ppo::examples::cloudbreak::tests {

/** @brief The repository project's settings. */
inline std::shared_ptr<GameSettings const> RepositorySettings()
{
    return std::make_shared<GameSettings const>(LoadGameSettings(RepositoryProject()));
}

/** @brief The repository project's settings with a gun on every aircraft (ArmProject), for the tests of the gun. */
inline std::shared_ptr<GameSettings const> ArmedSettings()
{
    TemporaryProject const project;
    ArmProject(project);
    return std::make_shared<GameSettings const>(LoadGameSettings(project.Path()));
}

/** @brief A living unit in level flight at `position`, heading `heading`, at `speed`. */
inline Unit FlyingUnit(Vec3 position, double heading, double speed = 200.0)
{
    Unit unit{};
    unit.present = true;
    unit.alive = true;
    unit.hitPoints = 3;
    unit.maximumHitPoints = 3;
    unit.flight.position = position;
    unit.flight.attitude = {0.0, 0.0, heading};
    unit.flight.velocity = {speed * std::cos(heading), speed * std::sin(heading), 0.0};
    // At the tangent point of the world plane: the local horizon is the world's.
    unit.flight.altitude = position.z;
    unit.flight.localVelocity = unit.flight.velocity;
    unit.flight.airspeed = speed;
    unit.flight.loadFactor = 1.0;
    unit.flight.throttle = 0.5;
    unit.flight.airDensity = 1.0;
    unit.flight.finite = true;
    return unit;
}

/**
 * @brief Gives the `side` team of a state `count` units in a line heading north (blue
 *        layout), with a full gun, patrols formed with the first slot of each as leader.
 */
inline void PlaceTeam(GameState& state, GameSettings const& settings, Side side, std::size_t count)
{
    Team& team = state.TeamOf(side);
    team = Team{};
    team.count = count;
    team.patrolSize = side == Side::Blue ? BluePatrolSize : PatrolSize;
    for (std::size_t slot = 0; slot < count; ++slot)
    {
        Vec3 const blueLayout{-8000.0, -5300.0 + 1300.0 * static_cast<double>(slot), 3000.0};
        team.units[slot] = FlyingUnit(shared::world3d::PlaceForSide(blueLayout, side),
            shared::world3d::HeadingForSide(0.0, side));
        team.units[slot].gun = shared::ballistics::Loaded(settings.blue.weapon.gun);
    }
    FormPatrols(team, ConfiguredRacetracks(settings.arena.patrol, state.arena, side), std::array<double, MaximumPatrols>{});
}

/** @brief A running patrol game of a 40 km arena whose `side` team holds `count` units (PlaceTeam). */
inline GameState StateWithTeam(GameSettings const& settings, Side side, std::size_t count)
{
    GameState state{};
    state.arena = MakeArena(settings.arena, 40000.0);
    state.mission = Mission::Patrol;
    state.limitSeconds = 300.0;
    PlaceTeam(state, settings, side, count);
    return state;
}

/** @brief A running combat game of a 40 km arena with `blues` Blues and `reds` Reds, each in its half. */
inline GameState CombatState(GameSettings const& settings, std::size_t blues, std::size_t reds)
{
    GameState state = StateWithTeam(settings, Side::Blue, blues);
    state.mission = Mission::Combat;
    PlaceTeam(state, settings, Side::Red, reds);
    return state;
}

/**
 * @brief The same game seen from the other camp: the teams, the objectives and the zones
 *        exchanged and turned by half a turn about the vertical axis, each patrol on its new
 *        camp's racetrack, and the outcome, told for the Blues, reversed.
 */
inline GameState SwapCamps(GameSettings const& settings, GameState const& state)
{
    GameState swapped = state;
    std::swap(swapped.teams[TeamIndex(Side::Blue)], swapped.teams[TeamIndex(Side::Red)]);
    for (Side const side : {Side::Blue, Side::Red})
    {
        Team& team = swapped.TeamOf(side);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            shared::aircraft3d::AircraftState& flight = team.units[slot].flight;
            flight.position = shared::math3d::HalfTurn(flight.position);
            flight.velocity = shared::math3d::HalfTurn(flight.velocity);
            flight.attitude.heading = shared::math3d::HalfTurnHeading(flight.attitude.heading);
            team.units[slot].goal.heading = shared::math3d::HalfTurnHeading(team.units[slot].goal.heading);
        }
        for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
        {
            team.patrols[patrol].track = MakeRacetrack(settings.arena.patrol, swapped.arena, side, patrol);
        }
    }
    std::swap(swapped.objectives[TeamIndex(Side::Blue)], swapped.objectives[TeamIndex(Side::Red)]);
    for (Objective& objective : swapped.objectives)
    {
        objective.target.position = shared::math3d::HalfTurn(objective.target.position);
    }
    for (std::size_t zone = 0; zone < swapped.zoneCount; ++zone)
    {
        swapped.zones[zone] = shared::world3d::MirroredZone(swapped.zones[zone]);
    }
    if (state.outcome == Outcome::Victory)
    {
        swapped.outcome = Outcome::Defeat;
    }
    else if (state.outcome == Outcome::Defeat)
    {
        swapped.outcome = Outcome::Victory;
    }
    return swapped;
}

} // namespace ppo::examples::cloudbreak::tests
