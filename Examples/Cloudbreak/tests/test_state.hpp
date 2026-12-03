/**
 * @file Examples/Cloudbreak/tests/test_state.hpp
 * @brief Game states built by hand for the tests of the rules, the observation and the rewards.
 */
#pragma once

#include "game.hpp"
#include "rules.hpp"
#include "state.hpp"
#include "test_project.hpp"

#include <array>
#include <memory>

namespace ppo::examples::cloudbreak::tests {

/** @brief The repository project's settings. */
inline std::shared_ptr<GameSettings const> RepositorySettings()
{
    return std::make_shared<GameSettings const>(LoadGameSettings(RepositoryProject()));
}

/** @brief A living unit in level flight at `position`, heading `heading`, at `speed`. */
inline Unit FlyingUnit(Vec3 position, double heading, double speed = 100.0)
{
    Unit unit{};
    unit.present = true;
    unit.alive = true;
    unit.hitPoints = 3;
    unit.maximumHitPoints = 3;
    unit.flight.position = position;
    unit.flight.attitude = {0.0, 0.0, heading};
    unit.flight.velocity = {speed * std::cos(heading), speed * std::sin(heading), 0.0};
    unit.flight.airspeed = speed;
    unit.flight.loadFactor = 1.0;
    unit.flight.throttle = 0.5;
    unit.flight.airDensity = 1.0;
    unit.flight.finite = true;
    return unit;
}

/**
 * @brief A running game of a 15 km arena whose `side` team holds `count` units, in a line
 *        heading north (blue layout), patrols formed with the first slot of each as leader.
 */
inline GameState StateWithTeam(GameSettings const& settings, Side side, std::size_t count)
{
    GameState state{};
    state.arena = MakeArena(settings.arena, 15000.0);
    state.mission = Mission::Patrol;
    state.limitSeconds = 300.0;
    Team& team = state.TeamOf(side);
    team.count = count;
    for (std::size_t slot = 0; slot < count; ++slot)
    {
        Vec3 const blueLayout{-3000.0, -2000.0 + 500.0 * static_cast<double>(slot), 1500.0};
        team.units[slot] = FlyingUnit(shared::world3d::PlaceForSide(blueLayout, side),
            shared::world3d::HeadingForSide(0.0, side));
    }
    FormPatrols(team, side, state.arena, settings.arena.patrol, std::array<double, MaximumPatrols>{});
    return state;
}

} // namespace ppo::examples::cloudbreak::tests
