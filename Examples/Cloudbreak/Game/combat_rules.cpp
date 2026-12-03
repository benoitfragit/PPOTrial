/**
 * @file Examples/Cloudbreak/Game/combat_rules.cpp
 * @brief Shots, bullets in flight and hits.
 */
#include "combat_rules.hpp"

#include "combat.hpp"
#include "rules.hpp"

#include <algorithm>
#include <array>

namespace ppo::examples::cloudbreak {
namespace {

using shared::combat::HitSphere;
using shared::math3d::Rotation;

/** @brief The aircraft a bullet can hit at this instant, and whose they are. */
struct Targets final
{
    std::array<HitSphere, 2 * TeamCapacity> spheres{};
    std::array<Side, 2 * TeamCapacity> sides{};
    std::array<std::uint8_t, 2 * TeamCapacity> slots{};
    std::size_t count = 0;
};

Targets LivingAircraft(GameState const& state, GameSettings const& settings) noexcept
{
    Targets targets{};
    for (Side const side : {Side::Blue, Side::Red})
    {
        Team const& team = state.TeamOf(side);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            Unit const& unit = team.units[slot];
            if (!unit.alive)
            {
                continue;
            }
            targets.spheres[targets.count] = {unit.flight.position, LoadoutOf(settings, unit).aircraft.hitRadius};
            targets.sides[targets.count] = side;
            targets.slots[targets.count] = static_cast<std::uint8_t>(slot);
            ++targets.count;
        }
    }
    return targets;
}

/** @brief Takes one hit point from an aircraft and records who is concerned. */
void ApplyHit(GameState& state, Tracer const& tracer, Side targetSide, std::size_t targetSlot) noexcept
{
    Team& targetTeam = state.TeamOf(targetSide);
    Unit& target = targetTeam.units[targetSlot];
    Unit& shooter = state.TeamOf(tracer.side).units[tracer.slot];
    ++target.events.hitsTaken;
    if (targetSide == tracer.side)
    {
        ++shooter.events.friendlyHits;
    }
    else
    {
        ++shooter.events.hitsDealt;
    }
    --target.hitPoints;
    if (target.hitPoints <= 0)
    {
        target.hitPoints = 0;
        LoseUnit(targetTeam, targetSlot, LossCause::Shot);
    }
}

/** @brief Index in `targets` of the aircraft a bullet's path of the step enters first, its own shooter excepted, or NoHit. */
int FirstTargetHit(Tracer const& tracer, shared::math3d::Vec3 from, Targets const& targets) noexcept
{
    std::array<HitSphere, 2 * TeamCapacity> others{};
    std::array<int, 2 * TeamCapacity> indices{};
    std::size_t count = 0;
    for (std::size_t index = 0; index < targets.count; ++index)
    {
        if (targets.sides[index] == tracer.side && targets.slots[index] == tracer.slot)
        {
            continue;
        }
        others[count] = targets.spheres[index];
        indices[count] = static_cast<int>(index);
        ++count;
    }
    int const hit = shared::combat::FirstSphereHit(from, tracer.bullet.position, others.data(), count);
    if (hit == shared::combat::NoHit)
    {
        return shared::combat::NoHit;
    }
    return indices[static_cast<std::size_t>(hit)];
}

} // namespace

Loadout const& LoadoutOf(GameSettings const& settings, Unit const& unit) noexcept
{
    if (unit.redType < 0)
    {
        return settings.blue;
    }
    return settings.redTypes[static_cast<std::size_t>(unit.redType)].loadout;
}

void OperateGun(GameState& state, Side side, std::size_t slot, bool fireRequested, GameSettings const& settings,
    double step) noexcept
{
    Unit& unit = state.TeamOf(side).units[slot];
    shared::ballistics::GunSettings const& gun = LoadoutOf(settings, unit).weapon.gun;
    shared::ballistics::Tick(unit.gun, step);
    if (!fireRequested || !shared::ballistics::Ready(unit.gun, gun))
    {
        return;
    }
    // The weapon's lifetime bounds the bullets of one aircraft in flight (checked at loading):
    // a free place always exists; without one the shot would simply not leave.
    for (Tracer& tracer : state.tracers)
    {
        if (tracer.active)
        {
            continue;
        }
        shared::ballistics::TryFire(unit.gun, gun);
        tracer.active = true;
        tracer.side = side;
        tracer.slot = static_cast<std::uint8_t>(slot);
        tracer.bullet = shared::ballistics::Launch(unit.flight.position, unit.flight.velocity,
            Rotation(unit.flight.attitude).Forward(), unit.flight.airDensity, gun);
        unit.events.fired = true;
        return;
    }
}

void AdvanceBullets(GameState& state, GameSettings const& settings, double step) noexcept
{
    Targets targets = LivingAircraft(state, settings);
    for (Tracer& tracer : state.tracers)
    {
        if (!tracer.active)
        {
            continue;
        }
        Unit const& shooter = state.TeamOf(tracer.side).units[tracer.slot];
        shared::ballistics::GunSettings const& gun = LoadoutOf(settings, shooter).weapon.gun;
        shared::math3d::Vec3 const from = tracer.bullet.position;
        shared::ballistics::Advance(tracer.bullet, gun, step);
        if (shared::ballistics::Armed(tracer.bullet, gun))
        {
            int const hit = FirstTargetHit(tracer, from, targets);
            if (hit != shared::combat::NoHit)
            {
                auto const index = static_cast<std::size_t>(hit);
                ApplyHit(state, tracer, targets.sides[index], targets.slots[index]);
                tracer.active = false;
                // An aircraft shot down by this bullet is no longer there for the next ones.
                targets = LivingAircraft(state, settings);
                continue;
            }
        }
        if (shared::ballistics::Spent(tracer.bullet, gun) || tracer.bullet.position.z <= 0.0)
        {
            tracer.active = false;
        }
    }
}

double GunReach(GameSettings const& settings, Unit const& unit, shared::math3d::Vec3 point) noexcept
{
    shared::ballistics::RangeTable const& table = *LoadoutOf(settings, unit).weapon.range;
    shared::math3d::Vec3 const line = point - unit.flight.position;
    double const longest = table.MaximumRange(unit.flight.airspeed, shared::math3d::ElevationOf(line),
        unit.flight.airDensity);
    double const shortest = table.MinimumRange();
    // A weapon whose table would not reach past its arming distance reaches nothing.
    double const span = std::max(longest - shortest, 1.0);
    return (shared::math3d::Norm(line) - shortest) / span;
}

std::size_t BulletsInFlight(GameState const& state) noexcept
{
    std::size_t count = 0;
    for (Tracer const& tracer : state.tracers)
    {
        count += tracer.active ? 1 : 0;
    }
    return count;
}

} // namespace ppo::examples::cloudbreak
