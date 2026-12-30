// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/combat_rules.cpp
 * @brief Shots, bullets in flight and hits.
 * @details A bullet is a point with drag and gravity, advanced at the physics rate; the path it
 * covered in a step is tested against spheres, so a fast bullet cannot jump over a target.
 */
#include "combat_rules.hpp"

#include "combat.hpp"
#include "rules.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace ppo::examples::cloudbreak {
namespace {

using shared::combat::HitSphere;

/** @brief Entries of the targets: every aircraft of both teams, and the objective of each camp. */
constexpr std::size_t TargetCapacity = 2 * TeamCapacity + 2;

/** @brief What a bullet can hit at this instant, and whose it is. */
struct Targets final
{
    /** @brief Hit sphere of each target. */
    std::array<HitSphere, TargetCapacity> spheres{};
    /** @brief Camp of each target. */
    std::array<Side, TargetCapacity> sides{};
    /** @brief Slot of the aircraft, or ObjectiveSlot for the camp's ground objective. */
    std::array<std::uint8_t, TargetCapacity> slots{};
    /** @brief Entries in use. */
    std::size_t count = 0;
};

/** @brief Value of Targets::slots that names a camp's ground objective. */
constexpr std::uint8_t ObjectiveSlot = static_cast<std::uint8_t>(TeamCapacity);

/** @brief Every living aircraft and standing objective, of both camps. */
Targets LivingTargets(GameState const& state, GameSettings const& settings) noexcept
{
    Targets targets{};
    auto const add = [&targets](HitSphere sphere, Side side, std::size_t slot) {
        targets.spheres[targets.count] = sphere;
        targets.sides[targets.count] = side;
        targets.slots[targets.count] = static_cast<std::uint8_t>(slot);
        ++targets.count;
    };
    for (Side const side : {Side::Blue, Side::Red})
    {
        Team const& team = state.TeamOf(side);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            Unit const& unit = team.units[slot];
            if (unit.alive)
            {
                add({unit.flight.position, LoadoutOf(settings, unit).aircraft.hitRadius}, side, slot);
            }
        }
        Objective const& objective = state.objectives[TeamIndex(side)];
        if (objective.present && shared::world3d::Alive(objective.target))
        {
            add({objective.target.position, objective.target.hitRadius}, side, ObjectiveSlot);
        }
    }
    return targets;
}

/** @brief Takes one hit point from an aircraft or an objective and records who is concerned. */
void ApplyHit(GameState& state, Tracer const& tracer, Side targetSide, std::size_t targetSlot) noexcept
{
    Unit& shooter = state.TeamOf(tracer.side).units[tracer.slot];
    if (targetSlot == ObjectiveSlot)
    {
        // A bullet takes one hit point from a ground objective, whoever fires (a missile destroys it).
        --state.objectives[TeamIndex(targetSide)].target.hitPoints;
        if (targetSide != tracer.side)
        {
            ++shooter.events.objectiveHits;
        }
        return;
    }
    Team& targetTeam = state.TeamOf(targetSide);
    Unit& target = targetTeam.units[targetSlot];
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

/** @brief Index in `targets` of what a bullet's path of the step enters first, its own shooter excepted, or NoHit. */
int FirstTargetHit(Tracer const& tracer, shared::math3d::Vec3 from, Targets const& targets) noexcept
{
    std::array<HitSphere, TargetCapacity> others{};
    std::array<int, TargetCapacity> indices{};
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

/** @brief Corrections of the assisted line by the simulated bullet's miss. */
constexpr int AimPasses = 4;

/**
 * @brief How near a bullet fired now along `direction` passes to the enemy, both flying on:
 *        the bullet with its drag and gravity, the enemy keeping its velocity.
 * @param shooter Aircraft that would fire.
 * @param enemy Aircraft aimed at.
 * @param direction Unit line of fire.
 * @param gun Gun and bullet.
 * @param step Integration step, in seconds.
 * @return The smallest distance between the two, in metres, sampled at every step.
 * @param miss Receives, when given, the enemy minus the bullet at their closest.
 */
double BallisticMiss(Unit const& shooter, Unit const& enemy, shared::math3d::Vec3 direction,
    shared::ballistics::GunSettings const& gun, double step, shared::math3d::Vec3* miss = nullptr) noexcept
{
    shared::ballistics::Bullet bullet = shared::ballistics::Launch(shooter.flight.position, shooter.flight.velocity,
        direction, shooter.flight.airDensity, gun);
    double closest = std::numeric_limits<double>::infinity();
    shared::math3d::Vec3 gap{};
    // The distance falls, then grows: stop at the first growth, the closest approach is passed.
    while (!shared::ballistics::Spent(bullet, gun))
    {
        shared::ballistics::Advance(bullet, gun, step);
        shared::math3d::Vec3 const target = enemy.flight.position + enemy.flight.velocity * bullet.age;
        shared::math3d::Vec3 const between = target - bullet.position;
        double const distance = shared::math3d::Norm(between);
        if (distance > closest)
        {
            break;
        }
        closest = distance;
        gap = between;
    }
    if (miss != nullptr)
    {
        *miss = gap;
    }
    return closest;
}

/**
 * @brief Quality of a round fired now along `direction`, in [0, 1]: 2^(-miss / near-miss
 *        radius) for the nearest miss over the living enemy aircraft (BallisticMiss), 0
 *        without one.
 * @details Computed when the round leaves and continuous in the miss. It is recorded in
 * UnitStepEvents::shotQuality; no reward channel reads it.
 */
double ShotQuality(GameState const& state, Side side, Unit const& shooter, shared::math3d::Vec3 direction,
    shared::ballistics::GunSettings const& gun, GameSettings const& settings) noexcept
{
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        Unit const& enemy = enemies.units[slot];
        if (enemy.alive)
        {
            nearest = std::min(nearest, BallisticMiss(shooter, enemy, direction, gun, settings.arena.timing.physicsStep));
        }
    }
    if (!std::isfinite(nearest))
    {
        return 0.0;
    }
    return std::exp2(-nearest / settings.arena.nearMissRadius);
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
    double step, shared::math3d::Vec3 const* line) noexcept
{
    Unit& unit = state.TeamOf(side).units[slot];
    Weapon const& weapon = LoadoutOf(settings, unit).weapon;
    if (!weapon.Carried())
    {
        // Without a gun a request for a shot does nothing.
        return;
    }
    shared::ballistics::GunSettings const& gun = weapon.gun;
    // The gun's clock runs whether or not a shot is asked: the rate of fire is the gun's.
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
        shared::math3d::Vec3 const direction = line != nullptr ? *line : shared::aircraft3d::WorldNose(unit.flight);
        tracer.bullet = shared::ballistics::Launch(unit.flight.position, unit.flight.velocity, direction,
            unit.flight.airDensity, gun);
        unit.events.fired = true;
        unit.events.shotQuality = ShotQuality(state, side, unit, direction, gun, settings);
        return;
    }
}

void AdvanceBullets(GameState& state, GameSettings const& settings, double step) noexcept
{
    // Bullets are resolved one after the other: a target taken out by one is not hit again.
    Targets targets = LivingTargets(state, settings);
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
                // What this bullet put out of the game is no longer there for the next ones.
                targets = LivingTargets(state, settings);
                continue;
            }
        }
        if (shared::ballistics::Spent(tracer.bullet, gun) || tracer.bullet.position.z <= 0.0)
        {
            tracer.active = false;
        }
    }
}

bool AssistedFiringLine(GameState const& state, Side side, std::size_t slot, GameSettings const& settings, double cone,
    shared::math3d::Vec3& line) noexcept
{
    using shared::math3d::Vec3;
    Unit const& unit = state.TeamOf(side).units[slot];
    Loadout const& loadout = LoadoutOf(settings, unit);
    if (!loadout.weapon.Carried())
    {
        return false;
    }
    shared::ballistics::GunSettings const& gun = loadout.weapon.gun;
    Vec3 const nose = shared::aircraft3d::WorldNose(unit.flight);
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    bool led = false;
    for (std::size_t enemySlot = 0; enemySlot < enemies.count; ++enemySlot)
    {
        Unit const& enemy = enemies.units[enemySlot];
        if (!enemy.alive)
        {
            continue;
        }
        Vec3 const offset = enemy.flight.position - unit.flight.position;
        double const distance = shared::math3d::Norm(offset);
        double const range = loadout.weapon.range->MaximumRange(unit.flight.airspeed,
            shared::math3d::ElevationOf(offset), unit.flight.airDensity);
        if (distance < gun.armingDistance || distance > range)
        {
            continue;
        }
        // Both tests use the simulated bullet, so "fires" means "would hit if the enemy flew on".
        double const radius = LoadoutOf(settings, enemy).aircraft.hitRadius;
        double const step = settings.arena.timing.physicsStep;
        if (shared::math3d::Dot(offset, nose) > 0.0 && BallisticMiss(unit, enemy, nose, gun, step) <= radius)
        {
            // The nose itself is on the target: nothing to assist.
            line = nose;
            return true;
        }
        if (led || cone <= 0.0)
        {
            continue;
        }
        // The line that meets the enemy: a straight-line guess first, then corrected by what
        // the real bullet (drag and gravity) misses by.
        double const flight = distance / gun.muzzleSpeed;
        Vec3 aim = offset + (enemy.flight.velocity - unit.flight.velocity) * flight;
        aim.z += 0.5 * shared::math3d::StandardGravity * flight * flight;
        // Fixed-point correction: add the miss vector to the aim point and simulate again.
        for (int pass = 0; pass < AimPasses; ++pass)
        {
            Vec3 const direction = aim * (1.0 / shared::math3d::Norm(aim));
            Vec3 miss{};
            if (BallisticMiss(unit, enemy, direction, gun, step, &miss) <= radius)
            {
                double const along = shared::math3d::Dot(direction, nose);
                if (along > 0.0 && std::acos(std::min(along, 1.0)) <= cone)
                {
                    line = direction;
                    led = true;
                }
                break;
            }
            aim = aim + miss;
        }
    }
    return led;
}

bool HasFiringSolution(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept
{
    shared::math3d::Vec3 line{};
    return AssistedFiringLine(state, side, slot, settings, 0.0, line);
}

double GunReach(GameSettings const& settings, Unit const& unit, shared::math3d::Vec3 point) noexcept
{
    Weapon const& weapon = LoadoutOf(settings, unit).weapon;
    if (!weapon.Carried())
    {
        // Nothing is ever within the reach of a gun the aircraft does not carry.
        return std::numeric_limits<double>::infinity();
    }
    shared::ballistics::RangeTable const& table = *weapon.range;
    shared::math3d::Vec3 const line = point - unit.flight.position;
    double const longest = table.MaximumRange(unit.flight.airspeed, shared::math3d::ElevationOf(line),
        unit.flight.airDensity);
    double const shortest = table.MinimumRange();
    // A weapon whose table would not reach past its arming distance reaches nothing.
    double const span = std::max(longest - shortest, 1.0);
    return (shared::math3d::Norm(line) - shortest) / span;
}

bool InHostileZone(GameState const& state, Side side, shared::math3d::Vec3 point) noexcept
{
    for (std::size_t index = 0; index < state.zoneCount; ++index)
    {
        if (state.zones[index].hostileTo == side && shared::world3d::Contains(state.zones[index], point))
        {
            return true;
        }
    }
    return false;
}

void ApplyZoneHazards(GameState& state, Side side, double interval, double step) noexcept
{
    Team& team = state.TeamOf(side);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit& unit = team.units[slot];
        if (!unit.alive)
        {
            continue;
        }
        bool const inside = InHostileZone(state, side, unit.flight.position);
        unit.hitPoints -= shared::combat::ZoneHazardDamage(unit.zoneSeconds, inside, step, interval);
        if (unit.hitPoints <= 0)
        {
            unit.hitPoints = 0;
            LoseUnit(team, slot, LossCause::Zone);
        }
    }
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
