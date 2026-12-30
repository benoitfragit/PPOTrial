// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/missile_rules.cpp
 * @brief Missile locks, launches, flight and hits.
 * @details Flight model of the game: constant speed, pure pursuit (turning towards where the
 * target is now, without leading it) with a bounded turn rate, and a permanent loss of the lock
 * outside the seeker cone.
 */
#include "missile_rules.hpp"

#include "combat.hpp"
#include "combat_rules.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace ppo::examples::cloudbreak {
namespace {

using shared::math3d::Dot;
using shared::math3d::Norm;
using shared::math3d::Normalized;

/** @brief Angle between two directions, in radians; 0 when either is null. */
double AngleBetween(Vec3 first, Vec3 second) noexcept
{
    double const lengths = Norm(first) * Norm(second);
    if (lengths <= 0.0)
    {
        return 0.0;
    }
    return std::acos(std::clamp(Dot(first, second) / lengths, -1.0, 1.0));
}

/**
 * @brief The direction `from` turned towards `towards` by at most `largestTurn` radians, in
 *        the plane of the two: `towards` itself when it is that close.
 * @details Used while the target is in the seeker cone (at most 90 degrees off): the two
 * directions are never opposite, so the plane of the turn is always defined.
 */
Vec3 TurnTowards(Vec3 from, Vec3 towards, double largestTurn) noexcept
{
    Vec3 const current = Normalized(from);
    Vec3 const wanted = Normalized(towards, current);
    double const angle = AngleBetween(current, wanted);
    if (angle <= largestTurn)
    {
        return wanted;
    }
    // The unit direction in the plane of the turn, square to the current one.
    Vec3 const side = Normalized(wanted - current * Dot(current, wanted), current);
    return current * std::cos(largestTurn) + side * std::sin(largestTurn);
}

/** @brief Where a missile's target is and how near a hit must pass. */
struct MissileAim final
{
    /** @brief Where the target is now. */
    Vec3 position{};
    /** @brief Radius of the target's sphere, in metres. */
    double hitRadius = 0.0;
};

/** @brief The enemy camp's ground objective, when it stands. */
shared::world3d::GroundObjective const* StandingObjective(GameState const& state, Side enemy) noexcept
{
    Objective const& objective = state.objectives[TeamIndex(enemy)];
    return objective.present && shared::world3d::Alive(objective.target) ? &objective.target : nullptr;
}

/** @brief The missile's target, or nothing once the target is out of the game. */
std::optional<MissileAim> TargetOf(GameState const& state, Missile const& missile, GameSettings const& settings) noexcept
{
    Side const enemy = shared::world3d::Opponent(missile.side);
    if (missile.target == MissileObjectiveTarget)
    {
        shared::world3d::GroundObjective const* const objective = StandingObjective(state, enemy);
        if (objective == nullptr)
        {
            return std::nullopt;
        }
        return MissileAim{objective->position, objective->hitRadius};
    }
    Team const& enemies = state.TeamOf(enemy);
    if (missile.target >= enemies.count || !enemies.units[missile.target].alive)
    {
        return std::nullopt;
    }
    Unit const& target = enemies.units[missile.target];
    return MissileAim{target.flight.position, LoadoutOf(settings, target).aircraft.hitRadius};
}

/** @brief Destroys the missile's target by its hit, and records who is concerned. */
void ApplyMissileHit(GameState& state, Missile const& missile) noexcept
{
    UnitStepEvents& launcherEvents = state.TeamOf(missile.side).units[missile.slot].events;
    if (missile.target == MissileObjectiveTarget)
    {
        // One missile is one hit on the objective for the rewards, whatever the hit points it takes.
        state.objectives[TeamIndex(shared::world3d::Opponent(missile.side))].target.hitPoints = 0;
        ++launcherEvents.objectiveHits;
        return;
    }
    Team& enemies = state.TeamOf(shared::world3d::Opponent(missile.side));
    Unit& target = enemies.units[missile.target];
    // One missile is one hit for the counts and the rewards, whatever the hit points it takes.
    ++launcherEvents.hitsDealt;
    ++launcherEvents.missileHits;
    ++target.events.hitsTaken;
    target.hitPoints = 0;
    LoseUnit(enemies, missile.target, LossCause::Shot);
}

/** @brief One physics step of one active missile. */
void AdvanceMissile(GameState& state, Missile& missile, GameSettings const& settings, double step) noexcept
{
    Unit const& launcher = state.TeamOf(missile.side).units[missile.slot];
    // The launcher's type, even once the launcher is lost: a missile flies on by itself.
    MissileType const& type = LoadoutOf(settings, launcher).missile;
    std::optional<MissileAim> const target = TargetOf(state, missile, settings);
    if (!target)
    {
        // Its target is out of the game: nothing is left for it to harm.
        missile.active = false;
        return;
    }
    Vec3 const line = target->position - missile.position;
    if (missile.locked && AngleBetween(missile.velocity, line) > type.seekerCone)
    {
        // The target left the seeker cone: the missile never finds it again.
        missile.locked = false;
    }
    // Turn by at most turnRate * step towards the target, then fly; the speed stays constant.
    // Without a lock the velocity is left as it is: the missile flies straight.
    if (missile.locked)
    {
        missile.velocity = TurnTowards(missile.velocity, line, type.turnRate * step) * type.speed;
    }
    Vec3 const from = missile.position;
    missile.position = missile.position + missile.velocity * step;
    missile.age += step;
    // The proximity fuse is a property of the missile. A physically larger target keeps its
    // own radius instead of becoming harder to hit.
    // The segment flown in this step against the target's sphere: no jump over the target.
    shared::combat::HitSphere const sphere{target->position, std::max(target->hitRadius, type.hitRadius)};
    if (missile.locked && shared::combat::FirstSphereHit(from, missile.position, &sphere, 1) != shared::combat::NoHit)
    {
        ApplyMissileHit(state, missile);
        missile.active = false;
        return;
    }
    if (missile.age >= type.lifetime || missile.position.z <= 0.0)
    {
        missile.active = false;
    }
}

/** @brief A living unit with a missile left and none of its own in flight. */
bool CanLaunch(GameState const& state, Side side, std::size_t slot) noexcept
{
    Team const& team = state.TeamOf(side);
    if (slot >= team.count)
    {
        return false;
    }
    Unit const& unit = team.units[slot];
    return unit.alive && unit.missiles > 0 && !MissileInFlight(state, side, slot);
}

} // namespace

int LockTarget(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept
{
    Unit const& unit = state.TeamOf(side).units[slot];
    MissileType const& type = LoadoutOf(settings, unit).missile;
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    Vec3 const nose = shared::aircraft3d::WorldNose(unit.flight);
    int chosen = NoMissileTarget;
    double smallestAngle = std::numeric_limits<double>::infinity();
    for (std::size_t enemy = 0; enemy < enemies.count; ++enemy)
    {
        Unit const& candidate = enemies.units[enemy];
        if (!candidate.alive)
        {
            continue;
        }
        Vec3 const line = candidate.flight.position - unit.flight.position;
        double const angle = AngleBetween(nose, line);
        if (Norm(line) > type.lockRange || angle > type.seekerCone)
        {
            continue;
        }
        if (angle < smallestAngle)
        {
            smallestAngle = angle;
            chosen = static_cast<int>(enemy);
        }
    }
    // Among the aircraft in range and cone, the one nearest the nose, not the nearest one.
    // A scripted striker prefers the ground objective. All other launchers keep an
    // aircraft lock even if the objective is closer to the nose.
    if (shared::world3d::GroundObjective const* const objective = StandingObjective(state, shared::world3d::Opponent(side)))
    {
        bool const striker = unit.redType >= 0
            && settings.redTypes[static_cast<std::size_t>(unit.redType)].behaviour.tactic == Tactic::Striker;
        Vec3 const line = objective->position - unit.flight.position;
        bool const lockable = Norm(line) <= type.lockRange && AngleBetween(nose, line) <= type.seekerCone;
        if (lockable && (striker || chosen == NoMissileTarget))
        {
            chosen = MissileObjectiveTarget;
        }
    }
    return chosen;
}

bool MissileInFlight(GameState const& state, Side side, std::size_t slot) noexcept
{
    for (Missile const& missile : state.missiles)
    {
        if (missile.active && missile.side == side && missile.slot == slot)
        {
            return true;
        }
    }
    return false;
}

bool MissileAvailable(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept
{
    if (!CanLaunch(state, side, slot))
    {
        return false;
    }
    Unit const& unit = state.TeamOf(side).units[slot];
    bool const assisted = state.assistedMissiles && unit.redType < 0;
    return LoadoutOf(settings, unit).missile.Carried() && !assisted
        && LockTarget(state, side, slot, settings) != NoMissileTarget;
}

bool ReadyToLaunch(GameState const& state, Side side, std::size_t slot, GameSettings const& settings) noexcept
{
    if (!CanLaunch(state, side, slot))
    {
        return false;
    }
    int const target = LockTarget(state, side, slot, settings);
    if (target == NoMissileTarget)
    {
        return false;
    }
    Unit const& unit = state.TeamOf(side).units[slot];
    Side const enemy = shared::world3d::Opponent(side);
    Vec3 const targetPosition = target == MissileObjectiveTarget
        ? state.objectives[TeamIndex(enemy)].target.position
        : state.TeamOf(enemy).units[static_cast<std::size_t>(target)].flight.position;
    MissileType const& missile = LoadoutOf(settings, unit).missile;
    Vec3 const line = targetPosition - unit.flight.position;
    Vec3 const nose = shared::aircraft3d::WorldNose(unit.flight);
    return Norm(line) <= missile.launchDistance && AngleBetween(nose, line) <= missile.launchCone;
}

bool LaunchMissile(GameState& state, Side side, std::size_t slot, GameSettings const& settings) noexcept
{
    if (!CanLaunch(state, side, slot))
    {
        return false;
    }
    int const target = LockTarget(state, side, slot, settings);
    if (target == NoMissileTarget)
    {
        return false;
    }
    // One missile in flight per aircraft: the capacity holds them all, a free entry exists.
    for (Missile& missile : state.missiles)
    {
        if (missile.active)
        {
            continue;
        }
        Unit& unit = state.TeamOf(side).units[slot];
        MissileType const& type = LoadoutOf(settings, unit).missile;
        missile = Missile{};
        missile.active = true;
        missile.side = side;
        missile.slot = static_cast<std::uint8_t>(slot);
        missile.target = static_cast<std::uint8_t>(target);
        missile.locked = true;
        missile.position = unit.flight.position;
        missile.velocity = shared::aircraft3d::WorldNose(unit.flight) * type.speed;
        --unit.missiles;
        unit.events.launched = true;
        return true;
    }
    return false;
}

void AdvanceMissiles(GameState& state, GameSettings const& settings, double step) noexcept
{
    for (Missile& missile : state.missiles)
    {
        if (!missile.active)
        {
            continue;
        }
        AdvanceMissile(state, missile, settings, step);
    }
}

int MissileThreat(GameState const& state, Side side, std::size_t slot) noexcept
{
    Unit const& unit = state.TeamOf(side).units[slot];
    Side const enemy = shared::world3d::Opponent(side);
    int nearest = NoMissileTarget;
    double nearestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < state.missiles.size(); ++index)
    {
        Missile const& missile = state.missiles[index];
        if (!missile.active || !missile.locked || missile.side != enemy || missile.target != slot)
        {
            continue;
        }
        double const distance = shared::math3d::Distance(missile.position, unit.flight.position);
        if (distance < nearestDistance)
        {
            nearestDistance = distance;
            nearest = static_cast<int>(index);
        }
    }
    return nearest;
}

bool MissileChasing(GameState const& state, Side side, std::size_t enemySlot) noexcept
{
    for (Missile const& missile : state.missiles)
    {
        if (missile.active && missile.locked && missile.side == side && missile.target == enemySlot)
        {
            return true;
        }
    }
    return false;
}

std::size_t MissilesInFlight(GameState const& state) noexcept
{
    std::size_t count = 0;
    for (Missile const& missile : state.missiles)
    {
        count += missile.active ? 1 : 0;
    }
    return count;
}

} // namespace ppo::examples::cloudbreak
