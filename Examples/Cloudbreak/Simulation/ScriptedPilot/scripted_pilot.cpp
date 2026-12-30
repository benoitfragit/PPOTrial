// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/ScriptedPilot/scripted_pilot.cpp
 * @brief Tactics of the scripted pilots: hold a course, fly the patrol, attack, break away from a missile.
 * @details Every tactic returns an Intent, a goal and whether its gun is aimed; Decide chooses
 * the tactic, then corrects the goal in a fixed order. Places, lines and noses are in the world
 * frame; a heading or a climb to fly is always read in the local horizon of the aircraft (Seen),
 * the one its flight laws measure against.
 */
#include "scripted_pilot.hpp"

#include "combat_rules.hpp"
#include "math3d.hpp"
#include "missile_rules.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <optional>

namespace ppo::examples::cloudbreak {
namespace {

using shared::math3d::Distance;
using shared::math3d::ElevationOf;
using shared::math3d::HeadingOf;
using shared::math3d::Norm;
using shared::math3d::Rotation;
using shared::math3d::StandardGravity;

/**
 * @brief A direction of the world frame as the unit sees it, in its local horizon: the
 *        frame its attitude, and so the goals of its flight laws, are read in.
 */
Vec3 Seen(Unit const& unit, Vec3 world) noexcept
{
    return shared::aircraft3d::ToLocal(unit.flight.localAxes, world);
}

/**
 * @brief Where to point a gun to hit a target, moving or not: the offset to the target, moved by
 *        the relative velocity during the bullet's flight and raised by the bullet's fall.
 * @details The bullet leaves with the shooter's velocity plus the muzzle speed along the
 * nose, so only the relative velocity matters. The time of flight is refined once from the
 * straight-line guess; drag is left out, which a short range forgives.
 */
Vec3 AimOffset(Unit const& shooter, Vec3 targetPosition, Vec3 targetVelocity, double muzzleSpeed) noexcept
{
    Vec3 const offset = targetPosition - shooter.flight.position;
    Vec3 const relativeVelocity = targetVelocity - shooter.flight.velocity;
    double time = Norm(offset) / muzzleSpeed;
    time = Norm(offset + relativeVelocity * time) / muzzleSpeed;
    Vec3 aim = offset + relativeVelocity * time;
    aim.z += 0.5 * StandardGravity * time * time;
    return aim;
}

/** @brief Angle between two directions, in radians. */
double AngleBetween(Vec3 first, Vec3 second) noexcept
{
    double const product = Norm(first) * Norm(second);
    if (product <= 0.0)
    {
        return 0.0;
    }
    return std::acos(std::clamp(shared::math3d::Dot(first, second) / product, -1.0, 1.0));
}

} // namespace

ScriptedPilot::ScriptedPilot(std::shared_ptr<GameSettings const> settings) : settings_(std::move(settings)) {}

void ScriptedPilot::Reset(GameState const& state, Side side, std::mt19937& random)
{
    provoked_ = false;
    lastDecision_ = -1.0;
    Team const& team = state.TeamOf(side);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit const& unit = team.units[slot];
        Memory& memory = memory_[slot];
        memory = Memory{};
        // A pending Red has no start yet: it takes its course and its altitude when it arrives.
        if (unit.alive)
        {
            RememberStart(unit, memory);
        }
        if (unit.redType < 0)
        {
            continue;
        }
        double const error = settings_->redTypes[static_cast<std::size_t>(unit.redType)].behaviour.aimError;
        memory.aimErrorRight = UniformDraw(random, -error, error);
        memory.aimErrorUp = UniformDraw(random, -error, error);
    }
}

void ScriptedPilot::RememberStart(Unit const& unit, Memory& memory) noexcept
{
    memory.course = unit.flight.attitude.heading;
    memory.cruiseAltitude = unit.flight.altitude;
    memory.started = true;
}

ScriptedPilot::Intent ScriptedPilot::HoldCourse(Unit const& unit, Memory const& memory,
    ScriptedBehaviour const& behaviour) const noexcept
{
    FlightLaws const& laws = LoadoutOf(*settings_, unit).aircraft.laws;
    return {{memory.course, ClimbTowards(memory.cruiseAltitude, unit.flight, laws), behaviour.cruiseSpeed}, false};
}

ScriptedPilot::Intent ScriptedPilot::FlyPatrol(GameState const& state, Side side, std::size_t slot,
    ScriptedBehaviour const& behaviour) const noexcept
{
    // Both roles chase a point kept ahead of them, not the nearest one: aiming at a point one is
    // almost on makes the heading swing from side to side.
    ScriptedPilotSettings const& pilot = settings_->arena.scriptedPilot;
    Team const& team = state.TeamOf(side);
    Unit const& unit = team.units[slot];
    FlightLaws const& laws = LoadoutOf(*settings_, unit).aircraft.laws;
    std::optional<Vec3> const place = WedgePlace(team, slot, settings_->arena.patrol);
    if (place)
    {
        // A wingman flies to a point ahead of its place, along its leader's course, and
        // catches up or waits with its speed: leader's speed + gain * metres it trails, bounded.
        Unit const& leader = team.units[static_cast<std::size_t>(team.patrols[unit.patrol].leader)];
        Vec3 const course = shared::aircraft3d::WorldNose(leader.flight);
        Vec3 const ahead = *place + course * pilot.formationLead - unit.flight.position;
        double const trailing = shared::math3d::Dot(*place - unit.flight.position, course);
        double const speed = leader.flight.airspeed
            + std::clamp(pilot.formationSpeedGain * trailing, -pilot.formationSpeedRange, pilot.formationSpeedRange);
        return {{HeadingOf(Seen(unit, ahead)), ClimbTowardsPoint(*place, unit.flight, laws), speed}, false};
    }
    // A leader, or an aircraft without one, aims at its racetrack a little ahead of where it is.
    Racetrack const& track = team.patrols[unit.patrol].track;
    TrackProjection const projection = ProjectOnTrack(track, unit.flight.position);
    Vec3 const ahead = PointOnTrack(track, projection.arc + pilot.trackLead) - unit.flight.position;
    return {{HeadingOf(Seen(unit, ahead)), ClimbTowardsPoint(track.center, unit.flight, laws), behaviour.cruiseSpeed}, false};
}

ScriptedPilot::Intent ScriptedPilot::AimAt(Unit const& unit, Vec3 targetPosition, Vec3 targetVelocity,
    double targetRadius, Memory const& memory, RedType const& type) const noexcept
{
    Intent intent{};
    if (!type.loadout.weapon.Carried())
    {
        // Without a gun it points its nose at the target, where its missile locks: no lead, the
        // missile steers itself.
        Vec3 const line = Seen(unit, targetPosition - unit.flight.position);
        intent.goal = {HeadingOf(line), ElevationOf(line), type.behaviour.cruiseSpeed};
        return intent;
    }
    shared::ballistics::GunSettings const& gun = type.loadout.weapon.gun;
    // In the local horizon, as the nose below.
    Vec3 const aim = Seen(unit, AimOffset(unit, targetPosition, targetVelocity, gun.muzzleSpeed));
    intent.goal.heading = HeadingOf(aim) + memory.aimErrorRight;
    // The gun fires along the nose, which sits above the flight path by the angle of attack.
    double const noseAbovePath = unit.flight.angleOfAttack * std::cos(unit.flight.attitude.roll);
    intent.goal.climbAngle = ElevationOf(aim) + memory.aimErrorUp - noseAbovePath;
    intent.goal.airspeed = type.behaviour.cruiseSpeed;
    // A shot is worth it when the nose is on the aim point, the bullet has had time to arm and
    // the target is well within the reach of the gun at this speed, slope and air density.
    // The distance a bullet travels to the target's surface.
    double const distance = Distance(unit.flight.position, targetPosition) - targetRadius;
    double const range = type.loadout.weapon.range->MaximumRange(unit.flight.airspeed, ElevationOf(aim),
        unit.flight.airDensity);
    Vec3 const nose = Rotation(unit.flight.attitude).Forward();
    intent.aimed = AngleBetween(nose, aim) <= type.behaviour.fireCone && distance >= gun.armingDistance
        && distance <= type.behaviour.fireRangeShare * range;
    return intent;
}

ScriptedPilot::Intent ScriptedPilot::Attack(GameState const& state, Side side, std::size_t slot, Unit const& target,
    Memory const& memory, RedType const& type) const noexcept
{
    Team const& team = state.TeamOf(side);
    Unit const& unit = team.units[slot];
    Intent intent = AimAt(unit, target.flight.position, target.flight.velocity, 0.0, memory, type);
    double const offset = settings_->arena.scriptedPilot.pincerOffset;
    Vec3 const line = target.flight.position - unit.flight.position;
    bool const wingman = team.patrols[unit.patrol].leader != static_cast<int>(slot);
    if (type.behaviour.coordination == Coordination::Pincer && wingman && shared::math3d::HorizontalNorm(line) > 2.0 * offset)
    {
        // A pincer's wingmen come at the target from the sides: odd slots from its left, even
        // ones from its right, until they are close enough to aim.
        Vec3 const sideways = shared::math3d::Normalized(Vec3{-line.y, line.x, 0.0}) * (slot % 2 == 0 ? offset : -offset);
        intent.goal.heading = HeadingOf(Seen(unit, line + sideways));
        intent.aimed = false;
    }
    return intent;
}

ScriptedPilot::Intent ScriptedPilot::Strike(Unit const& unit, shared::world3d::GroundObjective const& objective,
    Memory& memory, RedType const& type) const noexcept
{
    ScriptedPilotSettings const& pilot = settings_->arena.scriptedPilot;
    FlightLaws const& laws = type.loadout.aircraft.laws;
    Vec3 const offset = objective.position - unit.flight.position;
    double const distance = shared::math3d::HorizontalNorm(offset);
    // After a pass it flies straight on, climbing back, until it is far enough to come back.
    // Two distances, not one: with a single limit it would turn back as soon as it had crossed
    // it, too close to aim again.
    if (distance < pilot.strikeBreak)
    {
        memory.breakingAway = true;
    }
    else if (distance > pilot.strikeEgress)
    {
        memory.breakingAway = false;
    }
    if (memory.breakingAway)
    {
        return {{HeadingOf(unit.flight.localVelocity), ClimbTowards(pilot.strikeAltitude, unit.flight, laws),
                    type.behaviour.cruiseSpeed},
            false};
    }
    if (distance > pilot.strikeDistance)
    {
        return {{HeadingOf(Seen(unit, offset)), ClimbTowards(pilot.strikeAltitude, unit.flight, laws), type.behaviour.cruiseSpeed}, false};
    }
    return AimAt(unit, objective.position, Vec3{}, objective.hitRadius, memory, type);
}

ScriptedPilot::Intent ScriptedPilot::Evade(Unit const& unit, Missile const& missile,
    ScriptedBehaviour const& behaviour) const noexcept
{
    // Square to the missile's line of sight, on the side nearer the current heading: the turn
    // that sweeps the target fastest across the missile's view and out of its cone.
    double const line = HeadingOf(Seen(unit, unit.flight.position - missile.position));
    double const heading = unit.flight.attitude.heading;
    double const left = shared::math3d::WrapAngle(line - 0.5 * shared::math3d::Pi);
    double const right = shared::math3d::WrapAngle(line + 0.5 * shared::math3d::Pi);
    bool const nearerLeft = std::abs(shared::math3d::WrapAngle(left - heading))
        < std::abs(shared::math3d::WrapAngle(right - heading));
    return {{nearerLeft ? left : right, 0.0, behaviour.cruiseSpeed}, false};
}

int ScriptedPilot::ChooseTarget(GameState const& state, Side side, std::size_t slot,
    ScriptedBehaviour const& behaviour) const noexcept
{
    Team const& team = state.TeamOf(side);
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    // A coordinated patrol measures the threat from its leader: its wingmen take the leader's
    // target (pincer) or attack what comes near it (cover). A lost leader is replaced by the
    // rules of the game, so the reference is a living aircraft.
    Unit const* reference = &team.units[slot];
    int const leader = team.patrols[reference->patrol].leader;
    if (behaviour.coordination != Coordination::None && leader >= 0)
    {
        reference = &team.units[static_cast<std::size_t>(leader)];
    }
    int nearest = -1;
    double nearestDistance = 0.0;
    for (std::size_t enemy = 0; enemy < enemies.count; ++enemy)
    {
        if (!enemies.units[enemy].alive)
        {
            continue;
        }
        double const distance = Distance(reference->flight.position, enemies.units[enemy].flight.position);
        if (nearest < 0 || distance < nearestDistance)
        {
            nearest = static_cast<int>(enemy);
            nearestDistance = distance;
        }
    }
    if (nearest >= 0 && !provoked_ && nearestDistance > behaviour.pursuitRange)
    {
        return -1;
    }
    return nearest;
}

void ScriptedPilot::AvoidMates(Team const& team, std::size_t slot, FlightGoal& goal) const noexcept
{
    ScriptedPilotSettings const& pilot = settings_->arena.scriptedPilot;
    for (std::size_t other = 0; other < team.count; ++other)
    {
        if (other == slot || !team.units[other].alive)
        {
            continue;
        }
        if (Distance(team.units[slot].flight.position, team.units[other].flight.position) < pilot.mateSeparation)
        {
            // The slots decide who climbs: both aircraft come to opposite answers without a word.
            goal.climbAngle += slot < other ? pilot.recoveryClimb : -pilot.recoveryClimb;
            return;
        }
    }
}

ScriptedPilot::Correction ScriptedPilot::KeepInside(GameState const& state, Unit const& unit,
    FlightGoal& goal) const noexcept
{
    Correction correction{};
    ScriptedPilotSettings const& pilot = settings_->arena.scriptedPilot;
    Vec3 const ahead = unit.flight.position + unit.flight.velocity * pilot.lookahead;
    // The floor and the ceiling are looked for closer ahead than the walls: an aircraft pulls
    // up faster than it turns back, and a strike on a ground objective needs to dive low.
    // Heights are altitudes, climbed at the vertical speed of the local horizon.
    double const heightAhead = unit.flight.altitude + unit.flight.localVelocity.z * pilot.altitudeLookahead;
    shared::world3d::Arena const& arena = state.arena;
    bool const nearWall =
        std::abs(ahead.x) > arena.halfNorth - pilot.wallMargin || std::abs(ahead.y) > arena.halfEast - pilot.wallMargin;
    if (arena.walls && nearWall)
    {
        // Back towards the centre of the arena.
        goal.heading = HeadingOf(Seen(unit, Vec3{-unit.flight.position.x, -unit.flight.position.y, 0.0}));
        correction.turnedBack = true;
    }
    if (heightAhead < arena.floor + pilot.altitudeMargin)
    {
        goal.climbAngle = std::max(goal.climbAngle, pilot.recoveryClimb);
        correction.pulledUp = true;
    }
    else if (heightAhead > arena.ceiling - pilot.altitudeMargin)
    {
        goal.climbAngle = std::min(goal.climbAngle, -pilot.recoveryClimb);
    }
    return correction;
}

void ScriptedPilot::Decide(GameState const& state, Side side, TeamCommands& commands) noexcept
{
    // Order of the rules, each able to overrule the ones before it:
    //   1. the tactic gives a goal (strike, attack, hold a course, patrol);
    //   2. a missile in pursuit replaces it;
    //   3. a teammate too close changes its climb;
    //   4. the limits of the arena have the last word: a pilot lost at a wall fights no more.
    // Only then are the trigger, the bank limit and the controls worked out, from the final goal.
    Team const& team = state.TeamOf(side);
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        provoked_ = provoked_ || enemies.units[slot].events.fired || enemies.units[slot].events.launched;
    }
    // Time since the previous decision: a pilot asked less often (a reference copilot) holds
    // its aim for as long in seconds. A first decision, or one asked again on the same state,
    // counts one game decision step.
    double const elapsed = state.seconds - lastDecision_;
    double const step = lastDecision_ < 0.0 || elapsed <= 0.0 ? settings_->arena.timing.DecisionStep() : elapsed;
    lastDecision_ = state.seconds;
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit const& unit = team.units[slot];
        if (!unit.alive || unit.redType < 0)
        {
            continue;
        }
        RedType const& type = settings_->redTypes[static_cast<std::size_t>(unit.redType)];
        Memory& memory = memory_[slot];
        if (!memory.started)
        {
            RememberStart(unit, memory);
        }
        Intent intent{};
        Tactic const tactic = type.behaviour.tactic;
        Objective const& objective = state.objectives[TeamIndex(shared::world3d::Opponent(side))];
        bool const strikes = tactic == Tactic::Striker && objective.present && shared::world3d::Alive(objective.target);
        // A striker without an objective to strike is a fighter.
        bool const hunts = tactic == Tactic::Fighter || (tactic == Tactic::Striker && !strikes);
        int const target = hunts ? ChooseTarget(state, side, slot, type.behaviour) : -1;
        if (strikes)
        {
            intent = Strike(unit, objective.target, memory, type);
        }
        else if (target >= 0)
        {
            intent = Attack(state, side, slot, enemies.units[static_cast<std::size_t>(target)], memory, type);
        }
        else if (tactic == Tactic::Passive)
        {
            intent = HoldCourse(unit, memory, type.behaviour);
        }
        else
        {
            intent = FlyPatrol(state, side, slot, type.behaviour);
        }
        // Any pilot but a passive one breaks away from a missile that chases it, whatever it was doing.
        int const threat = tactic == Tactic::Passive ? NoMissileTarget : MissileThreat(state, side, slot);
        bool const evading = threat != NoMissileTarget;
        if (evading)
        {
            intent = Evade(unit, state.missiles[static_cast<std::size_t>(threat)], type.behaviour);
        }
        AvoidMates(team, slot, intent.goal);
        Correction const correction = KeepInside(state, unit, intent.goal);
        if (correction.turnedBack)
        {
            // A pilot that holds a course keeps the one that took it away from the wall.
            memory.course = intent.goal.heading;
        }
        if (strikes && correction.pulledUp)
        {
            // The dive ends at the pull-up: the pass is over, whatever is left to fire.
            memory.breakingAway = true;
            intent.aimed = false;
        }
        // Reactivity: the aim must hold for a while before the first shot leaves.
        memory.aimHeld = intent.aimed ? memory.aimHeld + step : 0.0;
        AircraftCommand& command = commands[slot];
        command = AircraftCommand{};
        // In a fight a red type may bank less than its aircraft allows, which makes a wide-turning,
        // easier opponent of the same aircraft; never to evade or to turn back from a wall.
        FlightLaws laws = type.loadout.aircraft.laws;
        if (target >= 0 && !evading && !correction.turnedBack && type.behaviour.attackBank > 0.0)
        {
            laws.maximumBank = std::min(laws.maximumBank, type.behaviour.attackBank);
        }
        command.goal = intent.goal;
        command.controls = FlyTowards(intent.goal, unit.flight, laws);
        command.fire = intent.aimed && memory.aimHeld >= type.behaviour.reaction;
        // A hunter launches at what it locks within the reference launch distance; a striker
        // only once it locks the objective.
        bool const locked = strikes ? LockTarget(state, side, slot, *settings_) == MissileObjectiveTarget : target >= 0;
        command.launch = locked && ReadyToLaunch(state, side, slot, *settings_);
    }
}

} // namespace ppo::examples::cloudbreak
