/**
 * @file Examples/Cloudbreak/Pilots/ScriptedPilot/scripted_pilot.cpp
 * @brief Tactics of the scripted pilots: hold a course, fly the patrol, attack.
 */
#include "scripted_pilot.hpp"

#include "combat_rules.hpp"
#include "math3d.hpp"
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
 * @brief Where to point a gun to hit a moving target: the offset to the target, moved by
 *        the relative velocity during the bullet's flight and raised by the bullet's fall.
 * @details The bullet leaves with the shooter's velocity plus the muzzle speed along the
 * nose, so only the relative velocity matters. The time of flight is refined once from the
 * straight-line guess; drag is left out, which a short range forgives.
 */
Vec3 AimOffset(Unit const& shooter, Unit const& target, double muzzleSpeed) noexcept
{
    Vec3 const offset = target.flight.position - shooter.flight.position;
    Vec3 const relativeVelocity = target.flight.velocity - shooter.flight.velocity;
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
    Team const& team = state.TeamOf(side);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit const& unit = team.units[slot];
        Memory& memory = memory_[slot];
        memory = Memory{};
        memory.course = unit.flight.attitude.heading;
        memory.cruiseAltitude = unit.flight.position.z;
        if (unit.redType < 0)
        {
            continue;
        }
        double const error = settings_->redTypes[static_cast<std::size_t>(unit.redType)].behaviour.aimError;
        memory.aimErrorRight = UniformDraw(random, -error, error);
        memory.aimErrorUp = UniformDraw(random, -error, error);
    }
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
    ScriptedPilotSettings const& pilot = settings_->arena.scriptedPilot;
    Team const& team = state.TeamOf(side);
    Unit const& unit = team.units[slot];
    FlightLaws const& laws = LoadoutOf(*settings_, unit).aircraft.laws;
    std::optional<Vec3> const place = WedgePlace(team, slot, settings_->arena.patrol);
    if (place)
    {
        // A wingman flies to a point ahead of its place, along its leader's course, and
        // catches up or waits with its speed.
        Unit const& leader = team.units[static_cast<std::size_t>(team.patrols[unit.patrol].leader)];
        Vec3 const course = Rotation(leader.flight.attitude).Forward();
        Vec3 const ahead = *place + course * pilot.formationLead - unit.flight.position;
        double const trailing = shared::math3d::Dot(*place - unit.flight.position, course);
        double const speed = leader.flight.airspeed
            + std::clamp(pilot.formationSpeedGain * trailing, -pilot.formationSpeedRange, pilot.formationSpeedRange);
        return {{HeadingOf(ahead), ClimbTowards(place->z, unit.flight, laws), speed}, false};
    }
    // A leader, or an aircraft without one, aims at its racetrack a little ahead of where it is.
    Racetrack const& track = team.patrols[unit.patrol].track;
    TrackProjection const projection = ProjectOnTrack(track, unit.flight.position);
    Vec3 const ahead = PointOnTrack(track, projection.arc + pilot.trackLead) - unit.flight.position;
    return {{HeadingOf(ahead), ClimbTowards(track.center.z, unit.flight, laws), behaviour.cruiseSpeed}, false};
}

ScriptedPilot::Intent ScriptedPilot::Attack(Unit const& unit, Unit const& target, Memory const& memory,
    RedType const& type) const noexcept
{
    shared::ballistics::GunSettings const& gun = type.loadout.weapon.gun;
    Vec3 const aim = AimOffset(unit, target, gun.muzzleSpeed);
    Intent intent{};
    intent.goal.heading = HeadingOf(aim) + memory.aimErrorRight;
    // The gun fires along the nose, which sits above the flight path by the angle of attack.
    double const noseAbovePath = unit.flight.angleOfAttack * std::cos(unit.flight.attitude.roll);
    intent.goal.climbAngle = ElevationOf(aim) + memory.aimErrorUp - noseAbovePath;
    intent.goal.airspeed = type.behaviour.cruiseSpeed;
    double const distance = Distance(unit.flight.position, target.flight.position);
    double const range = type.loadout.weapon.range->MaximumRange(unit.flight.airspeed, ElevationOf(aim),
        unit.flight.airDensity);
    Vec3 const nose = Rotation(unit.flight.attitude).Forward();
    intent.aimed = AngleBetween(nose, aim) <= type.behaviour.fireCone && distance >= gun.armingDistance
        && distance <= type.behaviour.fireRangeShare * range;
    return intent;
}

int ScriptedPilot::ChooseTarget(GameState const& state, Side side, Unit const& unit,
    ScriptedBehaviour const& behaviour) const noexcept
{
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    int nearest = -1;
    double nearestDistance = 0.0;
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        if (!enemies.units[slot].alive)
        {
            continue;
        }
        double const distance = Distance(unit.flight.position, enemies.units[slot].flight.position);
        if (nearest < 0 || distance < nearestDistance)
        {
            nearest = static_cast<int>(slot);
            nearestDistance = distance;
        }
    }
    if (nearest >= 0 && !provoked_ && nearestDistance > behaviour.pursuitRange)
    {
        return -1;
    }
    return nearest;
}

bool ScriptedPilot::KeepInside(GameState const& state, Unit const& unit, FlightGoal& goal) const noexcept
{
    bool turnedBack = false;
    ScriptedPilotSettings const& pilot = settings_->arena.scriptedPilot;
    Vec3 const ahead = unit.flight.position + unit.flight.velocity * pilot.lookahead;
    shared::world3d::Arena const& arena = state.arena;
    if (std::abs(ahead.x) > arena.halfNorth - pilot.wallMargin || std::abs(ahead.y) > arena.halfEast - pilot.wallMargin)
    {
        // Back towards the centre of the arena.
        goal.heading = HeadingOf(Vec3{-unit.flight.position.x, -unit.flight.position.y, 0.0});
        turnedBack = true;
    }
    if (ahead.z < arena.floor + pilot.altitudeMargin)
    {
        goal.climbAngle = std::max(goal.climbAngle, pilot.recoveryClimb);
    }
    else if (ahead.z > arena.ceiling - pilot.altitudeMargin)
    {
        goal.climbAngle = std::min(goal.climbAngle, -pilot.recoveryClimb);
    }
    return turnedBack;
}

void ScriptedPilot::Decide(GameState const& state, Side side, TeamCommands& commands) noexcept
{
    Team const& team = state.TeamOf(side);
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        provoked_ = provoked_ || enemies.units[slot].events.fired;
    }
    double const step = settings_->arena.timing.DecisionStep();
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit const& unit = team.units[slot];
        if (!unit.alive || unit.redType < 0)
        {
            continue;
        }
        RedType const& type = settings_->redTypes[static_cast<std::size_t>(unit.redType)];
        Memory& memory = memory_[slot];
        Intent intent{};
        int const target = type.behaviour.tactic == Tactic::Fighter ? ChooseTarget(state, side, unit, type.behaviour) : -1;
        if (target >= 0)
        {
            intent = Attack(unit, enemies.units[static_cast<std::size_t>(target)], memory, type);
        }
        else if (type.behaviour.tactic == Tactic::Passive)
        {
            intent = HoldCourse(unit, memory, type.behaviour);
        }
        else
        {
            intent = FlyPatrol(state, side, slot, type.behaviour);
        }
        if (KeepInside(state, unit, intent.goal))
        {
            // A pilot that holds a course keeps the one that took it away from the wall.
            memory.course = intent.goal.heading;
        }
        // Reactivity: the aim must hold for a while before the first shot leaves.
        memory.aimHeld = intent.aimed ? memory.aimHeld + step : 0.0;
        AircraftCommand& command = commands[slot];
        command = AircraftCommand{};
        command.controls = FlyTowards(intent.goal, unit.flight, type.loadout.aircraft.laws);
        command.fire = intent.aimed && memory.aimHeld >= type.behaviour.reaction;
    }
}

} // namespace ppo::examples::cloudbreak
