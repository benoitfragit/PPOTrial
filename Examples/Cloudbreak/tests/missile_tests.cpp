// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/missile_tests.cpp
 * @brief Regressions of the missiles' rules on states built by hand: what a launch locks, the
 *        one missile in flight per aircraft, a target that cannot escape, one that escapes by
 *        turning or by distance, a missile whose target is gone, the warning, the assisted
 *        launcher's stage key, and the break of a scripted pilot that a missile chases.
 *
 * Why it matters: a missile is the only weapon whose outcome comes several seconds after the
 * decision; the copilots learn from it only if locking, escape and warning behave as stated.
 */
#include "missile_rules.hpp"

#include "check.hpp"
#include "scripted_pilot.hpp"
#include "stage.hpp"
#include "test_state.hpp"

#include <cmath>
#include <random>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();
double const PhysicsStep = Settings->arena.timing.physicsStep;
MissileType const& Dart = Settings->blue.missile;
constexpr double Pi = ppo::shared::math3d::Pi;
constexpr double DegreesToRadians = ppo::shared::math3d::DegreesToRadians;

/** @brief Cruise speed of the jet in the game, in m/s. */
constexpr double JetSpeed = 350.0;
/** @brief Turn rate of a jet banked to its flight laws' largest bank (78 degrees) at its cruise speed, in rad/s. */
double const HardTurnRate = ppo::shared::math3d::StandardGravity * std::tan(1.36) / JetSpeed;

/**
 * @brief A Blue at the origin heading north with its missiles, and a Red `distance` metres
 *        away on its nose (`bearing` off it, in radians), heading `redHeading`.
 */
GameState Duel(double distance, double redHeading, double bearing = 0.0, double redSpeed = JetSpeed)
{
    GameState state = CombatState(*Settings, 1, 1);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue = FlyingUnit({0.0, 0.0, 3000.0}, 0.0);
    blue.missiles = Dart.rounds;
    Unit& red = state.TeamOf(Side::Red).units[0];
    red = FlyingUnit({distance * std::cos(bearing), distance * std::sin(bearing), 3000.0}, redHeading, redSpeed);
    return state;
}

/** @brief Moves the Red one physics step, turning at `turnRate` (rad/s, positive to the right). */
void FlyRed(GameState& state, double turnRate)
{
    Unit& red = state.TeamOf(Side::Red).units[0];
    double const heading = ppo::shared::math3d::WrapAngle(red.flight.attitude.heading + turnRate * PhysicsStep);
    double const speed = red.flight.airspeed;
    red.flight.attitude.heading = heading;
    red.flight.velocity = {speed * std::cos(heading), speed * std::sin(heading), 0.0};
    red.flight.position = red.flight.position + red.flight.velocity * PhysicsStep;
}

/**
 * @brief Flies the Red and the missiles until no missile is in flight (at most its lifetime).
 * @param breakTurn Turn rate of the Red once the missile is in flight, in rad/s.
 */
void FlyUntilMissilesEnd(GameState& state, double breakTurn)
{
    int const most = static_cast<int>(Dart.lifetime / PhysicsStep) + 2;
    for (int step = 0; step < most && MissilesInFlight(state) > 0; ++step)
    {
        FlyRed(state, breakTurn);
        AdvanceMissiles(state, *Settings, PhysicsStep);
    }
}

/** @brief The missile of the repository is the arcade one docs/cloudbreak/README.md describes. */
void LoadedMissile()
{
    Check(Dart.Carried() && Dart.rounds == 8, "the Blues carry eight missiles");
    // The lifetime is written to the hundredth of a second: within that rounding, it flies as far as it locks.
    Check(std::abs(Dart.speed * Dart.lifetime - Dart.lockRange) <= 0.5 * 0.01 * Dart.speed, "a missile flies as far as it locks: 18 km");
    Check(std::abs(Dart.speed - 700.0) < 1e-9 && std::abs(Dart.turnRate - 30.0 * DegreesToRadians) < 1e-12,
        "700 m/s, turning at most 30 degrees per second");
    Check(std::abs(Dart.hitRadius - 80.0) < 1e-9, "the missile proximity fuse reaches 80 metres");
    Check(std::abs(Dart.seekerCone - 45.0 * DegreesToRadians) < 1e-12 && std::abs(Dart.lockRange - 18000.0) < 1e-9,
        "a seeker cone of 45 degrees and a lock range of 18 km");
    Check(std::abs(Dart.launchCone - 44.0 * DegreesToRadians) < 1e-12,
        "the reference launcher keeps one degree of seeker margin");
    for (RedType const& type : Settings->redTypes)
    {
        MissileType const& red = type.loadout.missile;
        Check(red.Carried() && !type.loadout.weapon.Carried(), "every red type carries missiles and no gun");
        Check(red.speed < Dart.speed && red.turnRate < Dart.turnRate, "the red missile is a little weaker");
        Check(std::abs(red.hitRadius - 80.0) < 1e-9, "the red missile has the same proximity-fuse radius");
        Check(std::abs(red.launchCone - red.seekerCone) < 1e-12,
            "without a launch cone setting, the seeker cone remains the launch cone");
    }
    Check(!Settings->blue.weapon.Carried(), "the Blues carry no gun");
}

/** @brief A launch locks the living enemy nearest to the nose, within the cone and the range. */
void Locks()
{
    Check(LockTarget(Duel(8000.0, 0.0), Side::Blue, 0, *Settings) == 0, "an enemy on the nose is locked");
    Check(LockTarget(Duel(19000.0, 0.0), Side::Blue, 0, *Settings) == NoMissileTarget, "beyond the lock range: nothing");
    Check(LockTarget(Duel(5300.0, 0.0, 60.0 * DegreesToRadians), Side::Blue, 0, *Settings) == NoMissileTarget,
        "outside the seeker cone: nothing");
    GameState two = CombatState(*Settings, 1, 2);
    Unit& blue = two.TeamOf(Side::Blue).units[0];
    blue = FlyingUnit({0.0, 0.0, 3000.0}, 0.0);
    // The nearer one is farther off the nose: the nose chooses, not the distance.
    two.TeamOf(Side::Red).units[0] = FlyingUnit({2700.0, 1300.0, 3000.0}, Pi);
    two.TeamOf(Side::Red).units[1] = FlyingUnit({8000.0, 270.0, 3000.0}, Pi);
    Check(LockTarget(two, Side::Blue, 0, *Settings) == 1, "the enemy nearest to the nose is locked");
    two.TeamOf(Side::Red).units[1].alive = false;
    Check(LockTarget(two, Side::Blue, 0, *Settings) == 0, "a lost enemy is never locked");
}

/** @brief One missile in flight per aircraft, as many launches as missiles, nothing without a lock. */
void Launches()
{
    GameState state = Duel(8000.0, 0.0);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Check(MissileAvailable(state, Side::Blue, 0, *Settings), "with missiles and an enemy, the launch is the copilot's");
    Check(LaunchMissile(state, Side::Blue, 0, *Settings), "a launch with a lock leaves");
    Check(blue.missiles == Dart.rounds - 1 && blue.events.launched && MissilesInFlight(state) == 1, "one missile left the aircraft");
    Missile const& missile = state.missiles[0];
    Check(missile.locked && missile.side == Side::Blue && missile.slot == 0 && missile.target == 0, "it knows its launcher and its target");
    Check(std::abs(missile.velocity.x - Dart.speed) < 1e-9 && std::abs(missile.velocity.y) < 1e-9, "it leaves along the nose at its speed");
    Check(!MissileAvailable(state, Side::Blue, 0, *Settings), "one in flight: no other launch is offered");
    Check(!LaunchMissile(state, Side::Blue, 0, *Settings) && MissilesInFlight(state) == 1, "nor does one leave");
    GameState noLock = Duel(8000.0, 0.0, Pi);
    Check(!LaunchMissile(noLock, Side::Blue, 0, *Settings) && noLock.TeamOf(Side::Blue).units[0].missiles == Dart.rounds,
        "without a lock nothing leaves and nothing is spent");
    GameState empty = Duel(8000.0, 0.0);
    empty.TeamOf(Side::Blue).units[0].missiles = 0;
    Check(!MissileAvailable(empty, Side::Blue, 0, *Settings) && !LaunchMissile(empty, Side::Blue, 0, *Settings),
        "an aircraft without missiles left launches nothing");
    GameState assisted = Duel(8000.0, 0.0);
    assisted.assistedMissiles = true;
    Check(!MissileAvailable(assisted, Side::Blue, 0, *Settings), "an assisted launcher is not the copilot's");
    GameState alone = StateWithTeam(*Settings, Side::Blue, 1);
    alone.TeamOf(Side::Blue).units[0].missiles = Dart.rounds;
    Check(!MissileAvailable(alone, Side::Blue, 0, *Settings), "without enemies a launch does not matter");
    Check(!MissileAvailable(Duel(8000.0, 0.0, Pi), Side::Blue, 0, *Settings), "an enemy out of the seeker cone: nothing to decide");
}

/** @brief The reference rule waits for both the launch distance and a clean launch angle. */
void ReferenceRule()
{
    double const launch = Settings->blue.missile.launchDistance;
    Check(ReadyToLaunch(Duel(launch - 100.0, 0.0), Side::Blue, 0, *Settings), "a lock within the launch distance: launch");
    Check(!ReadyToLaunch(Duel(launch + 100.0, 0.0), Side::Blue, 0, *Settings), "farther: wait");
    double const outsideLaunchCone = 44.5 * DegreesToRadians;
    GameState const oblique = Duel(launch - 100.0, 0.0, outsideLaunchCone);
    Check(LockTarget(oblique, Side::Blue, 0, *Settings) == 0, "the target remains locked inside the seeker cone");
    Check(!ReadyToLaunch(oblique, Side::Blue, 0, *Settings),
        "a lock outside the narrower launch cone waits for cleaner geometry");
}

/** @brief From behind and near, the target cannot escape, even turning hard; the hit destroys it. */
void NoEscape()
{
    for (double const turn : {0.0, HardTurnRate, -HardTurnRate})
    {
        GameState state = Duel(3200.0, 0.0);
        Check(LaunchMissile(state, Side::Blue, 0, *Settings), "launched from the six o'clock");
        FlyUntilMissilesEnd(state, turn);
        Unit const& red = state.TeamOf(Side::Red).units[0];
        Unit const& blue = state.TeamOf(Side::Blue).units[0];
        Check(!red.alive && red.loss == LossCause::Shot && red.hitPoints == 0, "the target is destroyed by the hit");
        Check(blue.events.hitsDealt == 1 && blue.events.missileHits == 1 && red.events.hitsTaken == 1,
            "one hit for the launcher and the target");
        Check(state.TeamOf(Side::Red).lossesThisStep == 1 && MissilesInFlight(state) == 0, "the missile is gone with its target");
    }
}

/** @brief The missile's 80 m proximity fuse hits beyond the aircraft's physical 40 m radius. */
void ProximityFuse()
{
    GameState state = Duel(2700.0, 0.0);
    Unit const& target = state.TeamOf(Side::Red).units[0];
    Check(Settings->blue.aircraft.hitRadius < Dart.hitRadius,
        "the regression geometry is outside the aircraft but inside the fuse");
    Missile& missile = state.missiles[0];
    missile.active = true;
    missile.locked = true;
    missile.side = Side::Blue;
    missile.slot = 0;
    missile.target = 0;
    // At 120 Hz the 700 m/s missile travels 5.83 m: this segment enters the 80 m
    // fuse while staying more than 40 m from the aircraft centre.
    missile.position = target.flight.position + Vec3{-66.0, -47.0, 0.0};
    missile.velocity = Vec3{Dart.speed, 0.0, 0.0};
    AdvanceMissiles(state, *Settings, PhysicsStep);
    Check(!state.TeamOf(Side::Red).units[0].alive && state.TeamOf(Side::Blue).units[0].events.missileHits == 1,
        "a pass within 80 metres triggers the missile and destroys its target");
}

/** @brief Crossing the missile's path at 90 degrees and turning hard away, the target escapes. */
void EscapeByTurning()
{
    GameState state = Duel(5600.0, 0.5 * Pi);
    Check(LaunchMissile(state, Side::Blue, 0, *Settings), "launched at a crossing target");
    FlyUntilMissilesEnd(state, HardTurnRate);
    Check(state.TeamOf(Side::Red).units[0].alive && MissilesInFlight(state) == 0, "the target turned out of reach and the missile ended");
}

/** @brief Fleeing far ahead, the target outlasts the missile: it is gone at the end of its lifetime. */
void EscapeByDistance()
{
    GameState state = Duel(14000.0, 0.0);
    Check(LaunchMissile(state, Side::Blue, 0, *Settings), "launched at a fleeing target");
    int steps = 0;
    while (MissilesInFlight(state) > 0 && steps < 10000)
    {
        FlyRed(state, 0.0);
        AdvanceMissiles(state, *Settings, PhysicsStep);
        ++steps;
    }
    Check(state.TeamOf(Side::Red).units[0].alive, "the target outlasted the missile");
    Check(std::abs(static_cast<double>(steps) * PhysicsStep - Dart.lifetime) < 2.0 * PhysicsStep, "the missile ended at its lifetime");
}

/** @brief Only a scripted striker prefers the ground when both kinds of targets are available. */
void ObjectiveLockPriority()
{
    GameState state = Duel(5000.0, Pi);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.missiles = 1;
    Objective& objective = state.objectives[TeamIndex(Side::Blue)];
    objective = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    objective.target.position = {0.0, 0.0, 0.0};
    // Both targets are in reach. The aircraft is straight ahead of the level striker.
    red.redType = RedTypeIndex(*Settings, "striker");
    Check(LockTarget(state, Side::Red, 0, *Settings) == MissileObjectiveTarget,
        "a striker prefers the objective even with an aircraft on the nose");
    GameState strike = state;
    Check(ReadyToLaunch(strike, Side::Red, 0, *Settings) && LaunchMissile(strike, Side::Red, 0, *Settings)
            && strike.missiles[0].target == MissileObjectiveTarget, "a striker launches at the objective");
    objective.target.position.x = -15000.0;
    Check(LockTarget(state, Side::Red, 0, *Settings) == 0, "a striker cannot lock an objective beyond range");
    objective.target.position.x = 6000.0;
    Check(LockTarget(state, Side::Red, 0, *Settings) == 0, "a striker cannot lock an objective behind it");

    // Now the objective is on the nose and the aircraft is off-axis, still in the cone.
    objective.target.position.x = 0.0;
    red.flight.attitude.pitch = ppo::shared::math3d::ElevationOf(objective.target.position - red.flight.position);
    for (int const type : {-1, RedTypeIndex(*Settings, "fighter"), RedTypeIndex(*Settings, "escort")})
    {
        red.redType = type;
        GameState hunt = state;
        Check(LockTarget(hunt, Side::Red, 0, *Settings) == 0 && ReadyToLaunch(hunt, Side::Red, 0, *Settings)
                && LaunchMissile(hunt, Side::Red, 0, *Settings) && hunt.missiles[0].target == 0,
            "self-play and scripted hunters retain the aircraft lock through launch");
    }
    blue.flight.position.x = 8000.0;
    Check(LockTarget(state, Side::Red, 0, *Settings) == MissileObjectiveTarget,
        "a hunter can lock the objective when the aircraft leaves the cone");
    objective.target.hitPoints = 0;
    Check(LockTarget(state, Side::Red, 0, *Settings) == NoMissileTarget, "no fallback to a destroyed objective");
}

/** @brief Without an aircraft lock the enemy objective can be destroyed by a single missile. */
void ObjectiveTarget()
{
    GameState state = Duel(8000.0, 0.0, Pi);
    state.objectives[TeamIndex(Side::Red)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Red)};
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Vec3 const objective = state.objectives[TeamIndex(Side::Red)].target.position;
    // The Blue 2100 m short of the objective, horizontally, in a shallow dive towards it.
    Vec3 const horizontal = ppo::shared::math3d::Normalized(Vec3{objective.x, objective.y, 0.0});
    blue.flight.position = objective - horizontal * 2100.0 + Vec3{0.0, 0.0, 1000.0};
    Vec3 const line = objective - blue.flight.position;
    blue.flight.attitude = {0.0, ppo::shared::math3d::ElevationOf(line), ppo::shared::math3d::HeadingOf(line)};
    blue.flight.velocity = ppo::shared::math3d::Normalized(line) * 200.0;
    Check(LockTarget(state, Side::Blue, 0, *Settings) == MissileObjectiveTarget, "the enemy objective on the nose is locked");
    Check(MissileAvailable(state, Side::Blue, 0, *Settings) && ReadyToLaunch(state, Side::Blue, 0, *Settings),
        "a launch at it is offered, and the reference launches within its distance");
    GameState own = state;
    own.objectives[TeamIndex(Side::Red)].present = false;
    own.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, own.arena, Side::Blue)};
    Check(LockTarget(own, Side::Blue, 0, *Settings) != MissileObjectiveTarget, "a camp never locks its own objective");
    Check(LaunchMissile(state, Side::Blue, 0, *Settings) && state.missiles[0].target == MissileObjectiveTarget, "the missile leaves at it");
    int const most = static_cast<int>(Dart.lifetime / PhysicsStep) + 2;
    for (int step = 0; step < most && MissilesInFlight(state) > 0; ++step)
    {
        AdvanceMissiles(state, *Settings, PhysicsStep);
    }
    Objective const& struck = state.objectives[TeamIndex(Side::Red)];
    Check(!ppo::shared::world3d::Alive(struck.target) && state.TeamOf(Side::Blue).units[0].events.objectiveHits == 1,
        "one missile destroys the objective, one hit on it for the launcher");
    Check(state.TeamOf(Side::Blue).units[0].events.hitsDealt == 0 && state.TeamOf(Side::Red).units[0].alive,
        "no aircraft is hit");
}

/** @brief A missile whose target is out of the game is gone at once; the warning and the chase are told. */
void TargetGoneAndWarning()
{
    GameState state = Duel(8000.0, 0.0);
    Check(LaunchMissile(state, Side::Blue, 0, *Settings), "launched");
    Check(MissileThreat(state, Side::Red, 0) == 0 && MissileThreat(state, Side::Blue, 0) == NoMissileTarget,
        "the target is warned, the launcher is not");
    Check(MissileChasing(state, Side::Blue, 0) && !MissileChasing(state, Side::Red, 0), "the team knows its missile chases the enemy");
    state.TeamOf(Side::Red).units[0].alive = false;
    AdvanceMissiles(state, *Settings, PhysicsStep);
    Check(MissilesInFlight(state) == 0, "with its target gone, the missile is gone");
}

/** @brief The assisted launcher is a key of a combat stage, written back by StagePayload. */
void AssistedStage()
{
    StageSettings const stage = ParseStage("assisted",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"missile_assist":true,"arena_km":70,"max_seconds":300})");
    Check(stage.missileAssist && ParseStage("again", StagePayload(stage)).missileAssist, "the key is read and written back");
    ppo::shared::testing::RejectsNaming(
        [] { (void)ParseStage("alone", R"({"blue":1,"mission":"patrol","missile_assist":true,"arena_km":70,"max_seconds":300})"); },
        "missile_assist: an assisted launcher needs at least one Red", "an assisted launcher without Reds is refused");
}

/** @brief A scripted pilot that a missile chases turns square to its line of sight; a passive one does not. */
void ScriptedBreak()
{
    for (bool const passive : {false, true})
    {
        GameState state = Duel(8000.0, 0.0);
        Unit& red = state.TeamOf(Side::Red).units[0];
        red.redType = RedTypeIndex(*Settings, passive ? "drone" : "sentinel");
        Check(red.redType >= 0, "the repository has the red type");
        Check(LaunchMissile(state, Side::Blue, 0, *Settings), "launched from behind");
        ScriptedPilot pilot(Settings);
        std::mt19937 random(7);
        pilot.Reset(state, Side::Red, random);
        TeamCommands commands{};
        pilot.Decide(state, Side::Red, commands);
        double const offLine = std::abs(ppo::shared::math3d::WrapAngle(commands[0].goal.heading));
        if (passive)
        {
            Check(offLine < 0.1, "a passive drone holds its course");
        }
        else
        {
            Check(std::abs(offLine - 0.5 * Pi) < 1e-9, "the pilot breaks square to the missile's line of sight");
        }
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Cloudbreak missiles", [] {
        LoadedMissile();
        Locks();
        Launches();
        ReferenceRule();
        NoEscape();
        ProximityFuse();
        EscapeByTurning();
        EscapeByDistance();
        ObjectiveLockPriority();
        ObjectiveTarget();
        TargetGoneAndWarning();
        AssistedStage();
        ScriptedBreak();
    });
}
