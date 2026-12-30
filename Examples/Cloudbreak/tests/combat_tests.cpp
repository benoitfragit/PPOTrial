// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/combat_tests.cpp
 * @brief Regressions of the guns' rules on states built by hand: the rate of fire the
 *        simulation imposes, bullets that hit, miss and end, friendly fire, a shot-down
 *        aircraft, the reach of a gun, and the outcomes of a combat.
 *
 * Why it matters: the gun rules decide every hit, loss and outcome the rewards are paid on.
 */
#include "combat_rules.hpp"

#include "check.hpp"
#include "rules.hpp"
#include "test_state.hpp"

#include <cmath>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

/**
 * @brief The armed project of the engine's tests, its aircraft with the 15 m hit sphere the
 *        gun's geometry below was written for.
 */
std::shared_ptr<GameSettings const> GunSettings()
{
    TemporaryProject const project;
    ArmProject(project);
    project.Edit("config/aircraft/jet.json", [](nlohmann::json& aircraft) { aircraft["hit_radius_m"] = 15; });
    return std::make_shared<GameSettings const>(LoadGameSettings(project.Path()));
}

std::shared_ptr<GameSettings const> const Settings = GunSettings();
double const DecisionStep = Settings->arena.timing.DecisionStep();
double const PhysicsStep = Settings->arena.timing.physicsStep;

/** @brief One Blue at `shooter` heading north, and one Red `ahead` metres north of it, `aside` metres east. */
GameState Duel(double ahead, double aside = 0.0)
{
    GameState state = CombatState(*Settings, 1, 1);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue.flight.position = {0.0, 0.0, 1500.0};
    blue.flight.attitude = {0.0, 0.0, 0.0};
    blue.flight.velocity = {100.0, 0.0, 0.0};
    blue.flight.airspeed = 100.0;
    // The gun of the engine's tests is checked at the speeds its range table was made for.
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.flight.position = {ahead, aside, 1500.0};
    red.flight.velocity = {-100.0, 0.0, 0.0};
    red.flight.airspeed = 100.0;
    return state;
}

/** @brief Advances the bullets until none is in flight, for at most the weapon's lifetime. @return Physics steps played. */
int FlyBullets(GameState& state)
{
    int steps = 0;
    int const most = static_cast<int>(Settings->blue.weapon.gun.lifetime / PhysicsStep) + 2;
    while (BulletsInFlight(state) > 0 && steps < most)
    {
        AdvanceBullets(state, *Settings, PhysicsStep);
        ++steps;
    }
    return steps;
}

/** @brief The simulation, not the pilot, bounds the rate of fire: one shot every other decision step, then none. */
void RateOfFire()
{
    GameState state = Duel(5000.0);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    int const rounds = Settings->blue.weapon.gun.rounds;
    Check(blue.gun.rounds == rounds, "a full gun at the start");
    blue.events = UnitStepEvents{};
    OperateGun(state, Side::Blue, 0, false, *Settings, DecisionStep);
    Check(!blue.events.fired && BulletsInFlight(state) == 0, "no request, no shot");
    int shots = 0;
    for (int step = 0; step < 10; ++step)
    {
        blue.events = UnitStepEvents{};
        OperateGun(state, Side::Blue, 0, true, *Settings, DecisionStep);
        shots += blue.events.fired ? 1 : 0;
        Check(blue.events.fired == (step % 2 == 0), "a request fires every other decision step (0.2 s)");
    }
    Check(shots == 5 && blue.gun.rounds == rounds - 5 && BulletsInFlight(state) == 5, "five rounds left the gun in a second");
    Tracer const& tracer = state.tracers[0];
    Check(tracer.active && tracer.side == Side::Blue && tracer.slot == 0, "a bullet knows who fired it");
    Check(Near(tracer.bullet.velocity.x, 100.0 + Settings->blue.weapon.gun.muzzleSpeed, 1e-9)
            && Near(tracer.bullet.velocity.y, 0.0, 1e-9),
        "it leaves along the nose with the aircraft's velocity plus the muzzle speed");
    // Asking until the gun is empty, the bullets in flight ending as they age.
    for (int step = 0; step < 4 * rounds; ++step)
    {
        for (int substep = 0; substep < Settings->arena.timing.substeps; ++substep)
        {
            AdvanceBullets(state, *Settings, PhysicsStep);
        }
        blue.events = UnitStepEvents{};
        OperateGun(state, Side::Blue, 0, true, *Settings, DecisionStep);
        shots += blue.events.fired ? 1 : 0;
    }
    Check(shots == rounds && blue.gun.rounds == 0, "every round leaves once, then requests are ignored");
    Check(BulletsInFlight(state) <= BulletsPerAircraft, "one aircraft never has more bullets in flight than its share");
}

/** @brief The firing solution an assisted gun fires on: an enemy in reach whose sphere the line of fire meets. */
void FiringSolution()
{
    // A Red 400 m ahead, flying the same way at the same speed: the nose is on it.
    GameState tail = Duel(400.0);
    tail.TeamOf(Side::Red).units[0].flight.velocity = {100.0, 0.0, 0.0};
    tail.TeamOf(Side::Red).units[0].flight.attitude = {0.0, 0.0, 0.0};
    Check(HasFiringSolution(tail, Side::Blue, 0, *Settings), "an enemy in reach on the line of fire is a firing solution");
    Check(!HasFiringSolution(tail, Side::Red, 0, *Settings), "the enemy, nose away, has none");
    // A shot fired on the solution hits.
    OperateGun(tail, Side::Blue, 0, true, *Settings, DecisionStep);
    FlyBullets(tail);
    Check(tail.TeamOf(Side::Red).units[0].hitPoints == 2, "a shot fired on a firing solution hits");
    GameState aside = Duel(400.0, 60.0);
    aside.TeamOf(Side::Red).units[0].flight.velocity = {100.0, 0.0, 0.0};
    Check(!HasFiringSolution(aside, Side::Blue, 0, *Settings), "an enemy beside the line of fire by more than its radius is none");
    GameState far = Duel(5000.0);
    far.TeamOf(Side::Red).units[0].flight.velocity = {100.0, 0.0, 0.0};
    Check(!HasFiringSolution(far, Side::Blue, 0, *Settings), "an enemy beyond the gun's range is none");
    GameState close = Duel(0.5 * Settings->blue.weapon.gun.armingDistance);
    close.TeamOf(Side::Red).units[0].flight.velocity = {100.0, 0.0, 0.0};
    Check(!HasFiringSolution(close, Side::Blue, 0, *Settings), "an enemy under the arming distance is none");
    GameState behind = Duel(-400.0);
    Check(!HasFiringSolution(behind, Side::Blue, 0, *Settings), "an enemy behind is none");
    // An enemy crossing the line of fire: the solution leads it.
    GameState crossing = Duel(400.0);
    crossing.TeamOf(Side::Red).units[0].flight.velocity = {100.0, 100.0, 0.0};
    Check(!HasFiringSolution(crossing, Side::Blue, 0, *Settings), "the nose on a crossing enemy is behind it: no solution");
    // Ahead of the nose by what it flies while the bullet, slowed by drag, reaches it: a solution.
    // (The bullets fly here without the aircraft: the hit on a moving enemy is in the game tests.)
    double const straight = 400.0 / Settings->blue.weapon.gun.muzzleSpeed;
    double lead = -1.0;
    for (double y = -100.0 * straight; y >= -100.0 * 2.0 * straight && lead < 0.0; y -= 1.0)
    {
        crossing.TeamOf(Side::Red).units[0].flight.position.y = y;
        lead = HasFiringSolution(crossing, Side::Blue, 0, *Settings) ? -y : -1.0;
    }
    Check(lead > 100.0 * straight, "the nose ahead of it by its flight during the bullet's, slowed by drag, is one");
    GameState lost = Duel(400.0);
    LoseUnit(lost.TeamOf(Side::Red), 0, LossCause::Shot);
    Check(!HasFiringSolution(lost, Side::Blue, 0, *Settings), "a lost enemy is no target");
    // Aim assist: 60 m beside at 400 m is 8.5 degrees off the nose.
    double const degree = ppo::shared::math3d::DegreesToRadians;
    ppo::shared::math3d::Vec3 line{};
    Check(!AssistedFiringLine(aside, Side::Blue, 0, *Settings, 0.0, line), "without an aim assist the gun fires on the nose only");
    Check(!AssistedFiringLine(aside, Side::Blue, 0, *Settings, 5.0 * degree, line), "an enemy outside the cone is not led");
    Check(AssistedFiringLine(aside, Side::Blue, 0, *Settings, 10.0 * degree, line) && Near(ppo::shared::math3d::Norm(line), 1.0)
            && std::abs(line.y) > 0.1,
        "an enemy inside the cone is led: the line leaves the nose towards it");
    OperateGun(aside, Side::Blue, 0, true, *Settings, DecisionStep, &line);
    FlyBullets(aside);
    Check(aside.TeamOf(Side::Red).units[0].hitPoints == 2, "a shot fired along the assisted line hits");
    Check(AssistedFiringLine(tail, Side::Blue, 0, *Settings, 10.0 * degree, line) && Near(line.x, 1.0),
        "on a firing solution the assisted line is the nose");
    Check(!AssistedFiringLine(far, Side::Blue, 0, *Settings, 10.0 * degree, line)
            && !AssistedFiringLine(behind, Side::Blue, 0, *Settings, 10.0 * degree, line),
        "the aim assist does not reach beyond the gun's range nor behind");
}

/** @brief A bullet hits what is on its path once armed; a hit takes one hit point and is recorded on both sides. */
void HitsAndMisses()
{
    GameState state = Duel(400.0);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Unit& red = state.TeamOf(Side::Red).units[0];
    OperateGun(state, Side::Blue, 0, true, *Settings, DecisionStep);
    int const steps = FlyBullets(state);
    Check(red.hitPoints == 2 && red.alive, "a hit takes one hit point");
    Check(red.events.hitsTaken == 1 && blue.events.hitsDealt == 1 && blue.events.friendlyHits == 0,
        "the hit is recorded for the target and for the shooter");
    Check(blue.hitPoints == 3 && blue.events.hitsTaken == 0, "a bullet never hits the aircraft that fired it");
    // 400 m at about 500 m/s: under a second, far from the bullet's whole life.
    Check(steps > 60 && steps < 120 && BulletsInFlight(state) == 0, "the bullet ends on its target");

    GameState missed = Duel(400.0, 60.0);
    OperateGun(missed, Side::Blue, 0, true, *Settings, DecisionStep);
    FlyBullets(missed);
    Check(missed.TeamOf(Side::Red).units[0].hitPoints == 3 && BulletsInFlight(missed) == 0,
        "a bullet that passes beside the sphere misses and ends when it no longer harms");
    // The shot is graded when it leaves, on where the round will pass: 2^(-miss / radius).
    double const radius = Settings->arena.nearMissRadius;
    double const onTarget = blue.events.shotQuality;
    Check(onTarget > 0.95 && onTarget <= 1.0, "a round that will hit is worth about 1");
    // The bullet falls a few metres on its way: the miss is a little over 60 m.
    double const sixty = missed.TeamOf(Side::Blue).units[0].events.shotQuality;
    Check(sixty < std::exp2(-60.0 / radius) + 1e-9 && sixty > std::exp2(-70.0 / radius),
        "a round that will pass 60 m away is graded on its miss");
    Check(missed.TeamOf(Side::Red).units[0].events.shotQuality == 0.0, "to its shooter only");
    GameState wide = Duel(400.0, radius);
    OperateGun(wide, Side::Blue, 0, true, *Settings, DecisionStep);
    double const half = wide.TeamOf(Side::Blue).units[0].events.shotQuality;
    Check(half < 0.5 + 1e-9 && half > 0.45, "a miss of one radius: one half");
    GameState wider = Duel(400.0, 3.0 * radius);
    OperateGun(wider, Side::Blue, 0, true, *Settings, DecisionStep);
    double const eighth = wider.TeamOf(Side::Blue).units[0].events.shotQuality;
    Check(eighth > 0.0 && eighth < half && eighth < 0.13, "wider still pays a little: the grade keeps a direction");
    GameState idle = Duel(400.0, 60.0);
    OperateGun(idle, Side::Blue, 0, false, *Settings, DecisionStep);
    Check(idle.TeamOf(Side::Blue).units[0].events.shotQuality == 0.0, "no shot, no grade");

    // Under the arming distance the bullet cannot harm yet: it goes through.
    GameState close = Duel(0.6 * Settings->blue.weapon.gun.armingDistance - Settings->blue.aircraft.hitRadius);
    OperateGun(close, Side::Blue, 0, true, *Settings, DecisionStep);
    FlyBullets(close);
    Check(close.TeamOf(Side::Red).units[0].hitPoints == 3, "no hit before the arming distance");

    // Out of reach: the bullet is spent before it gets there.
    GameState far = Duel(3000.0);
    OperateGun(far, Side::Blue, 0, true, *Settings, DecisionStep);
    FlyBullets(far);
    Check(far.TeamOf(Side::Red).units[0].hitPoints == 3 && BulletsInFlight(far) == 0, "a target out of reach is not hit");
}

/** @brief Three hits shoot an aircraft down; the next bullets fly through where it was. */
void ShotDown()
{
    GameState state = Duel(400.0);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Team& reds = state.TeamOf(Side::Red);
    for (int shot = 0; shot < 4; ++shot)
    {
        blue.events = UnitStepEvents{};
        reds.lossesThisStep = 0;
        reds.units[0].events = UnitStepEvents{};
        blue.gun.sinceShot = Settings->blue.weapon.gun.shotInterval;
        OperateGun(state, Side::Blue, 0, true, *Settings, DecisionStep);
        FlyBullets(state);
        if (shot == 2)
        {
            Check(!reds.units[0].alive && reds.units[0].loss == LossCause::Shot && reds.units[0].hitPoints == 0,
                "the third hit shoots the aircraft down");
            Check(reds.units[0].events.lost && reds.lossesThisStep == 1, "the loss is an event of the step");
        }
    }
    Check(blue.events.hitsDealt == 0 && reds.units[0].events.hitsTaken == 0, "a lost aircraft is no longer hit");
    DecideOutcome(state, Settings->arena.patrol);
    Check(state.outcome == Outcome::Victory, "every Red out of the game is a victory in a combat");
}

/** @brief Friendly fire is real: a teammate on the path is hit, and the shooter knows it. */
void FriendlyFire()
{
    GameState state = CombatState(*Settings, 2, 1);
    Team& blues = state.TeamOf(Side::Blue);
    blues.units[0].flight.position = {0.0, 0.0, 1500.0};
    blues.units[0].flight.attitude = {0.0, 0.0, 0.0};
    blues.units[0].flight.velocity = {100.0, 0.0, 0.0};
    blues.units[1].flight.position = {300.0, 0.0, 1500.0};
    state.TeamOf(Side::Red).units[0].flight.position = {600.0, 0.0, 1500.0};
    OperateGun(state, Side::Blue, 0, true, *Settings, DecisionStep);
    FlyBullets(state);
    Check(blues.units[1].hitPoints == 2 && blues.units[1].events.hitsTaken == 1, "the teammate on the path is hit");
    Check(blues.units[0].events.friendlyHits == 1 && blues.units[0].events.hitsDealt == 0,
        "a hit on a teammate is a friendly hit, not a hit dealt");
    Check(state.TeamOf(Side::Red).units[0].hitPoints == 3, "the bullet stops on the first aircraft it meets");
}

/** @brief A gun's reach: 0 at the arming distance, 1 at the lethal range; thinner air and more speed reach farther. */
void Reach()
{
    GameState state = Duel(1000.0);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Weapon const& weapon = Settings->blue.weapon;
    Check(Near(GunReach(*Settings, blue, {weapon.gun.armingDistance, 0.0, 1500.0}), 0.0, 1e-9), "0 at the arming distance");
    double const range = weapon.range->MaximumRange(blue.flight.airspeed, 0.0, blue.flight.airDensity);
    Check(Near(GunReach(*Settings, blue, {range, 0.0, 1500.0}), 1.0, 1e-9), "1 at the lethal range");
    double const reach = GunReach(*Settings, blue, {1000.0, 0.0, 1500.0});
    Unit higher = blue;
    higher.flight.airDensity = 0.8;
    Unit faster = blue;
    faster.flight.airspeed = 140.0;
    Check(GunReach(*Settings, higher, {1000.0, 0.0, 1500.0}) < reach && GunReach(*Settings, faster, {1000.0, 0.0, 1500.0}) < reach,
        "the same target is deeper in the reach of a higher or faster shooter");
    Check(GunReach(*Settings, blue, {700.0, 0.0, 800.0}) < GunReach(*Settings, blue, {700.0, 0.0, 2200.0}),
        "at the same distance, a target below is deeper in the reach than a target above");
}

void CombatOutcomes()
{
    GameState state = CombatState(*Settings, 2, 2);
    DecideOutcome(state, Settings->arena.patrol);
    Check(state.outcome == Outcome::Running, "a combat goes on while both teams fly");
    GameState oneLeft = state;
    LoseUnit(oneLeft.TeamOf(Side::Red), 0, LossCause::Shot);
    DecideOutcome(oneLeft, Settings->arena.patrol);
    Check(oneLeft.outcome == Outcome::Running, "one Red left: no victory yet");
    GameState defeat = state;
    LoseUnit(defeat.TeamOf(Side::Blue), 0, LossCause::Shot);
    LoseUnit(defeat.TeamOf(Side::Blue), 1, LossCause::Collision);
    DecideOutcome(defeat, Settings->arena.patrol);
    Check(defeat.outcome == Outcome::Defeat, "every Blue lost is a defeat");
    LoseUnit(defeat.TeamOf(Side::Red), 0, LossCause::Shot);
    LoseUnit(defeat.TeamOf(Side::Red), 1, LossCause::Shot);
    DecideOutcome(defeat, Settings->arena.patrol);
    Check(defeat.outcome == Outcome::Defeat, "both teams out at once is a defeat");
    GameState late = state;
    late.seconds = late.limitSeconds;
    DecideOutcome(late, Settings->arena.patrol);
    Check(late.outcome == Outcome::TimeLimit, "the time limit is a draw");
    // In a patrol stage, Reds out of the game are not a victory: the mission is the laps.
    GameState patrol = state;
    patrol.mission = Mission::Patrol;
    LoseUnit(patrol.TeamOf(Side::Red), 0, LossCause::Shot);
    LoseUnit(patrol.TeamOf(Side::Red), 1, LossCause::Shot);
    DecideOutcome(patrol, Settings->arena.patrol);
    Check(patrol.outcome == Outcome::Running, "a patrol mission is not won by the guns");
}

/** @brief A ground objective is destroyed by gunfire only, whoever fires; its destruction is its camp's defeat. */
void ObjectiveUnderFire()
{
    GameState state = CombatState(*Settings, 1, 1);
    state.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    ppo::shared::world3d::GroundObjective const& objective = state.objectives[TeamIndex(Side::Blue)].target;
    Check(objective.hitPoints == Settings->arena.objective.hitPoints && objective.position.z == 0.0
            && objective.position.x < 0.0,
        "the blue objective stands on the ground in the Blues' half, with all its hit points");
    // A Red flying level, low, straight at the objective from 600 m.
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.flight.position = {objective.position.x - 600.0, objective.position.y, 80.0};
    red.flight.attitude = {0.0, 0.0, 0.0};
    red.flight.velocity = {100.0, 0.0, 0.0};
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue.flight.position = {objective.position.x + 600.0, objective.position.y, 80.0};
    blue.flight.attitude = {0.0, 0.0, ppo::shared::math3d::Pi};
    blue.flight.velocity = {-100.0, 0.0, 0.0};
    OperateGun(state, Side::Red, 0, true, *Settings, DecisionStep);
    FlyBullets(state);
    Check(objective.hitPoints == Settings->arena.objective.hitPoints - 1 && red.events.objectiveHits == 1,
        "a Red's bullet takes a hit point from the blue objective, and the Red knows it");
    OperateGun(state, Side::Blue, 0, true, *Settings, DecisionStep);
    FlyBullets(state);
    Check(objective.hitPoints == Settings->arena.objective.hitPoints - 2 && blue.events.objectiveHits == 0
            && blue.events.friendlyHits == 0,
        "a Blue's bullet harms its own objective too, without being a strike");
    DecideOutcome(state, Settings->arena.patrol);
    Check(state.outcome == Outcome::Running, "a damaged objective still stands");
    while (ppo::shared::world3d::Alive(objective))
    {
        red.gun.sinceShot = Settings->blue.weapon.gun.shotInterval;
        OperateGun(state, Side::Red, 0, true, *Settings, DecisionStep);
        FlyBullets(state);
    }
    DecideOutcome(state, Settings->arena.patrol);
    Check(objective.hitPoints == 0 && state.outcome == Outcome::Defeat, "the blue objective destroyed is the Blues' defeat");
    int const strikes = red.events.objectiveHits;
    red.gun.sinceShot = Settings->blue.weapon.gun.shotInterval;
    OperateGun(state, Side::Red, 0, true, *Settings, DecisionStep);
    FlyBullets(state);
    Check(red.events.objectiveHits == strikes && objective.hitPoints == 0, "a destroyed objective is no longer hit");
    // The Reds' objective, when a game has one, is the Blues' way to win.
    GameState mirrored = CombatState(*Settings, 1, 1);
    mirrored.objectives[TeamIndex(Side::Red)] = {true, MakeObjective(Settings->arena.objective, mirrored.arena, Side::Red)};
    Check(Near(mirrored.objectives[TeamIndex(Side::Red)].target.position.x, -objective.position.x, 1e-9),
        "the red objective is the blue one turned by half a turn");
    mirrored.objectives[TeamIndex(Side::Red)].target.hitPoints = 0;
    DecideOutcome(mirrored, Settings->arena.patrol);
    Check(mirrored.outcome == Outcome::Victory, "the red objective destroyed is the Blues' victory");
}

/** @brief A hostile zone wears down the aircraft of the camp it is hostile to, and only them. */
void HostileZones()
{
    GameState state = CombatState(*Settings, 1, 1);
    state.zones[0] = MakeHostileZone(Settings->arena.hostileZones, state.arena, 0);
    state.zoneCount = 1;
    double const interval = Settings->arena.hostileZones.damageInterval;
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Unit& red = state.TeamOf(Side::Red).units[0];
    blue.flight.position = {state.zones[0].north, state.zones[0].east + 200.0, 1500.0};
    red.flight.position = {state.zones[0].north, state.zones[0].east - 200.0, 1500.0};
    Check(InHostileZone(state, Side::Blue, blue.flight.position) && !InHostileZone(state, Side::Red, red.flight.position),
        "the zone is hostile to the Blues, not to the Reds");
    int const steps = static_cast<int>(std::lround(interval / DecisionStep));
    for (int step = 0; step < steps - 1; ++step)
    {
        ApplyZoneHazards(state, Side::Blue, interval, DecisionStep);
        ApplyZoneHazards(state, Side::Red, interval, DecisionStep);
    }
    Check(blue.hitPoints == 3, "just under the interval inside: no damage yet");
    ApplyZoneHazards(state, Side::Blue, interval, DecisionStep);
    Check(blue.hitPoints == 2 && blue.alive && red.hitPoints == 3, "one hit point per interval inside, for the Blue only");
    // Out and back in: the interval starts again.
    Vec3 const inside = blue.flight.position;
    blue.flight.position = {state.zones[0].north, state.zones[0].east + state.zones[0].radius + 50.0, 1500.0};
    ApplyZoneHazards(state, Side::Blue, interval, DecisionStep);
    blue.flight.position = inside;
    for (int step = 0; step < 2 * steps - 1; ++step)
    {
        ApplyZoneHazards(state, Side::Blue, interval, DecisionStep);
    }
    Check(blue.hitPoints == 1 && blue.alive, "leaving the zone forgets the time spent in it");
    ApplyZoneHazards(state, Side::Blue, interval, DecisionStep);
    Check(!blue.alive && blue.loss == LossCause::Zone && blue.hitPoints == 0 && blue.events.lost,
        "three intervals inside lose the aircraft to the zone");
    // The image of the zone for the other camp is hostile to the Reds.
    state.zones[1] = ppo::shared::world3d::MirroredZone(state.zones[0]);
    state.zoneCount = 2;
    Check(InHostileZone(state, Side::Red, ppo::shared::math3d::HalfTurn(inside)), "a mirrored zone is hostile to the other camp");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Cloudbreak combat", [] {
        RateOfFire();
        HitsAndMisses();
        FiringSolution();
        ShotDown();
        FriendlyFire();
        Reach();
        CombatOutcomes();
        ObjectiveUnderFire();
        HostileZones();
    });
}
