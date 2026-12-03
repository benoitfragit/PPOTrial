/**
 * @file Examples/Cloudbreak/tests/combat_tests.cpp
 * @brief Regressions of the guns' rules on states built by hand: the rate of fire the
 *        simulation imposes, bullets that hit, miss and end, friendly fire, a shot-down
 *        aircraft, the reach of a gun, and the outcomes of a combat.
 */
#include "combat_rules.hpp"

#include "check.hpp"
#include "rules.hpp"
#include "test_state.hpp"

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();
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
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.flight.position = {ahead, aside, 1500.0};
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

} // namespace

int main()
{
    return ppo::shared::testing::Run("Cloudbreak combat", [] {
        RateOfFire();
        HitsAndMisses();
        ShotDown();
        FriendlyFire();
        Reach();
        CombatOutcomes();
    });
}
