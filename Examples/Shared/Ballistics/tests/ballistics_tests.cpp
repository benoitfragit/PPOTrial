// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Ballistics/tests/ballistics_tests.cpp
 * @brief Regressions of the bullet (drag, gravity, lethality, arming), of the advantage of
 *        height and speed, of the rate of fire and of the range table.
 */
#include "ballistics.hpp"

#include "check.hpp"

#include <cmath>

namespace {

using namespace ppo::shared::ballistics;
using ppo::shared::math3d::Norm;
using ppo::shared::math3d::StandardGravity;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::Rejects;

constexpr GunSettings Gun{400.0, 300.0, 3.0, 4.2e-4, 0.2, 150, 50.0};
constexpr double Step = 1.0 / 120.0;
/** @brief Air densities near the floor and near the ceiling of an arena, in kg/m3. */
constexpr double DenseAir = 1.19;
constexpr double ThinAir = 0.82;

void GunValidation()
{
    Check(IsValid(Gun), "the reference gun is valid");
    GunSettings slow = Gun;
    slow.lethalSpeed = 400.0;
    Check(!IsValid(slow), "a bullet that is never lethal is refused");
    GunSettings empty = Gun;
    empty.rounds = 0;
    Check(!IsValid(empty), "a gun without rounds is refused");
    GunSettings instant = Gun;
    instant.shotInterval = 0.0;
    Check(!IsValid(instant), "a gun without interval between shots is refused");
}

/** @brief The bullet leaves with the gun's velocity plus the muzzle speed along the normalised line of fire. */
void LaunchVelocity()
{
    Bullet const bullet = Launch({10.0, 20.0, 1500.0}, {100.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, DenseAir, Gun);
    Check(Near(bullet.velocity.x, 500.0) && Near(bullet.velocity.y, 0.0) && Near(bullet.velocity.z, 0.0),
        "gun velocity plus muzzle speed");
    Check(Near(bullet.position.z, 1500.0) && bullet.age == 0.0 && bullet.travelled == 0.0, "a new bullet at the muzzle");
}

/** @brief Without drag the bullet is a projectile: constant horizontal speed, fall of g t2 / 2. */
void GravityAlone()
{
    GunSettings vacuum = Gun;
    vacuum.dragFactor = 0.0;
    Bullet bullet = Launch({0.0, 0.0, 2000.0}, {}, {1.0, 0.0, 0.0}, DenseAir, vacuum);
    for (int step = 0; step < 120; ++step)
    {
        Advance(bullet, vacuum, Step);
    }
    Check(Near(bullet.age, 1.0, 1e-9) && Near(bullet.position.x, 400.0, 1e-6), "one second at 400 m/s");
    Check(Near(bullet.position.z, 2000.0 - 0.5 * StandardGravity, 1e-6), "fall of g t2 / 2");
    Check(Near(bullet.velocity.z, -StandardGravity, 1e-9), "vertical speed of g t");
}

/** @brief Drag alone follows speed / (1 + k rho speed t), whatever the step; thin air slows less. */
void DragLaw()
{
    Bullet coarse = Launch({}, {100.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, DenseAir, Gun);
    Bullet fine = coarse;
    for (int step = 0; step < 12; ++step)
    {
        Advance(coarse, Gun, 10.0 * Step);
    }
    for (int step = 0; step < 120; ++step)
    {
        Advance(fine, Gun, Step);
    }
    double const expected = 500.0 / (1.0 + Gun.dragFactor * DenseAir * 500.0 * 1.0);
    // Gravity bends the path slightly; the horizontal speed follows the law of drag closely.
    Check(Near(fine.velocity.x, expected, 1.0) && Near(coarse.velocity.x, expected, 2.0),
        "speed after one second of drag, with a fine and a coarse step");
    Bullet thin = Launch({}, {100.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, ThinAir, Gun);
    for (int step = 0; step < 120; ++step)
    {
        Advance(thin, Gun, Step);
    }
    Check(thin.velocity.x > fine.velocity.x + 10.0, "thin air slows the bullet less");
}

void ArmingAndLethality()
{
    Bullet bullet = Launch({}, {100.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, DenseAir, Gun);
    Check(!Armed(bullet, Gun) && !Spent(bullet, Gun), "a new bullet is not armed yet, and not spent");
    int steps = 0;
    while (!Armed(bullet, Gun))
    {
        Advance(bullet, Gun, Step);
        ++steps;
    }
    Check(bullet.travelled >= 50.0 && bullet.travelled < 50.0 + 500.0 * Step && steps > 1,
        "armed once it has travelled the arming distance");
    while (!Spent(bullet, Gun))
    {
        Advance(bullet, Gun, Step);
    }
    Check(Norm(bullet.velocity) <= 300.0 || bullet.age >= 3.0, "spent when too slow or too old");
    GunSettings shortLived = Gun;
    shortLived.lifetime = 0.5;
    Bullet young = Launch({}, {100.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, DenseAir, shortLived);
    while (!Spent(young, shortLived))
    {
        Advance(young, shortLived, Step);
    }
    Check(Near(young.age, 0.5, Step) && Norm(young.velocity) > 300.0, "the lifetime ends a bullet that is still fast");
}

/** @brief Higher and faster reaches farther, by the physics alone; shooting down reaches farther than up. */
void HeightAndSpeedAdvantage()
{
    double const low = LethalRange(Gun, 100.0, 0.0, DenseAir, Step);
    double const high = LethalRange(Gun, 100.0, 0.0, ThinAir, Step);
    double const fast = LethalRange(Gun, 140.0, 0.0, DenseAir, Step);
    Check(low > 700.0 && low < 1600.0, "a range of about a kilometre near the floor");
    Check(high > low + 100.0, "thinner air at height: a longer range");
    Check(fast > low + 50.0, "a faster shooter: a longer range");
    double const down = LethalRange(Gun, 100.0, -0.5, DenseAir, Step);
    double const up = LethalRange(Gun, 100.0, 0.5, DenseAir, Step);
    Check(down > low && low > up, "gravity helps a shot downwards and hinders a shot upwards");
}

/** @brief The simulation bounds the rate of fire and the rounds, whatever the pilot asks. */
void RateOfFire()
{
    TracerGun gun = Loaded(Gun);
    Check(gun.rounds == 150 && Ready(gun, Gun), "a full gun is ready");
    Check(TryFire(gun, Gun) && gun.rounds == 149, "the first request fires");
    Tick(gun, 0.1);
    Check(!TryFire(gun, Gun) && gun.rounds == 149, "a request before the interval is ignored");
    Tick(gun, 0.1);
    Check(TryFire(gun, Gun) && gun.rounds == 148, "the interval of two decision steps fires again");
    // Asking at every decision step for a minute: one shot every other step, until empty.
    int shots = 2;
    for (int step = 0; step < 600; ++step)
    {
        Tick(gun, 0.1);
        shots += TryFire(gun, Gun) ? 1 : 0;
    }
    Check(shots == 150 && gun.rounds == 0 && !Ready(gun, Gun), "150 rounds, then every request is ignored");
}

constexpr RangeGrid Grid{{60.0, 160.0, 6}, {-1.0, 1.0, 9}, {0.7, 1.3, 4}, Step};

void RangeTableValues()
{
    RangeTable const table(Gun, Grid);
    Check(table.MinimumRange() == 50.0, "the shortest range is the arming distance");
    Check(Near(table.MaximumRange(100.0, 0.0, 0.9), LethalRange(Gun, 100.0, 0.0, 0.9, Step), 1e-9),
        "a node of the table is the computed range");
    double const between = table.MaximumRange(110.0, 0.1, 1.0);
    Check(Near(between, LethalRange(Gun, 110.0, 0.1, 1.0, Step), 15.0), "between nodes the table interpolates closely");
    Check(Near(table.MaximumRange(500.0, 0.0, 1.0), table.MaximumRange(160.0, 0.0, 1.0), 1e-9)
            && Near(table.MaximumRange(100.0, 3.0, 1.0), table.MaximumRange(100.0, 1.0, 1.0), 1e-9)
            && Near(table.MaximumRange(100.0, 0.0, 0.1), table.MaximumRange(100.0, 0.0, 0.7), 1e-9),
        "outside the grid the table answers its edge");
    Check(table.MaximumRange(140.0, 0.0, 0.8) > table.MaximumRange(100.0, 0.0, 1.2),
        "the table keeps the advantage of height and speed");
    Check(table.LongestRange() >= table.MaximumRange(160.0, -1.0, 0.7), "the longest range bounds the table");
    RangeGrid single = Grid;
    single.elevation.count = 1;
    Rejects([&] { RangeTable const invalid(Gun, single); }, "a grid with a single sample is refused");
    GunSettings invalidGun = Gun;
    invalidGun.muzzleSpeed = 0.0;
    Rejects([&] { RangeTable const invalid(invalidGun, Grid); }, "an invalid gun is refused");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Ballistics", [] {
        GunValidation();
        LaunchVelocity();
        GravityAlone();
        DragLaw();
        ArmingAndLethality();
        HeightAndSpeedAdvantage();
        RateOfFire();
        RangeTableValues();
    });
}
