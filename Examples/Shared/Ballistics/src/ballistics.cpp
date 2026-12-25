// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Ballistics/src/ballistics.cpp
 * @brief Bullet integration, rate of fire and the range table.
 */
#include "ballistics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppo::shared::ballistics {
namespace {

/** @brief At least two samples over a finite, increasing interval. */
bool IsValid(Sampling const& sampling) noexcept
{
    return sampling.count >= 2 && std::isfinite(sampling.minimum) && std::isfinite(sampling.maximum)
        && sampling.maximum > sampling.minimum;
}

/** @brief Value of sample `index`. */
double Sample(Sampling const& sampling, std::size_t index) noexcept
{
    double const share = static_cast<double>(index) / static_cast<double>(sampling.count - 1);
    return sampling.minimum + share * (sampling.maximum - sampling.minimum);
}

/** @brief Where a value falls between two samples: the lower sample and the share towards the next. */
struct Bracket final
{
    std::size_t lower{}; /**< Index of the sample below. */
    double share{}; /**< Share towards the next sample, in [0, 1]. */
};

/** @brief Bracket of a value, clamped to the sampled interval. */
Bracket Locate(Sampling const& sampling, double value) noexcept
{
    double const clamped = std::clamp(value, sampling.minimum, sampling.maximum);
    double const position =
        (clamped - sampling.minimum) / (sampling.maximum - sampling.minimum) * static_cast<double>(sampling.count - 1);
    std::size_t const lower = std::min(static_cast<std::size_t>(position), sampling.count - 2);
    return {lower, position - static_cast<double>(lower)};
}

/** @brief Linear interpolation from `first` (share 0) to `second` (share 1). */
double Mix(double first, double second, double share) noexcept
{
    return first + share * (second - first);
}

} // namespace

bool IsValid(GunSettings const& settings) noexcept
{
    bool const finite = std::isfinite(settings.muzzleSpeed) && std::isfinite(settings.lethalSpeed)
        && std::isfinite(settings.lifetime) && std::isfinite(settings.dragFactor)
        && std::isfinite(settings.shotInterval) && std::isfinite(settings.armingDistance);
    return finite && settings.muzzleSpeed > 0.0 && settings.lethalSpeed > 0.0
        && settings.lethalSpeed < settings.muzzleSpeed && settings.lifetime > 0.0 && settings.dragFactor >= 0.0
        && settings.shotInterval > 0.0 && settings.rounds > 0 && settings.armingDistance >= 0.0;
}

Bullet Launch(Vec3 muzzle, Vec3 gunVelocity, Vec3 direction, double airDensity, GunSettings const& settings) noexcept
{
    Bullet bullet{};
    bullet.position = muzzle;
    bullet.velocity = gunVelocity + math3d::Normalized(direction) * settings.muzzleSpeed;
    bullet.airDensity = airDensity;
    return bullet;
}

void Advance(Bullet& bullet, GunSettings const& settings, double step) noexcept
{
    Vec3 const before = bullet.velocity;
    // Quadratic drag alone has an exact solution along the velocity: speed / (1 + k rho speed t).
    // It never reverses the bullet, whatever the step.
    double const speed = math3d::Norm(before);
    double const slowed = 1.0 / (1.0 + settings.dragFactor * bullet.airDensity * speed * step);
    bullet.velocity = before * slowed;
    bullet.velocity.z -= math3d::StandardGravity * step;
    // The path of the step, with the mean of the velocities at its ends.
    Vec3 const path = (before + bullet.velocity) * (0.5 * step);
    bullet.position = bullet.position + path;
    bullet.travelled += math3d::Norm(path);
    bullet.age += step;
}

bool Armed(Bullet const& bullet, GunSettings const& settings) noexcept
{
    return bullet.travelled >= settings.armingDistance;
}

bool Spent(Bullet const& bullet, GunSettings const& settings) noexcept
{
    return bullet.age >= settings.lifetime || math3d::Norm(bullet.velocity) <= settings.lethalSpeed;
}

TracerGun Loaded(GunSettings const& settings) noexcept
{
    return {settings.rounds, settings.shotInterval};
}

void Tick(TracerGun& gun, double step) noexcept
{
    gun.sinceShot += step;
}

bool Ready(TracerGun const& gun, GunSettings const& settings) noexcept
{
    // A step counted in binary may fall a hair short of the interval it adds up to.
    constexpr double Tolerance = 1e-9;
    return gun.rounds > 0 && gun.sinceShot + Tolerance >= settings.shotInterval;
}

bool TryFire(TracerGun& gun, GunSettings const& settings) noexcept
{
    if (!Ready(gun, settings))
    {
        return false;
    }
    --gun.rounds;
    gun.sinceShot = 0.0;
    return true;
}

double LethalRange(GunSettings const& settings, double shooterSpeed, double elevation, double airDensity,
    double step) noexcept
{
    Vec3 const direction{std::cos(elevation), 0.0, std::sin(elevation)};
    Bullet bullet = Launch(Vec3{}, direction * shooterSpeed, direction, airDensity, settings);
    // Bounded by the lifetime: the loop ends even for a bullet that never slows down.
    while (!Spent(bullet, settings))
    {
        Advance(bullet, settings, step);
    }
    return math3d::Norm(bullet.position);
}

bool IsValid(RangeGrid const& grid) noexcept
{
    return IsValid(grid.shooterSpeed) && IsValid(grid.elevation) && IsValid(grid.airDensity)
        && grid.shooterSpeed.minimum >= 0.0 && grid.airDensity.minimum > 0.0 && std::isfinite(grid.step)
        && grid.step > 0.0;
}

RangeTable::RangeTable(GunSettings const& settings, RangeGrid const& grid)
    : grid_(grid), armingDistance_(settings.armingDistance)
{
    if (!IsValid(settings) || !IsValid(grid))
    {
        throw std::invalid_argument("RangeTable: the gun and the grid must be valid");
    }
    ranges_.reserve(grid.shooterSpeed.count * grid.elevation.count * grid.airDensity.count);
    for (std::size_t speed = 0; speed < grid.shooterSpeed.count; ++speed)
    {
        for (std::size_t elevation = 0; elevation < grid.elevation.count; ++elevation)
        {
            for (std::size_t density = 0; density < grid.airDensity.count; ++density)
            {
                double const range = LethalRange(settings, Sample(grid.shooterSpeed, speed),
                    Sample(grid.elevation, elevation), Sample(grid.airDensity, density), grid.step);
                ranges_.push_back(range);
                longest_ = std::max(longest_, range);
            }
        }
    }
}

double RangeTable::At(std::size_t speed, std::size_t elevation, std::size_t density) const noexcept
{
    return ranges_[(speed * grid_.elevation.count + elevation) * grid_.airDensity.count + density];
}

double RangeTable::MaximumRange(double shooterSpeed, double elevation, double airDensity) const noexcept
{
    Bracket const speed = Locate(grid_.shooterSpeed, shooterSpeed);
    Bracket const angle = Locate(grid_.elevation, elevation);
    Bracket const density = Locate(grid_.airDensity, airDensity);
    // Trilinear: along the density, then the elevation, then the speed.
    auto const alongDensity = [&](std::size_t speedIndex, std::size_t angleIndex) {
        return Mix(At(speedIndex, angleIndex, density.lower), At(speedIndex, angleIndex, density.lower + 1),
            density.share);
    };
    auto const alongElevation = [&](std::size_t speedIndex) {
        return Mix(alongDensity(speedIndex, angle.lower), alongDensity(speedIndex, angle.lower + 1), angle.share);
    };
    return Mix(alongElevation(speed.lower), alongElevation(speed.lower + 1), speed.share);
}

} // namespace ppo::shared::ballistics
