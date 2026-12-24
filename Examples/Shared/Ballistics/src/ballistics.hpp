// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Ballistics/src/ballistics.hpp
 * @brief A bullet under gravity and air drag, the gun that fires it at a bounded rate, and
 *        the table of its lethal range.
 * @details SI units; positions and velocities in a frame whose third axis points up. A
 * bullet leaves the gun with the gun's own velocity plus the muzzle speed along the line of
 * fire. It then slows down by a quadratic drag proportional to the air density where it was
 * fired, and falls. It harms while it is faster than the gun's lethal speed and younger
 * than its lifetime, once it has travelled the arming distance. A shooter that flies faster,
 * or higher in thinner air, therefore reaches farther: nothing else gives that advantage.
 */
#pragma once

#include "math3d.hpp"

#include <cstddef>
#include <vector>

namespace ppo::shared::ballistics {

using math3d::Vec3;

/** @brief A gun and its bullet. */
struct GunSettings final
{
    /** @brief Speed of the bullet relative to the gun when it leaves it, in m/s. */
    double muzzleSpeed{};
    /** @brief Speed under which the bullet no longer harms, in m/s. */
    double lethalSpeed{};
    /** @brief Time after which the bullet no longer harms, in seconds. */
    double lifetime{};
    /** @brief Drag: the bullet slows down by dragFactor x air density x speed squared (m2/kg). */
    double dragFactor{};
    /** @brief Shortest time between two shots, in seconds. */
    double shotInterval{};
    /** @brief Rounds of a full gun. */
    int rounds{};
    /** @brief Distance the bullet travels before it can harm, in metres. */
    double armingDistance{};
};

/** @brief Whether the settings describe a usable gun (finite, positive, lethal speed under the muzzle speed). */
bool IsValid(GunSettings const& settings) noexcept;

/** @brief A bullet in flight. */
struct Bullet final
{
    Vec3 position{}; /**< World frame, metres. */
    Vec3 velocity{}; /**< World frame, m/s. */
    /** @brief Time since it left the gun, in seconds. */
    double age{};
    /** @brief Length of its path so far, in metres. */
    double travelled{};
    /** @brief Air density where it was fired, in kg/m3; kept for its whole flight. */
    double airDensity{};
};

/**
 * @brief The bullet that leaves a gun.
 * @param muzzle Where it leaves the gun.
 * @param gunVelocity Velocity of the gun (of its aircraft).
 * @param direction Line of fire; normalised here.
 * @param airDensity Air density at the gun, in kg/m3.
 * @param settings Gun; gives the muzzle speed.
 */
Bullet Launch(Vec3 muzzle, Vec3 gunVelocity, Vec3 direction, double airDensity, GunSettings const& settings) noexcept;

/** @brief Advances a bullet by `step` seconds: drag along its velocity, then gravity. */
void Advance(Bullet& bullet, GunSettings const& settings, double step) noexcept;

/** @brief Whether the bullet has travelled far enough to harm. */
bool Armed(Bullet const& bullet, GunSettings const& settings) noexcept;

/** @brief Whether the bullet no longer harms: too slow or too old. */
bool Spent(Bullet const& bullet, GunSettings const& settings) noexcept;

/** @brief The firing state of one gun: what is left in it and when it last fired. */
struct TracerGun final
{
    int rounds{}; /**< Rounds left. */
    /** @brief Time since its last shot, in seconds. */
    double sinceShot{};
};

/** @brief A full gun, ready to fire. */
TracerGun Loaded(GunSettings const& settings) noexcept;

/** @brief Lets `step` seconds pass. */
void Tick(TracerGun& gun, double step) noexcept;

/** @brief Whether a shot would leave now: a round is left and the interval has passed. */
bool Ready(TracerGun const& gun, GunSettings const& settings) noexcept;

/**
 * @brief Asks for a shot: the simulation, not the pilot, bounds the rate of fire.
 * @return True when a round left the gun; false when the request is ignored.
 */
bool TryFire(TracerGun& gun, GunSettings const& settings) noexcept;

/**
 * @brief Distance from the gun at which a bullet stops harming, for a shooter that flies
 *        along its line of fire.
 * @param settings Gun and bullet.
 * @param shooterSpeed Speed of the shooter, in m/s.
 * @param elevation Angle of the line of fire above the horizon, in radians.
 * @param airDensity Air density at the gun, in kg/m3.
 * @param step Integration step, in seconds.
 */
double LethalRange(GunSettings const& settings, double shooterSpeed, double elevation, double airDensity,
    double step) noexcept;

/** @brief An interval sampled by `count` evenly spaced values, its ends included. */
struct Sampling final
{
    double minimum{}; /**< First sample. */
    double maximum{}; /**< Last sample. */
    std::size_t count{}; /**< Number of samples, at least two. */
};

/** @brief The samples of a range table. */
struct RangeGrid final
{
    Sampling shooterSpeed{}; /**< Speed of the shooter, m/s. */
    Sampling elevation{}; /**< Line of fire above the horizon, radians. */
    Sampling airDensity{}; /**< Air density, kg/m3. */
    /** @brief Integration step of the bullets that fill the table, in seconds. */
    double step{};
};

/** @brief Whether the grid can fill a table: at least two samples of each quantity, increasing. */
bool IsValid(RangeGrid const& grid) noexcept;

/**
 * @brief The lethal range of a gun, computed once on a grid and interpolated afterwards.
 * @details Immutable once built: safe to share between threads.
 */
class RangeTable final
{
public:
    /** @throws std::invalid_argument when the gun or the grid is not valid. */
    RangeTable(GunSettings const& settings, RangeGrid const& grid);

    /** @brief Lethal range for a shooter, interpolated; values outside the grid take its edge. */
    double MaximumRange(double shooterSpeed, double elevation, double airDensity) const noexcept;
    /** @brief Shortest distance at which the bullet harms: its arming distance. */
    double MinimumRange() const noexcept { return armingDistance_; }
    /** @brief Largest range of the table. */
    double LongestRange() const noexcept { return longest_; }

private:
    /** @brief Stored range at grid indices (speed, elevation, density). */
    double At(std::size_t speed, std::size_t elevation, std::size_t density) const noexcept;

    RangeGrid grid_; /**< Grid of the table. */
    double armingDistance_; /**< Arming distance of the gun, metres. */
    double longest_ = 0.0; /**< Largest stored range, metres. */
    /** @brief Ranges by speed, then elevation, then density. */
    std::vector<double> ranges_;
};

} // namespace ppo::shared::ballistics
