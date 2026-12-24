// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Combat/src/combat.hpp
 * @brief What a bullet hits during one physics step: its path of the step, a segment,
 *        against the spheres of what can be hit (aircraft, ground objectives); and what a
 *        hostile zone costs the aircraft that stays in it.
 * @details The test runs at every physics step, with the path the bullet covered in it, so
 * that a fast bullet never jumps over a target between two positions.
 */
#pragma once

#include "world3d.hpp"

#include <cstddef>

namespace ppo::shared::combat {

using math3d::Vec3;

/** @brief Something a bullet can hit. */
struct HitSphere final
{
    Vec3 center{}; /**< World frame, metres. */
    double radius{}; /**< Metres. */
};

/** @brief Returned by FirstSphereHit when the segment enters no sphere. */
inline constexpr int NoHit = -1;

/**
 * @brief The sphere a segment enters first.
 * @param from Start of the segment; a start inside a sphere is a hit at distance 0.
 * @param to End of the segment.
 * @param spheres Array of `count` spheres that can be hit.
 * @param count Number of spheres.
 * @return Index of the sphere whose surface is nearest to `from` along the segment, the
 *         lowest index on a tie, or NoHit.
 */
int FirstSphereHit(Vec3 from, Vec3 to, HitSphere const* spheres, std::size_t count) noexcept;

/**
 * @brief What a hostile zone costs: one hit point each time `interval` seconds were spent inside.
 * @param exposure Time spent inside since the last hit point lost, in seconds; kept by the
 *        caller for each aircraft, set back to 0 as soon as the aircraft is outside.
 * @param inside Whether the aircraft is in a zone hostile to it during this step.
 * @param step Duration of the step, in seconds.
 * @param interval Time inside that costs one hit point, in seconds; no damage when not positive.
 * @return Hit points lost at this step.
 */
int ZoneHazardDamage(double& exposure, bool inside, double step, double interval) noexcept;

} // namespace ppo::shared::combat
