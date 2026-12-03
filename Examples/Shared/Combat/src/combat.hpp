/**
 * @file Examples/Shared/Combat/src/combat.hpp
 * @brief What a bullet hits during one physics step: its path of the step, a segment,
 *        against the spheres of what can be hit (aircraft, ground objectives).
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
    Vec3 center{};
    double radius{};
};

/** @brief Returned by FirstSphereHit when the segment enters no sphere. */
inline constexpr int NoHit = -1;

/**
 * @brief The sphere a segment enters first.
 * @param from Start of the segment; a start inside a sphere is a hit at distance 0.
 * @return Index of the sphere whose surface is nearest to `from` along the segment, the
 *         lowest index on a tie, or NoHit.
 */
int FirstSphereHit(Vec3 from, Vec3 to, HitSphere const* spheres, std::size_t count) noexcept;

} // namespace ppo::shared::combat
