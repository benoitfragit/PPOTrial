// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Sensors3D/src/lidar3d.hpp
 * @brief A 3D lidar: a fixed grid of rays, azimuth by elevation, in the carrier's body frame.
 * @details Each ray returns the distance to the nearest obstacle of a static scene (the
 * limit the ray leaves the arena by, a vertical zone, a sphere), divided by the range: 0 on
 * the obstacle, 1 when nothing is within range. Rays are laid out elevation row by row
 * (lowest row first), each row along increasing azimuth from dead astern, clockwise seen from
 * above, so that the first and last columns are neighbours: the layout a `conv2d` block with
 * circular columns reads.
 *
 * The lidar knows a World3D scene only: no aircraft model, no weapon, no learner. A scan
 * allocates nothing.
 */
#pragma once

#include "math3d.hpp"
#include "world3d.hpp"

#include <cstddef>
#include <vector>

namespace ppo::shared::sensors3d {

/** @brief Grid and range of a lidar. */
struct LidarSettings final
{
    /** @brief Rays of a row, evenly spread over the full turn. */
    std::size_t azimuthRays{};
    /** @brief Rows, evenly spread between -elevationSpan and +elevationSpan. */
    std::size_t elevationRays{};
    /** @brief Largest elevation of a row, in radians, in (0, pi/2). */
    double elevationSpan{};
    /** @brief Range of a ray, in metres. */
    double range{};
};

/** @brief Whether the settings describe a usable lidar. */
bool IsValid(LidarSettings const& settings) noexcept;

/** @brief A sphere a ray stops on (for example the safety envelope of a teammate). */
struct LidarSphere final
{
    math3d::Vec3 center{}; /**< World frame, metres. */
    double radius{}; /**< Metres. */
};

/** @brief What a scan sees: the arena, then `zoneCount` zones and `sphereCount` spheres. */
struct LidarScene final
{
    world3d::Arena arena{}; /**< Limits of the flight volume. */
    world3d::CylinderZone const* zones = nullptr; /**< Zones of the scene, not owned. */
    std::size_t zoneCount = 0; /**< Number of zones. */
    LidarSphere const* spheres = nullptr; /**< Spheres of the scene, not owned. */
    std::size_t sphereCount = 0; /**< Number of spheres. */
};

/** @brief The ray grid of a lidar, computed once. */
class Lidar3D final
{
public:
    /** @throws std::invalid_argument for invalid settings. */
    explicit Lidar3D(LidarSettings const& settings);

    /** @brief Number of rays, and of values a scan writes. */
    std::size_t RayCount() const noexcept { return directions_.size(); }
    /** @brief Settings given at construction. */
    LidarSettings const& Settings() const noexcept { return settings_; }
    /** @brief Body-frame unit direction of ray `index` (row-major, see the file comment). */
    math3d::Vec3 BodyDirection(std::size_t index) const noexcept { return directions_[index]; }

    /**
     * @brief Scans the scene from a carrier.
     * @param origin Position of the carrier, world frame.
     * @param rotation Attitude of the carrier (body to world).
     * @param scene Obstacles seen.
     * @param ranges Receives RayCount() values in [0, 1].
     */
    void Scan(math3d::Vec3 origin, math3d::Rotation const& rotation, LidarScene const& scene,
        float* ranges) const noexcept;

private:
    LidarSettings settings_; /**< Grid and range. */
    std::vector<math3d::Vec3> directions_; /**< Body-frame directions, row-major, built once. */
};

} // namespace ppo::shared::sensors3d
