// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Sensors3D/src/lidar3d.cpp
 * @brief Ray grid of the lidar and its scan of a World3D scene.
 */
#include "lidar3d.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppo::shared::sensors3d {

bool IsValid(LidarSettings const& settings) noexcept
{
    return settings.azimuthRays > 0 && settings.elevationRays > 0 && std::isfinite(settings.elevationSpan)
        && settings.elevationSpan > 0.0 && settings.elevationSpan < math3d::Pi / 2.0 && std::isfinite(settings.range)
        && settings.range > 0.0;
}

Lidar3D::Lidar3D(LidarSettings const& settings) : settings_(settings)
{
    if (!IsValid(settings))
    {
        throw std::invalid_argument("Lidar3D: rays, elevation span in (0, pi/2) and range must be positive");
    }
    directions_.reserve(settings.azimuthRays * settings.elevationRays);
    for (std::size_t row = 0; row < settings.elevationRays; ++row)
    {
        // Rows from -span to +span; a single row looks along the horizon of the carrier.
        double elevation = 0.0;
        if (settings.elevationRays > 1)
        {
            double const share = static_cast<double>(row) / static_cast<double>(settings.elevationRays - 1);
            elevation = (2.0 * share - 1.0) * settings.elevationSpan;
        }
        for (std::size_t column = 0; column < settings.azimuthRays; ++column)
        {
            // Azimuth from dead astern (-pi), clockwise: the nose is in the middle of a row.
            double const azimuth = -math3d::Pi
                + 2.0 * math3d::Pi * static_cast<double>(column) / static_cast<double>(settings.azimuthRays);
            // In body axes (forward, right, up) an azimuth is a heading and an elevation a climb.
            directions_.push_back(math3d::DirectionOf(azimuth, elevation));
        }
    }
}

void Lidar3D::Scan(math3d::Vec3 origin, math3d::Rotation const& rotation, LidarScene const& scene,
    float* ranges) const noexcept
{
    for (std::size_t index = 0; index < directions_.size(); ++index)
    {
        math3d::Vec3 const direction = rotation.ToWorld(directions_[index]);
        double distance = world3d::RayToArenaLimit(scene.arena, origin, direction, settings_.range);
        for (std::size_t zone = 0; zone < scene.zoneCount; ++zone)
        {
            distance = std::min(distance, world3d::RayToCylinder(scene.zones[zone], origin, direction, distance));
        }
        for (std::size_t sphere = 0; sphere < scene.sphereCount; ++sphere)
        {
            distance = std::min(distance,
                world3d::RayToSphere(scene.spheres[sphere].center, scene.spheres[sphere].radius, origin, direction,
                    distance));
        }
        ranges[index] = static_cast<float>(distance / settings_.range);
    }
}

} // namespace ppo::shared::sensors3d
