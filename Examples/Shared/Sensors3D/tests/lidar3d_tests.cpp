// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Sensors3D/tests/lidar3d_tests.cpp
 * @brief Regressions of the lidar: ray layout, walls, floor, zones and spheres seen at the
 *        right distance and by the right rays, attitude of the carrier, bounded values.
 */
#include "lidar3d.hpp"

#include "check.hpp"

#include <vector>

namespace {

using namespace ppo::shared::sensors3d;
using ppo::shared::math3d::Attitude;
using ppo::shared::math3d::Pi;
using ppo::shared::math3d::Rotation;
using ppo::shared::math3d::Vec3;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::Rejects;
using ppo::shared::world3d::Arena;
using ppo::shared::world3d::CylinderZone;
using ppo::shared::world3d::Side;

constexpr LidarSettings Settings{16, 8, 60.0 * ppo::shared::math3d::DegreesToRadians, 3000.0};
Arena const TestArena{7500.0, 7500.0, 300.0, 4000.0};

/** @brief Index of the ray of a row and a column. */
std::size_t Ray(std::size_t row, std::size_t column)
{
    return row * Settings.azimuthRays + column;
}

/** @brief Row-major grid: the nose is the middle column, the first column looks astern. */
void RayLayout()
{
    Lidar3D const lidar(Settings);
    Check(lidar.RayCount() == 128, "16 by 8 rays");
    Vec3 const astern = lidar.BodyDirection(Ray(0, 0));
    Check(astern.x < 0.0 && Near(astern.y, 0.0, 1e-12) && astern.z < 0.0, "the first ray looks astern and down");
    Vec3 const right = lidar.BodyDirection(Ray(0, 12));
    Check(Near(right.x, 0.0, 1e-9) && right.y > 0.0, "three quarters of a row looks to the right");
    Vec3 const top = lidar.BodyDirection(Ray(7, 8));
    Check(top.x > 0.0 && Near(top.y, 0.0, 1e-9) && top.z > 0.0, "the last row looks up, its middle column ahead");
    Check(Near(top.z, std::sin(Settings.elevationSpan), 1e-12), "the last row is at the elevation span");
    Rejects([] { Lidar3D({0, 8, 1.0, 3000.0}); }, "a lidar without rays is refused");
    Rejects([] { Lidar3D({16, 8, 2.0, 3000.0}); }, "an elevation span beyond the vertical is refused");
    Rejects([] { Lidar3D({16, 8, 1.0, 0.0}); }, "a null range is refused");
}

/** @brief In open space every ray returns 1; near a wall the rays towards it return less. */
void WallsAndFloor()
{
    Lidar3D const lidar(Settings);
    std::vector<float> ranges(lidar.RayCount());
    LidarScene scene{};
    scene.arena = TestArena;
    lidar.Scan({0.0, 0.0, 3400.0}, Rotation(), scene, ranges.data());
    // 60 degrees down from 3400 m reaches the floor beyond the range; the ceiling is 600 m above.
    for (std::size_t column = 0; column < Settings.azimuthRays; ++column)
    {
        Check(Near(ranges[Ray(0, column)], 1.0F), "far from the floor the lowest row sees nothing");
        Check(ranges[Ray(7, column)] < 1.0F, "the highest row sees the ceiling 600 m above");
    }
    // Level, heading north, 1500 m from the north wall: the horizon rows ahead see it.
    lidar.Scan({6000.0, 0.0, 2000.0}, Rotation(), scene, ranges.data());
    Vec3 const ahead = lidar.BodyDirection(Ray(3, 8));
    double const expected = 1500.0 / ahead.x / Settings.range;
    Check(Near(ranges[Ray(3, 8)], expected, 1e-5), "the ray ahead measures the slant distance to the wall");
    Check(Near(ranges[Ray(3, 0)], 1.0F), "the ray astern sees nothing");
    // Heading east at the same place: the wall is now on the left (a quarter of a row).
    lidar.Scan({6000.0, 0.0, 2000.0}, Rotation(Attitude{0.0, 0.0, Pi / 2.0}), scene, ranges.data());
    Check(ranges[Ray(3, 4)] < 1.0F && Near(ranges[Ray(3, 8)], 1.0F), "heading east, the north wall is on the left");
    for (float const range : ranges)
    {
        Check(range >= 0.0F && range <= 1.0F, "every range is in [0, 1]");
    }
}

/** @brief Zones and spheres are seen at their distance; the nearest obstacle wins. */
void ZonesAndSpheres()
{
    Lidar3D const lidar(Settings);
    std::vector<float> ranges(lidar.RayCount());
    CylinderZone const zone{2000.0, 0.0, 1500.0, Side::Blue};
    LidarSphere const sphere{{300.0, 0.0, 2000.0}, 150.0};
    LidarScene scene{};
    scene.arena = TestArena;
    scene.zones = &zone;
    scene.zoneCount = 1;
    Vec3 const origin{-500.0, 0.0, 2000.0};
    lidar.Scan(origin, Rotation(), scene, ranges.data());
    Vec3 const ahead = lidar.BodyDirection(Ray(3, 8));
    Check(Near(ranges[Ray(3, 8)], 1000.0 / ahead.x / Settings.range, 1e-5), "the zone's wall is 1000 m ahead");
    Check(ranges[Ray(0, 8)] < 1.0F, "a zone is a full-height cylinder: the low rows ahead see it too");
    scene.spheres = &sphere;
    scene.sphereCount = 1;
    lidar.Scan(origin, Rotation(), scene, ranges.data());
    Check(ranges[Ray(3, 8)] < 1000.0F / static_cast<float>(ahead.x) / 3000.0F, "a nearer sphere hides the zone");
    lidar.Scan({2000.0, 0.0, 2000.0}, Rotation(), scene, ranges.data());
    for (float const range : ranges)
    {
        Check(range == 0.0F, "inside a zone every ray returns 0");
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Lidar3DTests", [] {
        RayLayout();
        WallsAndFloor();
        ZonesAndSpheres();
    });
}
