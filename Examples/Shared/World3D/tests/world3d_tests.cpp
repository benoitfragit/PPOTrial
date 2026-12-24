// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World3D/tests/world3d_tests.cpp
 * @brief Regressions of the arena, the zones, the objectives, the camp symmetry and the
 *        ray queries (inside, outside, grazing and out-of-range cases).
 */
#include "world3d.hpp"

#include "check.hpp"

namespace {

using namespace ppo::shared::world3d;
using ppo::shared::math3d::Pi;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

Arena const TestArena{7500.0, 7500.0, 300.0, 4000.0};

/** @brief Limits are inside; the clearance is the distance to the nearest one. */
void ArenaLimits()
{
    Check(IsValid(TestArena), "the test arena is valid");
    Check(!IsValid({0.0, 7500.0, 300.0, 4000.0}) && !IsValid({7500.0, 7500.0, 4000.0, 300.0}),
        "an arena without extent or with its ceiling under its floor is refused");
    Check(Contains(TestArena, {0.0, 0.0, 1000.0}), "the centre is inside");
    Check(Contains(TestArena, {7500.0, -7500.0, 300.0}), "the limits belong to the arena");
    Check(!Contains(TestArena, {7500.1, 0.0, 1000.0}), "past a wall is outside");
    Check(!Contains(TestArena, {0.0, 0.0, 299.9}) && !Contains(TestArena, {0.0, 0.0, 4000.1}),
        "under the floor and above the ceiling are outside");
    Check(Near(Clearance(TestArena, {7000.0, 0.0, 2000.0}), 500.0), "the clearance is the distance to the wall");
    Check(Near(Clearance(TestArena, {0.0, 0.0, 350.0}), 50.0), "the clearance is the height above the floor");
    Check(Clearance(TestArena, {0.0, 8000.0, 1000.0}) < 0.0, "the clearance is negative outside");
    Arena open = TestArena;
    open.walls = false;
    Check(IsValid(open) && Contains(open, {500000.0, -500000.0, 1000.0}), "without walls, any place between floor and ceiling is inside");
    Check(!Contains(open, {500000.0, 0.0, 299.9}) && !Contains(open, {0.0, 0.0, 4000.1}),
        "without walls, the floor and the ceiling still bound it");
    Check(Near(Clearance(open, {7400.0, 0.0, 2000.0}), 1700.0), "without walls, the clearance is the floor's or the ceiling's");
    Check(Near(RayToArenaLimit(open, {7400.0, 0.0, 2000.0}, {1.0, 0.0, 0.0}, 9000.0), 9000.0)
            && Near(RayToArenaLimit(TestArena, {7400.0, 0.0, 2000.0}, {1.0, 0.0, 0.0}, 9000.0), 100.0),
        "a ray meets a wall only where there is one");
}

/** @brief A zone is a full-height cylinder; its depth goes from 0 at the edge to 1 on the axis. */
void Zones()
{
    CylinderZone const zone{1000.0, 2000.0, 1500.0, Side::Blue};
    Check(Contains(zone, {1000.0, 2000.0, 50.0}) && Contains(zone, {1000.0, 3500.0, 3900.0}),
        "the axis and the edge are inside at any height");
    Check(!Contains(zone, {1000.0, 3500.1, 1000.0}), "past the radius is outside");
    Check(Near(NormalizedDepth(zone, {1000.0, 2000.0, 0.0}), 1.0), "the depth is 1 on the axis");
    Check(Near(NormalizedDepth(zone, {1000.0, 2750.0, 0.0}), 0.5), "the depth is 0.5 at half the radius");
    Check(Near(NormalizedDepth(zone, {1000.0, 9000.0, 0.0}), 0.0), "the depth is 0 outside");
    CylinderZone const mirrored = MirroredZone(zone);
    Check(Near(mirrored.north, -1000.0) && Near(mirrored.east, -2000.0) && Near(mirrored.radius, 1500.0)
            && mirrored.hostileTo == Side::Red,
        "the mirrored zone is the half turn, hostile to the other camp");
}

/** @brief An objective lives on its hit points; the red layout is the half turn of the blue one. */
void ObjectivesAndSides()
{
    GroundObjective objective{{-5000.0, 0.0, 0.0}, 100.0, 10, 10};
    Check(Alive(objective) && Near(DamageShare(objective), 0.0), "a new objective is intact");
    objective.hitPoints = 4;
    Check(Near(DamageShare(objective), 0.6), "six hits out of ten are 60 % of damage");
    objective.hitPoints = 0;
    Check(!Alive(objective) && Near(DamageShare(objective), 1.0), "no hit point left: destroyed");
    Check(Opponent(Side::Blue) == Side::Red && Opponent(Side::Red) == Side::Blue, "each camp has one opponent");
    Vec3 const placed = PlaceForSide({-5000.0, 800.0, 0.0}, Side::Red);
    Check(Near(placed.x, 5000.0) && Near(placed.y, -800.0) && Near(placed.z, 0.0), "red sees the half turn");
    Check(Near(PlaceForSide({-5000.0, 800.0, 0.0}, Side::Blue).x, -5000.0), "blue keeps the layout");
    Check(Near(HeadingForSide(0.0, Side::Red), Pi), "a red heading is turned by pi");
}

/** @brief Rays stop at the limit they leave by, at a zone's wall and at a sphere; else at the range. */
void Rays()
{
    constexpr double Range = 3000.0;
    Vec3 const origin{7000.0, 0.0, 1000.0};
    Check(Near(RayToArenaLimit(TestArena, origin, {1.0, 0.0, 0.0}, Range), 500.0), "the north wall is 500 m ahead");
    Check(Near(RayToArenaLimit(TestArena, origin, {-1.0, 0.0, 0.0}, Range), Range), "the south wall is out of range");
    Check(Near(RayToArenaLimit(TestArena, origin, {0.0, 0.0, -1.0}, Range), 700.0), "the floor is 700 m below");
    Check(Near(RayToArenaLimit(TestArena, {0.0, 0.0, 5000.0}, {1.0, 0.0, 0.0}, Range), 0.0),
        "a ray from outside the arena is already at the limit");
    CylinderZone const zone{0.0, 0.0, 1500.0, Side::Blue};
    Check(Near(RayToCylinder(zone, {-4000.0, 0.0, 800.0}, {1.0, 0.0, 0.0}, Range), 2500.0),
        "the zone's wall is 2500 m ahead");
    Check(Near(RayToCylinder(zone, {-4000.0, 0.0, 800.0}, {-1.0, 0.0, 0.0}, Range), Range),
        "a ray moving away never meets the zone");
    Check(Near(RayToCylinder(zone, {-4000.0, 1600.0, 800.0}, {1.0, 0.0, 0.0}, Range), Range),
        "a ray passing beside the zone misses it");
    Check(Near(RayToCylinder(zone, {100.0, 0.0, 800.0}, {1.0, 0.0, 0.0}, Range), 0.0), "inside the zone: distance 0");
    Check(Near(RayToCylinder(zone, {-4000.0, 0.0, 800.0}, {0.0, 0.0, 1.0}, Range), Range),
        "a vertical ray outside the zone never meets it");
    Check(Near(RayToSphere({0.0, 0.0, 1000.0}, 150.0, {-1000.0, 0.0, 1000.0}, {1.0, 0.0, 0.0}, Range), 850.0),
        "the sphere's surface is 850 m ahead");
    Check(Near(RayToSphere({0.0, 0.0, 1000.0}, 150.0, {-1000.0, 0.0, 1200.0}, {1.0, 0.0, 0.0}, Range), Range),
        "a ray 200 m above a 150 m sphere misses it");
    Check(Near(RayToSphere({0.0, 0.0, 1000.0}, 150.0, {-5000.0, 0.0, 1000.0}, {1.0, 0.0, 0.0}, Range), Range),
        "a sphere beyond the range is not seen");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("World3DTests", [] {
        ArenaLimits();
        Zones();
        ObjectivesAndSides();
        Rays();
    });
}
