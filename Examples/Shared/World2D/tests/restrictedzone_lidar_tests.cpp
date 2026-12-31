// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World2D/tests/restrictedzone_lidar_tests.cpp
 * @brief The pseudo-lidar (restricted zones, world boundary, teammates), the geometry of the zones and the
 *        destructions keep their values: the trained models observe them.
 */
#include "check.hpp"
#include "restrictedzonegeometry.hpp"
#include "restrictedzonelidar.hpp"
#include "snasystem.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

namespace {

using namespace ppo::model;
using ppo::shared::testing::Check;

static_assert(kRestrictedZoneLidarBins == 61U, "RLMission uses exactly 61 pseudo-lidar beams");
static_assert(static_cast<unsigned>(eEntityType::Mobile) == 3U);
static_assert(static_cast<unsigned>(eEntityType::RestrictedZone) == 4U);

/** @brief The beam straight ahead. */
constexpr std::size_t kAhead = 30U;
/** @brief Full size of the world, in metres: its boundary is 200 m from the centre. */
constexpr float kWorldSize = 400.F;

/** @brief Compares a range or a distance to 1e-4. */
void CheckNear(float actual, float expected, std::string const& message)
{
    Check(ppo::shared::testing::Near(actual, expected, 1.0e-4F), message + " (" + std::to_string(actual) + ")");
}

/** @brief What the 61 beams read: 1 and 0 when they hit nothing. */
struct Beams final
{
    Beams()
    {
        ranges.fill(1.F);
        distances.fill(0.F);
    }

    std::array<float, kRestrictedZoneLidarBins> ranges{};
    std::array<float, kRestrictedZoneLidarBins> distances{};
};

/** @brief A friendly mobile at the centre, heading north, and a hostile zone of radius 20 m, 100 m ahead. */
struct Scene final
{
    Scene()
    {
        auto& world = registry.ctx().emplace<sEnvironmentState>();
        world.m_maxNorth = kWorldSize;
        world.m_maxEast = kWorldSize;
        registry.emplace<sSNAState>(zone.m_entityId).m_noescapezone = 20.F;
    }

    sEntityState& Add(eEntitySide side, eEntityType type, float north)
    {
        auto const id = registry.create();
        auto& state = registry.emplace<sEntityState>(id);
        state.m_entityId = id;
        state.m_side = side;
        state.m_type = type;
        state.m_x = north;
        return state;
    }

    sSNAState& ZoneReach() { return registry.get<sSNAState>(zone.m_entityId); }

    /** @brief The beams of the mobile on the hostile zones alone. */
    Beams ZoneBeams()
    {
        Beams beams;
        BaseEntity handle{ &registry, own.m_entityId };
        BuildRestrictedZonePseudoLidar(registry, handle, own, beams.ranges, beams.distances);
        return beams;
    }

    /** @brief The component that the agents read, after an update of the friendly mobiles. */
    sPseudoLidarState const& Publish(float teammateRadius = 0.F, float boundaryScale = 1.F)
    {
        UpdateRestrictedZonePseudoLidars(registry, eEntitySide::Friend, teammateRadius, boundaryScale);
        return registry.get<sPseudoLidarState>(own.m_entityId);
    }

    entt::registry registry;
    sEntityState& own = Add(eEntitySide::Friend, eEntityType::Mobile, 0.F);
    sEntityState& zone = Add(eEntitySide::Hostile, eEntityType::RestrictedZone, 100.F);
};

void TestZoneGeometry()
{
    CheckNear(RestrictedZoneWarningRadius(20.F), 22.F, "the warning radius is 1.1 times the lethal one");
    Check(!IsInsideRestrictedZone({ 0.F, 0.F }, { 30.F, 0.F }, 20.F), "30 m from the centre of a 20 m zone is inside");
    Check(IsInsideRestrictedZone({ 10.F, 0.F }, { 30.F, 0.F }, 20.F), "the edge of a zone is not inside");
    Check(CrossesRestrictedZone({ 0.F, 0.F }, { 60.F, 0.F }, { 30.F, 0.F }, 5.F), "a path through a zone misses it");
}

/** @brief Only a living hostile zone is read, by its warning radius; inside it every beam reads 0. */
void TestZoneBeams()
{
    Scene scene;
    Beams beams = scene.ZoneBeams();
    CheckNear(beams.distances[kAhead], 78.F, "the distance to a zone changed");
    CheckNear(beams.ranges[kAhead], 78.F / (78.F + 22.F), "the normalization of a zone changed");

    scene.zone.m_side = eEntitySide::Friend;
    beams = scene.ZoneBeams();
    CheckNear(beams.ranges[kAhead], 1.F, "a friendly zone is read");
    CheckNear(beams.distances[kAhead], 0.F, "a friendly zone has a distance");

    scene.zone.m_side = eEntitySide::Hostile;
    scene.zone.m_destroyed = true;
    CheckNear(scene.ZoneBeams().ranges[kAhead], 1.F, "a destroyed zone is read");

    scene.zone.m_destroyed = false;
    scene.own.m_x = 100.F;
    beams = scene.ZoneBeams();
    CheckNear(beams.ranges[kAhead], 0.F, "a beam inside a zone does not read 0");
    CheckNear(beams.distances[kAhead], 0.F, "a beam inside a zone has a distance");
}

/** @brief The world's boundary, at half its size; BlueDefense reads the outer one, at a scale of 2. */
void TestBoundaryBeams()
{
    sEnvironmentState world{};
    world.m_maxNorth = kWorldSize;
    world.m_maxEast = kWorldSize;
    sEntityState own{};
    auto const read = [&](float scale)
    {
        Beams beams;
        BuildZoneBoundaryPseudoLidar(own, world, beams.ranges, beams.distances, scale);
        return beams;
    };
    float const halfDiagonal = std::sqrt(200.F * 200.F + 200.F * 200.F);

    Beams beams;
    BuildZoneBoundaryPseudoLidar(own, world, beams.ranges, beams.distances);
    CheckNear(beams.distances[kAhead], 200.F, "the distance to the boundary changed");
    CheckNear(beams.ranges[kAhead], 200.F / (200.F + halfDiagonal), "the normalization of the boundary changed");

    beams = read(2.F);
    CheckNear(beams.distances[kAhead], 400.F, "the outer boundary is not read to the north");
    CheckNear(beams.ranges[kAhead], 400.F / (400.F + 2.F * halfDiagonal),
        "the normalization of the outer boundary changed");
    own.m_rotation = 1.5707963267948966F;
    CheckNear(read(2.F).distances[kAhead], 400.F, "the outer boundary is not read to the east");

    own.m_rotation = 0.F;
    beams = read(0.F);
    CheckNear(beams.distances[kAhead], 0.F, "a scale of 0 has a distance");
    CheckNear(beams.ranges[kAhead], 1.F, "a scale of 0 is read");
}

/** @brief A mobile destroys a hostile ahead of it only; a zone, all around it, but no other zone. */
void TestDestruction()
{
    Scene scene;
    auto const destroys = [&](sEntityState const& shooter, sEntityState const& target)
    {
        BaseEntity shooterHandle{ &scene.registry, shooter.m_entityId };
        BaseEntity targetHandle{ &scene.registry, target.m_entityId };
        return SNASystem::EvaluateDestruction(shooterHandle, targetHandle);
    };
    auto& reach = scene.registry.emplace<sSNAState>(scene.own.m_entityId);
    reach.m_noescapezone = 10.F;
    reach.m_escapezone = 20.F;
    reach.m_maxShootAngle = 1.F;

    sEntityState& target = scene.Add(eEntitySide::Hostile, eEntityType::Mobile, 5.F);
    CheckNear(destroys(scene.own, target), 1.F, "a mobile does not destroy a hostile ahead");
    target.m_x = -5.F;
    CheckNear(destroys(scene.own, target), 0.F, "a mobile destroys a hostile behind it");
    target.m_side = eEntitySide::Friend;
    CheckNear(destroys(scene.own, target), 0.F, "a mobile destroys a friend");

    target.m_side = eEntitySide::Hostile;
    scene.zone.m_side = eEntitySide::Friend;
    scene.zone.m_x = 0.F;
    scene.zone.m_rotation = 3.F;
    scene.ZoneReach() = reach;
    CheckNear(destroys(scene.zone, target), 1.F, "a zone does not destroy a hostile inside it");
    target.m_type = eEntityType::RestrictedZone;
    CheckNear(destroys(scene.zone, target), 0.F, "a zone destroys a zone");
}

/** @brief The published beams: the nearest of the zones, of the boundary and of the living teammates. */
void TestPublishedBeams()
{
    Scene scene;
    scene.registry.emplace<sPseudoLidarState>(scene.own.m_entityId);
    CheckNear(scene.Publish().m_nearestCollisionDistances[kAhead], 78.F, "the zone is not published");

    scene.zone.m_destroyed = true;
    sEntityState& nearest = scene.Add(eEntitySide::Friend, eEntityType::Mobile, 100.F);
    sEntityState& farther = scene.Add(eEntitySide::Friend, eEntityType::Mobile, 160.F);
    sPseudoLidarState const& beams = scene.Publish(20.F);
    CheckNear(beams.m_nearestCollisionDistances[kAhead], 80.F, "the nearest teammate is not read");
    CheckNear(beams.m_nearestCollisionRanges[kAhead], 0.8F, "the normalization of a teammate changed");
    nearest.m_destroyed = true;
    CheckNear(scene.Publish(20.F).m_nearestCollisionDistances[kAhead], 140.F, "a destroyed teammate is read");

    farther.m_side = eEntitySide::Hostile;
    CheckNear(scene.Publish(20.F).m_nearestCollisionDistances[kAhead], 200.F, "a hostile is read as a teammate");
    CheckNear(scene.Publish(20.F, 2.F).m_nearestCollisionDistances[kAhead], 400.F,
        "the outer boundary is not published");

    farther.m_side = eEntitySide::Friend;
    farther.m_x = 0.F;
    scene.Publish(20.F);
    CheckNear(beams.m_nearestCollisionDistances[kAhead], 20.F, "a teammate at the same place has no exit ahead");
    CheckNear(beams.m_nearestCollisionDistances[0], 20.F, "a teammate at the same place has no exit behind");

    farther.m_destroyed = true;
    CheckNear(scene.Publish().m_nearestCollisionDistances[kAhead], 200.F, "the boundary is not read without teammates");
}

/** @brief Inside a hostile zone every beam reads 0, whatever the boundary and the teammates. */
void TestInsideZone()
{
    Scene scene;
    scene.registry.emplace<sPseudoLidarState>(scene.own.m_entityId);
    scene.zone.m_x = 0.F;
    scene.ZoneReach().m_noescapezone = 10.F;
    scene.Add(eEntitySide::Friend, eEntityType::Mobile, 30.F);
    sPseudoLidarState const& beams = scene.Publish(20.F);
    for (std::size_t beam = 0U; beam < kRestrictedZoneLidarBins; ++beam)
    {
        CheckNear(beams.m_nearestCollisionRanges[beam], 0.F, "a teammate hides the zone around the mobile");
        CheckNear(beams.m_nearestCollisionDistances[beam], 0.F, "the boundary hides the zone around the mobile");
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("restricted zones and pseudo-lidar", []
        {
            TestZoneGeometry();
            TestZoneBeams();
            TestBoundaryBeams();
            TestDestruction();
            TestPublishedBeams();
            TestInsideZone();
        });
}
