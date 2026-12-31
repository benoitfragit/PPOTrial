// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World2D/data/restrictedzonelidar.hpp
 * @brief The pseudo-lidar of the mobiles: restricted zones, world boundary and teammates.
 */
#pragma once
// Shared pseudo-LiDAR geometry for stationary zones, friendly safety envelopes and world bounds.
// The calculation and 61-bin layout are unchanged from historical RLMission.
#include "baseentity.hpp"
#include "components.hpp"
#include "sharedworldcomponents.hpp"

#include <array>
#include <cstddef>

namespace ppo::model {

inline constexpr std::size_t kRestrictedZoneLidarBins = 61U;

/**
 * @brief Refreshes pseudo-LiDAR components for every living mobile.
 * @param registry ECS registry containing mobiles, zones and world bounds.
 * @param mobileSide Only mobiles owned by this side are refreshed.
 * @param friendlyMobileSafetyRadius Nonlethal safety radius in metres;
 *        zero preserves legacy zone-and-boundary-only sensing.
 * @param boundaryScale Scale of sensed rectangle relative to work bounds;
 *        1 retains legacy behavior, 2 observes the MAPPO hard boundary.
 *
 * Each beam keeps the nearest hit between hostile active restricted zones and
 * the selected rectangular boundary and optional nearby same-side mobiles.
 * No heap allocation occurs in this update.
 */
void UpdateRestrictedZonePseudoLidars(entt::registry& registry,
                                      eEntitySide mobileSide,
                                      float friendlyMobileSafetyRadius = 0.F,
                                      float boundaryScale = 1.F) noexcept;

/**
 * @brief Reads the living hostile restricted zones, by their warning radius.
 * @param registry ECS registry containing the zones.
 * @param ownEntity The mobile that reads.
 * @param ownState Its position, heading and side.
 * @param nearestCollisionRanges Written: 1 where a beam hits nothing, 0 inside a zone.
 * @param nearestCollisionDistances Written: metres to the hit, 0 without one.
 */
void BuildRestrictedZonePseudoLidar(
    entt::registry& registry,
    BaseEntity& ownEntity,
    sEntityState const& ownState,
    std::array<float, kRestrictedZoneLidarBins>& nearestCollisionRanges,
    std::array<float, kRestrictedZoneLidarBins>& nearestCollisionDistances) noexcept;

/** @brief Adds nonlethal circular safety envelopes around live teammates. */
void BuildFriendlyMobilePseudoLidar(
    entt::registry& registry,
    BaseEntity& ownEntity,
    sEntityState const& ownState,
    float safetyRadius,
    std::array<float, kRestrictedZoneLidarBins>& nearestCollisionRanges,
    std::array<float, kRestrictedZoneLidarBins>& nearestCollisionDistances) noexcept;

/**
 * @brief Adds the boundary of the world to the beams.
 * @param ownState Position and heading of the mobile that reads.
 * @param envState Size of the world, centred on the origin.
 * @param nearestCollisionRanges Updated where the boundary is nearer.
 * @param nearestCollisionDistances Updated likewise, in metres.
 * @param boundaryScale Scale of the boundary; nothing is read when it is not positive.
 */
void BuildZoneBoundaryPseudoLidar(
    sEntityState const& ownState,
    sEnvironmentState const& envState,
    std::array<float, kRestrictedZoneLidarBins>& nearestCollisionRanges,
    std::array<float, kRestrictedZoneLidarBins>& nearestCollisionDistances,
    float boundaryScale = 1.F) noexcept;

} // namespace ppo::model
