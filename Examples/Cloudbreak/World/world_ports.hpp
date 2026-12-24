// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/World/world_ports.hpp
 * @brief Layout of the world ports of task.json ("world"): what the environment writes for
 *        the observers and what the Visualiseur reads, and nothing else they share.
 * @details One row per blue slot. The first row carries the scene (every port but "lidar");
 * each row carries the lidar of its own Blue, and nothing else: the scene is the same for
 * all, and rows that repeat it would only make frames and replays heavier. The groups and
 * their sizes are those of task.json; the constants below name the values inside each group.
 * Header-only, no dependency: the Visualiseur does not see the game state.
 */
#pragma once

#include <cstddef>

namespace ppo::examples::cloudbreak::world {

/** @brief Aircraft of a frame: the blue slots first, then the red slots. */
inline constexpr std::size_t BlueSlots = 9;
inline constexpr std::size_t RedSlots = 10;
inline constexpr std::size_t AircraftSlots = BlueSlots + RedSlots;
/** @brief Patrols of a frame: the blue patrols first, then the red patrols. */
inline constexpr std::size_t BluePatrols = 3;
inline constexpr std::size_t RedPatrols = 4;
inline constexpr std::size_t PatrolSlots = BluePatrols + RedPatrols;
inline constexpr std::size_t ObjectiveSlots = 2;
inline constexpr std::size_t ZoneSlots = 8;
inline constexpr std::size_t TracerSlots = 64;
/** @brief Missiles in flight: one per aircraft at most. */
inline constexpr std::size_t MissileSlots = AircraftSlots;
inline constexpr std::size_t LidarRays = 128;

/** @brief Port "scene": the arena, the clock and what the episode is. */
namespace scene {
enum Field : std::size_t
{
    ArenaHalfNorth,
    ArenaHalfEast,
    ArenaFloor,
    ArenaCeiling,
    EpisodeSeconds,
    EpisodeLimit,
    /** @brief Mission of the stage, as the game numbers it. */
    Mission,
    /** @brief Outcome of the episode so far, as the game numbers it (0: running). */
    Outcome,
    BlueCount,
    RedCount,
    /** @brief 1 when the Reds are played by a frozen policy. */
    FrozenOpponent,
    /** @brief Grid of the row's lidar: rays of a row, rows, largest elevation (radians), range (metres). */
    LidarAzimuthRays,
    LidarElevationRays,
    LidarElevationSpan,
    LidarRange,
    Size
};
} // namespace scene

/** @brief Port "aircraft": AircraftSlots entries of aircraft::Size values. */
namespace aircraft {
enum Field : std::size_t
{
    Present,
    Alive,
    /** @brief 0 blue, 1 red. */
    Side,
    North,
    East,
    Up,
    Roll,
    Pitch,
    Heading,
    HitPoints,
    Patrol,
    Leader,
    /** @brief 1 at a step where the aircraft fired. */
    Firing,
    Size
};
} // namespace aircraft

/** @brief Port "patrols": PatrolSlots entries of patrol::Size values. */
namespace patrol {
enum Field : std::size_t
{
    Present,
    CentreNorth,
    CentreEast,
    Altitude,
    Heading,
    Straight,
    TurnRadius,
    Size
};
} // namespace patrol

/** @brief Port "objectives": ObjectiveSlots entries (blue's, then red's) of objective::Size values. */
namespace objective {
enum Field : std::size_t
{
    Present,
    North,
    East,
    Up,
    HitPoints,
    MaximumHitPoints,
    Size
};
} // namespace objective

/** @brief Port "zones": ZoneSlots entries of zone::Size values, then the number of zones. */
namespace zone {
enum Field : std::size_t
{
    North,
    East,
    Radius,
    /** @brief Camp the zone is hostile to: 0 blue, 1 red. */
    HostileTo,
    Size
};
} // namespace zone

/** @brief Port "tracers": TracerSlots entries of tracer::Size values. */
namespace tracer {
enum Field : std::size_t
{
    Active,
    North,
    East,
    Up,
    /** @brief Camp of the shooter: 0 blue, 1 red. */
    Side,
    Size
};
} // namespace tracer

/** @brief Values of each port, as task.json "world" declares them, in its order. */
namespace missile {
enum Field : std::size_t
{
    Active,
    North,
    East,
    Up,
    /** @brief Camp of the launcher: 0 blue, 1 red. */
    Side,
    Size
};
} // namespace missile

inline constexpr std::size_t SceneValues = scene::Size;
inline constexpr std::size_t AircraftValues = AircraftSlots * aircraft::Size;
inline constexpr std::size_t PatrolValues = PatrolSlots * patrol::Size;
inline constexpr std::size_t ObjectiveValues = ObjectiveSlots * objective::Size;
inline constexpr std::size_t ZoneValues = ZoneSlots * zone::Size + 1;
inline constexpr std::size_t TracerValues = TracerSlots * tracer::Size;
inline constexpr std::size_t MissileValues = MissileSlots * missile::Size;
inline constexpr std::size_t LidarValues = LidarRays;

/** @brief Offsets of the ports in a row, and the size of a row. */
inline constexpr std::size_t SceneAt = 0;
inline constexpr std::size_t AircraftAt = SceneAt + SceneValues;
inline constexpr std::size_t PatrolsAt = AircraftAt + AircraftValues;
inline constexpr std::size_t ObjectivesAt = PatrolsAt + PatrolValues;
inline constexpr std::size_t ZonesAt = ObjectivesAt + ObjectiveValues;
inline constexpr std::size_t TracersAt = ZonesAt + ZoneValues;
inline constexpr std::size_t MissilesAt = TracersAt + TracerValues;
inline constexpr std::size_t LidarAt = MissilesAt + MissileValues;
inline constexpr std::size_t RowValues = LidarAt + LidarValues;

} // namespace ppo::examples::cloudbreak::world
