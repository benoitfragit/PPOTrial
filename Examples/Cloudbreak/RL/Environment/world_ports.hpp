// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Environment/world_ports.hpp
 * @brief Layout of the world ports of task.json ("world"): what the environment writes for
 *        the observers and what the Visualiseur reads, and nothing else they share.
 * @details One row per blue slot. The first row carries the scene (every port but "lidar");
 * each row carries the lidar of its own Blue, and nothing else: the scene is the same for
 * all, and rows that repeat it would only make frames and replays heavier. The groups and
 * their sizes are those of task.json; the constants below name the values inside each group.
 * Header-only, no dependency: the Visualiseur does not see the game state.
 *
 * Units and frame: metres, radians and seconds; North, East and Up are coordinates of the
 * mission's tangent plane, headings are clockwise from north, a positive pitch is nose up, a
 * positive roll is right wing down. The arena floor and ceiling are altitudes above sea level,
 * not heights above that plane (decision 171). Flags are 0 or 1, counts and enums are floats.
 * Slot counts must hold the game's capacities: RL/Environment/world_writer.cpp checks it at
 * compile time, and task.json must declare the same group sizes.
 */
#pragma once

#include <cstddef>

namespace ppo::examples::cloudbreak::world {

/** @brief Aircraft of a frame: the blue slots first, then the red slots. */
inline constexpr std::size_t BlueSlots = 9;
inline constexpr std::size_t RedSlots = 10; ///< Red entries, after the blue ones.
inline constexpr std::size_t AircraftSlots = BlueSlots + RedSlots; ///< All aircraft entries.
/** @brief Patrols of a frame: the blue patrols first, then the red patrols. */
inline constexpr std::size_t BluePatrols = 3;
inline constexpr std::size_t RedPatrols = 4; ///< Red patrols, after the blue ones.
inline constexpr std::size_t PatrolSlots = BluePatrols + RedPatrols; ///< All patrol entries.
inline constexpr std::size_t ObjectiveSlots = 2; ///< One ground objective per camp.
inline constexpr std::size_t ZoneSlots = 8;      ///< Hostile zones shown.
inline constexpr std::size_t TracerSlots = 64;   ///< Bullets shown; the writer drops the others.
/** @brief Missiles in flight: one per aircraft at most. */
inline constexpr std::size_t MissileSlots = AircraftSlots;
/** @brief Rays of one lidar: azimuth rays times elevation rows of config/arena.json "lidar". */
inline constexpr std::size_t LidarRays = 128;

/** @brief Port "scene": the arena, the clock and what the episode is. */
namespace scene {
/** @brief Indices of the values of the scene. */
enum Field : std::size_t
{
    ArenaHalfNorth, ///< Half size of the arena to the north, m.
    ArenaHalfEast, ///< Half size to the east, m.
    ArenaFloor, ///< Floor altitude, m.
    ArenaCeiling, ///< Ceiling altitude, m.
    EpisodeSeconds, ///< Time played, s.
    EpisodeLimit, ///< Time limit of the episode, s.
    /** @brief Mission of the stage, as the game numbers it. */
    Mission,
    /** @brief Outcome of the episode so far, as the game numbers it (0: running). */
    Outcome,
    BlueCount, ///< Blues of the episode.
    RedCount, ///< Reds that have arrived; pending ones are not counted.
    /** @brief 1 when the Reds are played by a frozen policy. */
    FrozenOpponent,
    /** @brief Grid of the row's lidar: rays of a row, rows, largest elevation (radians), range (metres). */
    LidarAzimuthRays,
    LidarElevationRays,
    LidarElevationSpan,
    LidarRange,
    Size ///< Values of the group.
};
} // namespace scene

/** @brief Port "aircraft": AircraftSlots entries of aircraft::Size values. */
namespace aircraft {
/** @brief Indices of the values of one aircraft. */
enum Field : std::size_t
{
    Present, ///< 1 when the slot holds an aircraft; pending Reds are left at 0.
    Alive, ///< 1 while not lost.
    /** @brief 0 blue, 1 red. */
    Side,
    North, ///< Position, m.
    East, ///< Position, m.
    Up, ///< Height in the mission plane, m.
    Roll, ///< Radians.
    Pitch, ///< Radians.
    Heading, ///< Radians.
    HitPoints, ///< Hit points left.
    Patrol, ///< Index of its patrol within its camp.
    Leader, ///< 1 for a patrol leader.
    /** @brief 1 at a step where the aircraft fired. */
    Firing,
    Size
};
} // namespace aircraft

/** @brief Port "patrols": PatrolSlots entries of patrol::Size values. */
namespace patrol {
/** @brief Indices of the values of one racetrack. */
enum Field : std::size_t
{
    Present, ///< 1 when the patrol exists.
    CentreNorth, ///< Centre of the racetrack, m.
    CentreEast, ///< Centre, m.
    Altitude, ///< Height of the track centre (Racetrack center.z), m.
    Heading, ///< Direction of the straights, radians.
    Straight, ///< Length of a straight, m.
    TurnRadius, ///< Radius of the half turns, m.
    Size
};
} // namespace patrol

/** @brief Port "objectives": ObjectiveSlots entries (blue's, then red's) of objective::Size values. */
namespace objective {
/** @brief Indices of the values of one ground objective. */
enum Field : std::size_t
{
    Present, ///< 1 when the camp has an objective.
    North, ///< Position, m.
    East, ///< Position, m.
    Up, ///< Position, m.
    HitPoints, ///< Hit points left; 0 once destroyed.
    MaximumHitPoints, ///< Hit points at the start.
    Size
};
} // namespace objective

/** @brief Port "zones": ZoneSlots entries of zone::Size values, then the number of zones. */
namespace zone {
/** @brief Indices of the values of one hostile zone, a vertical cylinder. */
enum Field : std::size_t
{
    North, ///< Centre, m.
    East, ///< Centre, m.
    Radius, ///< Radius, m.
    /** @brief Camp the zone is hostile to: 0 blue, 1 red. */
    HostileTo,
    Size
};
} // namespace zone

/** @brief Port "tracers": TracerSlots entries of tracer::Size values. */
namespace tracer {
/** @brief Indices of the values of one bullet in flight. */
enum Field : std::size_t
{
    Active, ///< 1 when the entry holds a bullet.
    North, ///< Position, m.
    East, ///< Position, m.
    Up, ///< Position, m.
    /** @brief Camp of the shooter: 0 blue, 1 red. */
    Side,
    Size
};
} // namespace tracer

/** @brief Port "missiles": MissileSlots entries of missile::Size values. */
namespace missile {
/** @brief Indices of the values of one missile in flight. */
enum Field : std::size_t
{
    Active, ///< 1 when the entry holds a missile.
    North, ///< Position, m.
    East, ///< Position, m.
    Up, ///< Position, m.
    /** @brief Camp of the launcher: 0 blue, 1 red. */
    Side,
    Size
};
} // namespace missile

/** @brief Values of each port, as task.json "world" declares them, in its order. */
inline constexpr std::size_t SceneValues = scene::Size;
inline constexpr std::size_t AircraftValues = AircraftSlots * aircraft::Size; ///< Values of the "aircraft" port.
inline constexpr std::size_t PatrolValues = PatrolSlots * patrol::Size; ///< Values of the "patrols" port.
inline constexpr std::size_t ObjectiveValues = ObjectiveSlots * objective::Size; ///< Values of the "objectives" port.
inline constexpr std::size_t ZoneValues = ZoneSlots * zone::Size + 1; ///< Values of the "zones" port.
inline constexpr std::size_t TracerValues = TracerSlots * tracer::Size; ///< Values of the "tracers" port.
inline constexpr std::size_t MissileValues = MissileSlots * missile::Size; ///< Values of the "missiles" port.
inline constexpr std::size_t LidarValues = LidarRays; ///< Values of the "lidar" port.

/** @brief Offsets of the ports in a row, and the size of a row. */
inline constexpr std::size_t SceneAt = 0;
inline constexpr std::size_t AircraftAt = SceneAt + SceneValues; ///< Offset of "aircraft".
inline constexpr std::size_t PatrolsAt = AircraftAt + AircraftValues; ///< Offset of "patrols".
inline constexpr std::size_t ObjectivesAt = PatrolsAt + PatrolValues; ///< Offset of "objectives".
inline constexpr std::size_t ZonesAt = ObjectivesAt + ObjectiveValues; ///< Offset of "zones".
inline constexpr std::size_t TracersAt = ZonesAt + ZoneValues; ///< Offset of "tracers".
inline constexpr std::size_t MissilesAt = TracersAt + TracerValues; ///< Offset of "missiles".
inline constexpr std::size_t LidarAt = MissilesAt + MissileValues; ///< Offset of "lidar".
inline constexpr std::size_t RowValues = LidarAt + LidarValues; ///< Size of a world row.

} // namespace ppo::examples::cloudbreak::world
