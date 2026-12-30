// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Environment/world_writer.cpp
 * @brief Fills the world rows: the scene in the first row, each Blue's own lidar in its row.
 * @details A flat float encoding of GameState following RL/Environment/world_ports.hpp, rewritten from
 * zero at each call, so an empty slot reads as absent. The learner never reads it.
 */
#include "world_writer.hpp"

#include "world_ports.hpp"

#include <algorithm>

namespace ppo::examples::cloudbreak {
namespace {

static_assert(world::BlueSlots == MaximumBlues && world::RedSlots == MaximumReds,
    "the world ports hold every slot of both teams");
static_assert(world::ZoneSlots == MaximumZones, "the world ports hold every hostile zone");
static_assert(world::MissileSlots == MaximumMissiles, "the world ports hold every missile in flight");
static_assert(world::BluePatrols == PatrolCount(MaximumBlues) && world::RedPatrols == PatrolCount(MaximumReds),
    "the world ports hold every patrol of both teams");

/** @brief A boolean as the 0 or 1 a float port carries. */
float Flag(bool value) noexcept
{
    return value ? 1.0F : 0.0F;
}

/** @brief The aircraft of one team, from entry `firstEntry` of the "aircraft" port. */
void WriteAircraft(Team const& team, Side side, std::size_t firstEntry, std::size_t slots, float* row) noexcept
{
    for (std::size_t slot = 0; slot < std::min(team.count, slots); ++slot)
    {
        Unit const& unit = team.units[slot];
        // A pending Red is not in the picture yet: its entry stays empty, like an unused slot's.
        if (unit.pending)
        {
            continue;
        }
        float* const entry = row + world::AircraftAt + (firstEntry + slot) * world::aircraft::Size;
        entry[world::aircraft::Present] = Flag(unit.present);
        entry[world::aircraft::Alive] = Flag(unit.alive);
        entry[world::aircraft::Side] = static_cast<float>(TeamIndex(side));
        entry[world::aircraft::North] = static_cast<float>(unit.flight.position.x);
        entry[world::aircraft::East] = static_cast<float>(unit.flight.position.y);
        entry[world::aircraft::Up] = static_cast<float>(unit.flight.position.z);
        entry[world::aircraft::Roll] = static_cast<float>(unit.flight.attitude.roll);
        entry[world::aircraft::Pitch] = static_cast<float>(unit.flight.attitude.pitch);
        entry[world::aircraft::Heading] = static_cast<float>(unit.flight.attitude.heading);
        entry[world::aircraft::HitPoints] = static_cast<float>(unit.hitPoints);
        entry[world::aircraft::Patrol] = static_cast<float>(unit.patrol);
        entry[world::aircraft::Leader] = Flag(unit.role == Role::Leader);
        entry[world::aircraft::Firing] = Flag(unit.events.fired);
    }
}

/** @brief The patrols of one team, from entry `firstEntry` of the "patrols" port. */
void WritePatrols(Team const& team, std::size_t firstEntry, std::size_t patrols, float* row) noexcept
{
    for (std::size_t index = 0; index < patrols; ++index)
    {
        Patrol const& patrol = team.patrols[index];
        if (!patrol.present)
        {
            continue;
        }
        float* const entry = row + world::PatrolsAt + (firstEntry + index) * world::patrol::Size;
        entry[world::patrol::Present] = 1.0F;
        entry[world::patrol::CentreNorth] = static_cast<float>(patrol.track.center.x);
        entry[world::patrol::CentreEast] = static_cast<float>(patrol.track.center.y);
        entry[world::patrol::Altitude] = static_cast<float>(patrol.track.center.z);
        entry[world::patrol::Heading] = static_cast<float>(patrol.track.heading);
        entry[world::patrol::Straight] = static_cast<float>(patrol.track.straight);
        entry[world::patrol::TurnRadius] = static_cast<float>(patrol.track.turnRadius);
    }
}

/** @brief The first bullets in flight, as many as the "tracers" port holds. */
void WriteTracers(GameState const& state, float* row) noexcept
{
    std::size_t shown = 0;
    for (Tracer const& tracer : state.tracers)
    {
        if (!tracer.active)
        {
            continue;
        }
        if (shown == world::TracerSlots)
        {
            break;
        }
        float* const entry = row + world::TracersAt + shown * world::tracer::Size;
        entry[world::tracer::Active] = 1.0F;
        entry[world::tracer::North] = static_cast<float>(tracer.bullet.position.x);
        entry[world::tracer::East] = static_cast<float>(tracer.bullet.position.y);
        entry[world::tracer::Up] = static_cast<float>(tracer.bullet.position.z);
        entry[world::tracer::Side] = static_cast<float>(TeamIndex(tracer.side));
        ++shown;
    }
}

/** @brief The missiles in flight, in the order of the game's storage. */
void WriteMissiles(GameState const& state, float* row) noexcept
{
    for (std::size_t index = 0; index < state.missiles.size(); ++index)
    {
        Missile const& missile = state.missiles[index];
        if (!missile.active)
        {
            continue;
        }
        float* const entry = row + world::MissilesAt + index * world::missile::Size;
        entry[world::missile::Active] = 1.0F;
        entry[world::missile::North] = static_cast<float>(missile.position.x);
        entry[world::missile::East] = static_cast<float>(missile.position.y);
        entry[world::missile::Up] = static_cast<float>(missile.position.z);
        entry[world::missile::Side] = static_cast<float>(TeamIndex(missile.side));
    }
}

/** @brief The scene, in the first row: arena, clock, lidar grid, aircraft and patrols of both teams, bullets and missiles. */
void WriteScene(GameState const& state, shared::sensors3d::LidarSettings const& lidar, float* row) noexcept
{
    float* const scene = row + world::SceneAt;
    scene[world::scene::ArenaHalfNorth] = static_cast<float>(state.arena.halfNorth);
    scene[world::scene::ArenaHalfEast] = static_cast<float>(state.arena.halfEast);
    scene[world::scene::ArenaFloor] = static_cast<float>(state.arena.floor);
    scene[world::scene::ArenaCeiling] = static_cast<float>(state.arena.ceiling);
    scene[world::scene::EpisodeSeconds] = static_cast<float>(state.seconds);
    scene[world::scene::EpisodeLimit] = static_cast<float>(state.limitSeconds);
    scene[world::scene::Mission] = static_cast<float>(state.mission);
    scene[world::scene::Outcome] = static_cast<float>(state.outcome);
    scene[world::scene::BlueCount] = static_cast<float>(state.TeamOf(Side::Blue).count);
    // The Reds that have arrived: the picture says nothing of those still pending.
    Team const& reds = state.TeamOf(Side::Red);
    scene[world::scene::RedCount] = static_cast<float>(reds.count - PendingCount(reds));
    scene[world::scene::FrozenOpponent] = Flag(state.frozenOpponent);
    scene[world::scene::LidarAzimuthRays] = static_cast<float>(lidar.azimuthRays);
    scene[world::scene::LidarElevationRays] = static_cast<float>(lidar.elevationRays);
    scene[world::scene::LidarElevationSpan] = static_cast<float>(lidar.elevationSpan);
    scene[world::scene::LidarRange] = static_cast<float>(lidar.range);
    WriteAircraft(state.TeamOf(Side::Blue), Side::Blue, 0, world::BlueSlots, row);
    WriteAircraft(state.TeamOf(Side::Red), Side::Red, world::BlueSlots, world::RedSlots, row);
    WritePatrols(state.TeamOf(Side::Blue), 0, world::BluePatrols, row);
    WritePatrols(state.TeamOf(Side::Red), world::BluePatrols, world::RedPatrols, row);
    WriteTracers(state, row);
    WriteMissiles(state, row);
    for (std::size_t side = 0; side < state.objectives.size(); ++side)
    {
        Objective const& objective = state.objectives[side];
        if (!objective.present)
        {
            continue;
        }
        float* const entry = row + world::ObjectivesAt + side * world::objective::Size;
        entry[world::objective::Present] = 1.0F;
        entry[world::objective::North] = static_cast<float>(objective.target.position.x);
        entry[world::objective::East] = static_cast<float>(objective.target.position.y);
        entry[world::objective::Up] = static_cast<float>(objective.target.position.z);
        entry[world::objective::HitPoints] = static_cast<float>(objective.target.hitPoints);
        entry[world::objective::MaximumHitPoints] = static_cast<float>(objective.target.maximumHitPoints);
    }
    for (std::size_t index = 0; index < state.zoneCount; ++index)
    {
        float* const entry = row + world::ZonesAt + index * world::zone::Size;
        entry[world::zone::North] = static_cast<float>(state.zones[index].north);
        entry[world::zone::East] = static_cast<float>(state.zones[index].east);
        entry[world::zone::Radius] = static_cast<float>(state.zones[index].radius);
        entry[world::zone::HostileTo] = static_cast<float>(TeamIndex(state.zones[index].hostileTo));
    }
    row[world::ZonesAt + world::ZoneSlots * world::zone::Size] = static_cast<float>(state.zoneCount);
}

} // namespace

void WriteWorldRows(GameState const& state, Observer const& observer, shared::sensors3d::LidarSettings const& lidar,
    float* world) noexcept
{
    // Zero first: every writer below skips what is absent. A lost Blue keeps a lidar of zeros.
    std::fill(world, world + MaximumBlues * world::RowValues, 0.0F);
    WriteScene(state, lidar, world);
    Team const& blue = state.TeamOf(Side::Blue);
    for (std::size_t slot = 0; slot < blue.count; ++slot)
    {
        if (blue.units[slot].alive)
        {
            observer.ScanLidar(state, Side::Blue, slot, world + slot * world::RowValues + world::LidarAt);
        }
    }
}

} // namespace ppo::examples::cloudbreak
