// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/racetrack.hpp
 * @brief Geometry of a patrol's racetrack and the physical validation of a lap.
 * @details A racetrack is two straight legs joined by two half circles, flown clockwise seen
 * from above (right turns), at one height. In its own frame (u along the track heading, v to
 * the right) the first leg runs along +u on the left side (v = -radius), the first turn
 * brings the aircraft to the right side, the second leg runs along -u, and the second turn
 * closes the loop. A position on the track is its arc length from the start of the first leg.
 *
 * A lap is validated by gates evenly spread along the track (gate k at arc k * lap / gates):
 * the aircraft must cross them one after the other, moving forward, inside the track's corridor.
 * The first crossing opens a lap without counting; the lap is complete after `gates` further
 * crossings, the last one at the gate that opened it, so any gate can be the start. A shortcut
 * misses gates and an orbit away from the track crosses none, so neither validates a lap.
 *
 * A broken lap is forfeited as a whole: leaving the corridor, going back or staying at the same
 * arc, or jumping a gate spacing or more resets the count. Gates already paid are then taken
 * back by the game rules (UnitStepEvents::gatesForfeited), so that turning around one gate, or
 * flying part of a lap again and again, earns nothing (decision 124).
 *
 * The geometry is horizontal; the height counts only in the distance to the track. Nothing here
 * knows a team or a reward: see rules.cpp (TrackLaps) for the use of a lap.
 */
#pragma once

#include "math3d.hpp"

namespace ppo::examples::cloudbreak {

using shared::math3d::Vec3;

/** @brief A racetrack placed in the world. */
struct Racetrack final
{
    /** @brief Centre of the track, world frame; its z is the height of the track. */
    Vec3 center{};
    /** @brief True heading of the first leg, in radians. */
    double heading{};
    /** @brief Length of each straight leg, in metres. */
    double straight{};
    /** @brief Radius of each half circle, in metres. */
    double turnRadius{};
};

/** @brief Length of one lap, in metres. */
double LapLength(Racetrack const& track) noexcept;

/** @brief How far a racetrack reaches from its centre along north and along east, in metres. */
struct TrackReach final
{
    /** @brief Reach along north, in metres. */
    double north{};
    /** @brief Reach along east, in metres. */
    double east{};
};

/** @brief Half a leg projected on each world axis, plus the turn radius: a racetrack is a stadium. */
TrackReach ReachOf(Racetrack const& track) noexcept;

/** @brief Where a point is relative to a racetrack. */
struct TrackProjection final
{
    /** @brief Nearest point of the track, world frame (at the track's height). */
    Vec3 nearest{};
    /** @brief Unit direction of flight at that point, world frame (horizontal). */
    Vec3 tangent{};
    /** @brief Arc length of that point from the start of the first leg, in [0, LapLength). */
    double arc{};
    /** @brief Distance from the point to the nearest point, height difference included, in metres. */
    double distance{};
};

/** @brief Projects a world point onto a racetrack. */
TrackProjection ProjectOnTrack(Racetrack const& track, Vec3 point) noexcept;

/** @brief Point of the track at an arc length (wrapped into the lap), world frame. */
Vec3 PointOnTrack(Racetrack const& track, double arc) noexcept;

/**
 * @brief The point a leader at `position` aims at: on the track, `lookahead` metres along the
 *        lap beyond the projection of `position` (wrapped at the end of the lap), at the
 *        track's height. Off the track, the projection brings the point back towards it.
 */
Vec3 TrackGuidancePoint(Racetrack const& track, Vec3 position, double lookahead) noexcept;

/** @brief Gates of a lap and width of the corridor a crossing must be in. */
struct LapRules final
{
    /** @brief Gates of one lap (patrol.racetrack.gates of arena.json). */
    int gates{};
    /** @brief Largest distance to the track at which a gate crossing counts, in metres. */
    double corridorHalfWidth{};
};

/** @brief Progress of an aircraft along a lap; value-initialized before its first sample. */
struct LapProgress final
{
    /** @brief Gate expected next, or -1 before the first gate was crossed. */
    int nextGate = -1;
    /** @brief Gates crossed in order since the lap started. */
    int gatesCrossed = 0;
    /** @brief Arc length of the previous sample, or a negative number without one. */
    double previousArc = -1.0;
    /** @brief Whether the previous sample was inside the corridor. */
    bool previousInCorridor = false;
};

/**
 * @brief Feeds one sample of the aircraft's position to its lap progress.
 * @details A lap in progress is lost (its count goes back to 0) when the aircraft leaves the
 * corridor, flies backwards along the track (or does not advance) or jumps across it, or
 * crosses a gate out of order. A gate counts only when both samples around it are in the
 * corridor. Samples must be less than one gate spacing apart, or they read as a jump.
 * @param progress Progress to update.
 * @param track Racetrack the sample was projected on.
 * @param sample Projection of the aircraft's position (ProjectOnTrack).
 * @param rules Gates and corridor of a lap.
 * @return True when this sample completes a lap: every gate crossed in order since the
 *         first one. The gate that closes a lap opens the next one.
 */
bool AdvanceLap(LapProgress& progress, Racetrack const& track, TrackProjection const& sample,
    LapRules const& rules) noexcept;

/** @brief Share of the current lap's gates already crossed, in [0, 1). */
double LapShare(LapProgress const& progress, LapRules const& rules) noexcept;

} // namespace ppo::examples::cloudbreak
