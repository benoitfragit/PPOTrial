// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/racetrack.cpp
 * @brief Projection on a racetrack and gate-by-gate lap validation.
 * @details A racetrack is computed in its own frame (along the heading, to the right of it):
 * the nearest point is on a half circle beyond the ends of the legs, on the nearer leg
 * otherwise. The world point is turned into that frame and the result turned back.
 */
#include "racetrack.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

using shared::math3d::Pi;

/** @brief A point of the track in its own frame, with the direction of flight there. */
struct LocalTrackPoint final
{
    /** @brief Coordinate along the track heading, from the centre, in metres. */
    double along{};
    /** @brief Coordinate to the right of the track heading, from the centre, in metres. */
    double right{};
    /** @brief Component of the unit direction of flight along the heading. */
    double tangentAlong{};
    /** @brief Component of the unit direction of flight to the right. */
    double tangentRight{};
    /** @brief Arc length from the start of the first leg, in metres. */
    double arc{};
};

/** @brief World direction of the track's own axes. */
struct TrackAxes final
{
    /** @brief North component of the unit vector along the heading. */
    double alongNorth{};
    /** @brief East component of the unit vector along the heading. */
    double alongEast{};
    /** @brief North component of the unit vector to the right. */
    double rightNorth{};
    /** @brief East component of the unit vector to the right. */
    double rightEast{};
};

/** @brief The track's axes in the world plane. */
TrackAxes AxesOf(Racetrack const& track) noexcept
{
    double const cosine = std::cos(track.heading);
    double const sine = std::sin(track.heading);
    // The right of a heading is the heading plus a quarter turn clockwise.
    return {cosine, sine, -sine, cosine};
}

/** @brief Nearest point of the track to (along, right), in the track's frame. */
LocalTrackPoint NearestLocal(Racetrack const& track, double along, double right) noexcept
{
    double const half = 0.5 * track.straight;
    double const radius = track.turnRadius;
    if (along > half)
    {
        // First turn, centred on (half, 0): angle 0 at the end of the first leg (right = -radius).
        double const angle = std::atan2(along - half, -right);
        return {half + radius * std::sin(angle), -radius * std::cos(angle), std::cos(angle), std::sin(angle),
            track.straight + radius * angle};
    }
    if (along < -half)
    {
        // Second turn, centred on (-half, 0): angle 0 at the end of the second leg (right = +radius).
        double const angle = std::atan2(-(along + half), right);
        return {-half - radius * std::sin(angle), radius * std::cos(angle), -std::cos(angle), -std::sin(angle),
            2.0 * track.straight + Pi * radius + radius * angle};
    }
    if (right < 0.0)
    {
        return {along, -radius, 1.0, 0.0, along + half};
    }
    return {along, radius, -1.0, 0.0, track.straight + Pi * radius + (half - along)};
}

/** @brief Index of the gate at or before an arc length. */
int GateBefore(double arc, double gateSpacing) noexcept
{
    return static_cast<int>(std::floor(arc / gateSpacing));
}

} // namespace

double LapLength(Racetrack const& track) noexcept
{
    return 2.0 * track.straight + 2.0 * Pi * track.turnRadius;
}

TrackReach ReachOf(Racetrack const& track) noexcept
{
    double const halfLeg = 0.5 * track.straight;
    return {halfLeg * std::abs(std::cos(track.heading)) + track.turnRadius,
        halfLeg * std::abs(std::sin(track.heading)) + track.turnRadius};
}

TrackProjection ProjectOnTrack(Racetrack const& track, Vec3 point) noexcept
{
    TrackAxes const axes = AxesOf(track);
    double const north = point.x - track.center.x;
    double const east = point.y - track.center.y;
    double const along = north * axes.alongNorth + east * axes.alongEast;
    double const right = north * axes.rightNorth + east * axes.rightEast;
    LocalTrackPoint const local = NearestLocal(track, along, right);
    TrackProjection projection{};
    projection.nearest = {track.center.x + local.along * axes.alongNorth + local.right * axes.rightNorth,
        track.center.y + local.along * axes.alongEast + local.right * axes.rightEast, track.center.z};
    projection.tangent = {local.tangentAlong * axes.alongNorth + local.tangentRight * axes.rightNorth,
        local.tangentAlong * axes.alongEast + local.tangentRight * axes.rightEast, 0.0};
    // The end of the second turn is the start of the first leg.
    projection.arc = std::fmod(local.arc, LapLength(track));
    projection.distance = shared::math3d::Distance(point, projection.nearest);
    return projection;
}

Vec3 PointOnTrack(Racetrack const& track, double arc) noexcept
{
    double const length = LapLength(track);
    double position = std::fmod(arc, length);
    if (position < 0.0)
    {
        position += length;
    }
    double const half = 0.5 * track.straight;
    double const radius = track.turnRadius;
    double along = 0.0;
    double right = 0.0;
    if (position < track.straight)
    {
        along = position - half;
        right = -radius;
    }
    else if (position < track.straight + Pi * radius)
    {
        double const angle = (position - track.straight) / radius;
        along = half + radius * std::sin(angle);
        right = -radius * std::cos(angle);
    }
    else if (position < 2.0 * track.straight + Pi * radius)
    {
        along = half - (position - track.straight - Pi * radius);
        right = radius;
    }
    else
    {
        double const angle = (position - 2.0 * track.straight - Pi * radius) / radius;
        along = -half - radius * std::sin(angle);
        right = radius * std::cos(angle);
    }
    TrackAxes const axes = AxesOf(track);
    return {track.center.x + along * axes.alongNorth + right * axes.rightNorth,
        track.center.y + along * axes.alongEast + right * axes.rightEast, track.center.z};
}

Vec3 TrackGuidancePoint(Racetrack const& track, Vec3 position, double lookahead) noexcept
{
    // PointOnTrack wraps the arc into the lap: the point of the last metres of a lap lies on the next.
    return PointOnTrack(track, ProjectOnTrack(track, position).arc + lookahead);
}

bool AdvanceLap(LapProgress& progress, Racetrack const& track, TrackProjection const& sample,
    LapRules const& rules) noexcept
{
    double const length = LapLength(track);
    double const gateSpacing = length / rules.gates;
    // The distance is three dimensional: flying too high or too low leaves the corridor too.
    bool const inCorridor = sample.distance <= rules.corridorHalfWidth;
    bool completed = false;
    if (progress.previousArc >= 0.0)
    {
        // Forward distance flown along the track since the previous sample, modulo the lap. A
        // jump across the track (a shortcut) or a step back shows as a large value and counts
        // for nothing.
        double forward = sample.arc - progress.previousArc;
        if (forward < 0.0)
        {
            forward += length;
        }
        // Under one spacing, at most one gate lies between the two samples.
        bool const movedForward = forward > 0.0 && forward < gateSpacing;
        int const before = GateBefore(progress.previousArc, gateSpacing);
        int const after = GateBefore(sample.arc, gateSpacing);
        if (movedForward && before != after && inCorridor && progress.previousInCorridor)
        {
            int const crossed = after % rules.gates;
            if (progress.nextGate == crossed)
            {
                ++progress.gatesCrossed;
                completed = progress.gatesCrossed == rules.gates;
                if (completed)
                {
                    progress.gatesCrossed = 0;
                }
            }
            else
            {
                // First gate of a lap, or a gate out of order: the lap starts again here.
                progress.gatesCrossed = 0;
            }
            progress.nextGate = (crossed + 1) % rules.gates;
        }
        else if (!inCorridor || !movedForward)
        {
            // Out of the corridor, or flown backwards: the lap in progress is lost, its gates with it.
            progress.gatesCrossed = 0;
            progress.nextGate = -1;
        }
    }
    progress.previousArc = sample.arc;
    progress.previousInCorridor = inCorridor;
    return completed;
}

double LapShare(LapProgress const& progress, LapRules const& rules) noexcept
{
    return static_cast<double>(progress.gatesCrossed) / static_cast<double>(rules.gates);
}

} // namespace ppo::examples::cloudbreak
