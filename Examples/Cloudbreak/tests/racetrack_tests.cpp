// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/racetrack_tests.cpp
 * @brief Regressions of the racetrack: projection on legs and turns, direction of flight,
 *        arc length, reach along the world axes; a flown lap is validated gate by gate, a
 *        shortcut, a reversed lap, a lap outside the corridor and an orbit away from the
 *        track are not.
 *
 * Why it matters: laps pay a reward and end patrol missions, so a shortcut counted as a lap
 * would be learned instead of the patrol.
 */
#include "racetrack.hpp"

#include "check.hpp"

#include <algorithm>
#include <cmath>

namespace {

using namespace ppo::examples::cloudbreak;
using ppo::shared::math3d::Pi;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

/** @brief Legs along east (heading 90 degrees), centred at 1500 m. */
Racetrack const Track{{-2000.0, 1000.0, 1500.0}, Pi / 2.0, 3000.0, 1000.0};
constexpr LapRules Rules{8, 600.0};
/** @brief Distance between two samples of a simulated flight, in metres (10 Hz at 100 m/s). */
constexpr double SampleSpacing = 10.0;

/** @brief Flies `distance` metres along the track from `startArc`, offset sideways and in height. */
int FlyAlong(LapProgress& progress, double startArc, double distance, double heightOffset = 0.0)
{
    int laps = 0;
    for (double flown = 0.0; flown <= distance; flown += SampleSpacing)
    {
        Vec3 point = PointOnTrack(Track, startArc + flown);
        point.z += heightOffset;
        if (AdvanceLap(progress, Track, ProjectOnTrack(Track, point), Rules))
        {
            ++laps;
        }
    }
    return laps;
}

/** @brief Legs, turns, direction of flight (clockwise) and arc length. */
void Projection()
{
    double const lap = LapLength(Track);
    Check(Near(lap, 6000.0 + 2.0 * Pi * 1000.0, 1e-9), "a lap is two legs and two half circles");
    // With a heading of 90 degrees, "along" is east and "right" is south (north negative).
    // First leg: on the left of the heading (north of the centre), flown eastwards.
    TrackProjection const first = ProjectOnTrack(Track, {-1000.0 + 50.0, 1000.0, 1500.0});
    Check(Near(first.distance, 50.0, 1e-9), "50 m north of the first leg is 50 m from the track");
    Check(Near(first.tangent.x, 0.0, 1e-12) && Near(first.tangent.y, 1.0, 1e-12), "the first leg is flown eastwards");
    Check(Near(first.arc, 1500.0, 1e-9), "the middle of the first leg is 1500 m from its start");
    // Second leg: south of the centre, flown westwards.
    TrackProjection const second = ProjectOnTrack(Track, {-3000.0, 1000.0, 1700.0});
    Check(Near(second.distance, 200.0, 1e-9), "200 m above the track is 200 m from it");
    Check(Near(second.tangent.y, -1.0, 1e-12), "the second leg is flown westwards");
    // First turn, east of the legs: at its apex the aircraft flies south (a right turn).
    TrackProjection const turn = ProjectOnTrack(Track, {-2000.0, 1000.0 + 1500.0 + 1000.0 + 30.0, 1500.0});
    Check(Near(turn.distance, 30.0, 1e-9), "30 m outside the turn's apex");
    Check(Near(turn.tangent.x, -1.0, 1e-9) && Near(turn.tangent.y, 0.0, 1e-9), "the first turn's apex is flown southwards");
    Check(Near(turn.arc, 3000.0 + 0.5 * Pi * 1000.0, 1e-6), "the apex is half way round the first turn");
    // PointOnTrack and ProjectOnTrack agree everywhere, and the arc wraps.
    for (double arc = 0.0; arc < lap; arc += 137.0)
    {
        TrackProjection const projection = ProjectOnTrack(Track, PointOnTrack(Track, arc));
        Check(Near(projection.distance, 0.0, 1e-6) && Near(projection.arc, arc, 1e-6),
            "a point of the track projects onto itself");
    }
    Vec3 const start = PointOnTrack(Track, 0.0);
    Vec3 const wrapped = PointOnTrack(Track, lap);
    Check(Near(start.x, wrapped.x, 1e-6) && Near(start.y, wrapped.y, 1e-6), "the end of a lap is its start");
}

/** @brief Along a world axis a racetrack reaches half its leg, projected on the axis, plus its turn radius. */
void Reach()
{
    TrackReach const along = ReachOf(Track);
    Check(Near(along.east, 1500.0 + 1000.0, 1e-9) && Near(along.north, 1000.0, 1e-9),
        "legs along east reach 2.5 km east and 1 km north of the centre");
    Racetrack turned = Track;
    turned.heading = Pi / 4.0;
    TrackReach const diagonal = ReachOf(turned);
    double const projected = 1500.0 * std::sqrt(0.5) + 1000.0;
    Check(Near(diagonal.north, projected, 1e-9) && Near(diagonal.east, projected, 1e-9),
        "a diagonal racetrack reaches as far along both axes");
    double farthestNorth = 0.0;
    for (double arc = 0.0; arc < LapLength(turned); arc += 10.0)
    {
        Vec3 const point = PointOnTrack(turned, arc);
        Check(std::abs(point.x - turned.center.x) <= diagonal.north + 1e-6
                && std::abs(point.y - turned.center.y) <= diagonal.east + 1e-6,
            "no point of the track is beyond its reach");
        farthestNorth = std::max(farthestNorth, std::abs(point.x - turned.center.x));
    }
    Check(farthestNorth > diagonal.north - 1.0, "the reach is reached");
}

/** @brief A full lap flown in the corridor is validated once, wherever it starts. */
void FlownLap()
{
    double const lap = LapLength(Track);
    for (double const startArc : {0.0, 700.0, 5000.0})
    {
        LapProgress progress{};
        // One lap from an arbitrary point: the first gate crossed opens the lap, so the lap
        // completes when that gate is crossed again.
        Check(FlyAlong(progress, startArc, lap) == 0, "less than a lap after the first gate validates nothing");
        Check(FlyAlong(progress, startArc + lap, lap) == 1, "a second lap validates exactly one lap");
        Check(FlyAlong(progress, startArc + 2.0 * lap, lap) == 1, "each further lap validates one more");
    }
    LapProgress high{};
    Check(FlyAlong(high, 0.0, 3.0 * lap, 500.0) == 2, "500 m above the track is inside a 600 m corridor");
    LapProgress tooHigh{};
    Check(FlyAlong(tooHigh, 0.0, 3.0 * lap, 700.0) == 0, "700 m above the track is outside the corridor: no lap");
}

/** @brief Shortcuts, reversed laps and orbits away from the track validate nothing. */
void InvalidLaps()
{
    double const lap = LapLength(Track);
    // Shortcut: the two legs only, jumping across the track instead of flying the turns.
    LapProgress shortcut{};
    int laps = 0;
    for (int round = 0; round < 4; ++round)
    {
        laps += FlyAlong(shortcut, 100.0, 2800.0);
        laps += FlyAlong(shortcut, 3000.0 + Pi * 1000.0 + 100.0, 2800.0);
    }
    Check(laps == 0, "cutting the turns never validates a lap");
    // Reversed: the track flown backwards.
    LapProgress reversed{};
    laps = 0;
    for (double flown = 0.0; flown <= 3.0 * lap; flown += SampleSpacing)
    {
        if (AdvanceLap(reversed, Track, ProjectOnTrack(Track, PointOnTrack(Track, -flown)), Rules))
        {
            ++laps;
        }
    }
    Check(laps == 0, "a lap flown backwards is not validated");
    // A tight orbit around the centre of the track, far from its legs.
    LapProgress orbit{};
    laps = 0;
    for (double angle = 0.0; angle < 20.0 * Pi; angle += 0.01)
    {
        Vec3 const point{Track.center.x + 200.0 * std::cos(angle), Track.center.y + 200.0 * std::sin(angle), 1500.0};
        if (AdvanceLap(orbit, Track, ProjectOnTrack(Track, point), Rules))
        {
            ++laps;
        }
    }
    Check(laps == 0, "an orbit inside the track validates nothing");
    Check(Near(LapShare(LapProgress{}, Rules), 0.0), "a new lap has no gate crossed");
    LapProgress half{};
    FlyAlong(half, 0.0, 0.6 * lap);
    Check(LapShare(half, Rules) > 0.3 && LapShare(half, Rules) < 0.7, "half a lap is about half the gates");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakRacetrackTests", [] {
        Projection();
        Reach();
        FlownLap();
        InvalidLaps();
    });
}
