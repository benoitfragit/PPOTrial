// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Math3D/tests/math3d_tests.cpp
 * @brief Regressions of the frame conventions: signs of roll, pitch and heading, the
 *        body/world round trip, angle wrapping and the half turn between two camps.
 */
#include "math3d.hpp"

#include "check.hpp"

#include <cmath>

namespace {

using namespace ppo::shared::math3d;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

bool NearVector(Vec3 first, Vec3 second, double tolerance = 1e-12)
{
    return Near(first.x, second.x, tolerance) && Near(first.y, second.y, tolerance)
        && Near(first.z, second.z, tolerance);
}

/** @brief Each attitude angle moves the body axes the way the file comment says. */
void AttitudeSigns()
{
    constexpr double Angle = 30.0 * DegreesToRadians;
    Check(NearVector(Rotation().ToWorld({1.0, 0.0, 0.0}), {1.0, 0.0, 0.0}), "the identity keeps the nose north");
    // Heading clockwise from north: 90 degrees points the nose east.
    Check(NearVector(Rotation(Attitude{0.0, 0.0, Pi / 2.0}).Forward(), {0.0, 1.0, 0.0}), "heading 90 points east");
    // Pitch positive nose up.
    Vec3 const nose = Rotation(Attitude{0.0, Angle, 0.0}).Forward();
    Check(nose.z > 0.0 && Near(nose.z, std::sin(Angle), 1e-12), "a positive pitch raises the nose");
    // Roll positive right wing low: the right axis points below the horizon.
    Vec3 const rightWing = Rotation(Attitude{Angle, 0.0, 0.0}).ToWorld({0.0, 1.0, 0.0});
    Check(rightWing.z < 0.0 && Near(rightWing.z, -std::sin(Angle), 1e-12), "a positive roll lowers the right wing");
    // The body's up axis stays up in level flight whatever the heading.
    Check(NearVector(Rotation(Attitude{0.0, 0.0, 2.0}).ToWorld({0.0, 0.0, 1.0}), {0.0, 0.0, 1.0}),
        "level flight keeps the body's up axis up");
}

/** @brief ToBody undoes ToWorld and both keep lengths, for a combined attitude. */
void RoundTrip()
{
    Rotation const rotation(Attitude{0.7, -0.4, 2.5});
    Vec3 const body{3.0, -2.0, 0.5};
    Vec3 const world = rotation.ToWorld(body);
    Check(Near(Norm(world), Norm(body), 1e-12), "a rotation keeps lengths");
    Check(NearVector(rotation.ToBody(world), body), "ToBody undoes ToWorld");
    // A point ahead and to the right of a north-east heading, seen from the body.
    Rotation const heading(Attitude{0.0, 0.0, Pi / 4.0});
    Vec3 const seen = heading.ToBody({0.0, 100.0, 0.0});
    Check(seen.x > 0.0 && seen.y > 0.0 && Near(seen.z, 0.0, 1e-12), "east is ahead and right of a north-east nose");
}

/** @brief Angles wrap into (-pi, pi]; headings and elevations of directions round-trip. */
void Angles()
{
    Check(Near(WrapAngle(3.0 * Pi), Pi, 1e-12), "3 pi wraps to pi");
    Check(Near(WrapAngle(-Pi), Pi, 1e-12), "-pi wraps to pi (the interval is open at -pi)");
    Check(Near(WrapAngle(-0.5), -0.5, 1e-15), "a small angle is unchanged");
    Check(Near(HeadingOf({0.0, 0.0, 1.0}), 0.0), "a vertical direction has heading 0");
    Vec3 const direction = DirectionOf(1.2, -0.3);
    Check(Near(Norm(direction), 1.0, 1e-12), "DirectionOf returns a unit vector");
    Check(Near(HeadingOf(direction), 1.2, 1e-12) && Near(ElevationOf(direction), -0.3, 1e-12),
        "heading and elevation of a direction round-trip");
    Check(NearVector(Normalized({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}), {0.0, 1.0, 0.0}),
        "a null vector normalizes to the fallback");
}

/** @brief The half turn maps a camp onto the other and is its own inverse. */
void CampSymmetry()
{
    Vec3 const point{1200.0, -300.0, 900.0};
    Check(NearVector(HalfTurn(point), {-1200.0, 300.0, 900.0}), "the half turn negates north and east");
    Check(NearVector(HalfTurn(HalfTurn(point)), point), "two half turns give the point back");
    Check(Near(HalfTurnHeading(0.25), 0.25 - Pi, 1e-12), "the half turn adds pi to a heading");
    // A direction seen from a mirrored body is the mirrored direction seen from the body.
    Attitude const attitude{0.3, 0.1, 0.8};
    Attitude const mirrored{attitude.roll, attitude.pitch, HalfTurnHeading(attitude.heading)};
    Vec3 const world{400.0, 250.0, -30.0};
    Check(NearVector(Rotation(mirrored).ToBody(HalfTurn(world)), Rotation(attitude).ToBody(world), 1e-9),
        "body coordinates are invariant by the half turn of the whole scene");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Math3DTests", [] {
        AttitudeSigns();
        RoundTrip();
        Angles();
        CampSymmetry();
    });
}
