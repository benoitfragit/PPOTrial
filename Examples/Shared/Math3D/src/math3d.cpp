// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Math3D/src/math3d.cpp
 * @brief Vector algebra and the body/world direction cosine matrix.
 */
#include "math3d.hpp"

#include <cmath>

namespace ppo::shared::math3d {

Vec3 operator+(Vec3 first, Vec3 second) noexcept
{
    return {first.x + second.x, first.y + second.y, first.z + second.z};
}

Vec3 operator-(Vec3 first, Vec3 second) noexcept
{
    return {first.x - second.x, first.y - second.y, first.z - second.z};
}

Vec3 operator-(Vec3 value) noexcept
{
    return {-value.x, -value.y, -value.z};
}

Vec3 operator*(Vec3 value, double scale) noexcept
{
    return {value.x * scale, value.y * scale, value.z * scale};
}

Vec3 operator*(double scale, Vec3 value) noexcept
{
    return value * scale;
}

double Dot(Vec3 first, Vec3 second) noexcept
{
    return first.x * second.x + first.y * second.y + first.z * second.z;
}

double Norm(Vec3 value) noexcept
{
    return std::sqrt(Dot(value, value));
}

double Distance(Vec3 first, Vec3 second) noexcept
{
    return Norm(first - second);
}

double HorizontalNorm(Vec3 value) noexcept
{
    return std::hypot(value.x, value.y);
}

Vec3 Normalized(Vec3 value, Vec3 fallback) noexcept
{
    constexpr double SmallestLength = 1e-12;
    double const length = Norm(value);
    if (length < SmallestLength)
    {
        return fallback;
    }
    return value * (1.0 / length);
}

bool IsFinite(Vec3 value) noexcept
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

double WrapAngle(double radians) noexcept
{
    double const wrapped = std::remainder(radians, 2.0 * Pi);
    // std::remainder returns [-pi, pi]: the interval is closed on pi only.
    if (wrapped <= -Pi)
    {
        return Pi;
    }
    return wrapped;
}

double HeadingOf(Vec3 worldDirection) noexcept
{
    if (worldDirection.x == 0.0 && worldDirection.y == 0.0)
    {
        return 0.0;
    }
    return std::atan2(worldDirection.y, worldDirection.x);
}

double ElevationOf(Vec3 worldDirection) noexcept
{
    return std::atan2(worldDirection.z, HorizontalNorm(worldDirection));
}

Vec3 DirectionOf(double heading, double elevation) noexcept
{
    double const horizontal = std::cos(elevation);
    return {horizontal * std::cos(heading), horizontal * std::sin(heading), std::sin(elevation)};
}

Rotation::Rotation() noexcept : matrix_{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}
{
}

Rotation::Rotation(Attitude attitude) noexcept
{
    double const sinRoll = std::sin(attitude.roll);
    double const cosRoll = std::cos(attitude.roll);
    double const sinPitch = std::sin(attitude.pitch);
    double const cosPitch = std::cos(attitude.pitch);
    double const sinHeading = std::sin(attitude.heading);
    double const cosHeading = std::cos(attitude.heading);
    // Aerospace matrix (yaw, pitch, roll) for down-pointing third axes, with its third row
    // and third column negated because both frames here point their third axis up.
    matrix_[0][0] = cosPitch * cosHeading;
    matrix_[0][1] = sinRoll * sinPitch * cosHeading - cosRoll * sinHeading;
    matrix_[0][2] = -(cosRoll * sinPitch * cosHeading + sinRoll * sinHeading);
    matrix_[1][0] = cosPitch * sinHeading;
    matrix_[1][1] = sinRoll * sinPitch * sinHeading + cosRoll * cosHeading;
    matrix_[1][2] = -(cosRoll * sinPitch * sinHeading - sinRoll * cosHeading);
    matrix_[2][0] = sinPitch;
    matrix_[2][1] = -sinRoll * cosPitch;
    matrix_[2][2] = cosRoll * cosPitch;
}

Vec3 Rotation::ToWorld(Vec3 body) const noexcept
{
    return {matrix_[0][0] * body.x + matrix_[0][1] * body.y + matrix_[0][2] * body.z,
        matrix_[1][0] * body.x + matrix_[1][1] * body.y + matrix_[1][2] * body.z,
        matrix_[2][0] * body.x + matrix_[2][1] * body.y + matrix_[2][2] * body.z};
}

Vec3 Rotation::ToBody(Vec3 world) const noexcept
{
    // The matrix is orthonormal: its inverse is its transpose.
    return {matrix_[0][0] * world.x + matrix_[1][0] * world.y + matrix_[2][0] * world.z,
        matrix_[0][1] * world.x + matrix_[1][1] * world.y + matrix_[2][1] * world.z,
        matrix_[0][2] * world.x + matrix_[1][2] * world.y + matrix_[2][2] * world.z};
}

Vec3 Rotation::Forward() const noexcept
{
    return {matrix_[0][0], matrix_[1][0], matrix_[2][0]};
}

Vec3 HalfTurn(Vec3 world) noexcept
{
    return {-world.x, -world.y, world.z};
}

double HalfTurnHeading(double heading) noexcept
{
    return WrapAngle(heading + Pi);
}

} // namespace ppo::shared::math3d
