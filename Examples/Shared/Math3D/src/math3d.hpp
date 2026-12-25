// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Math3D/src/math3d.hpp
 * @brief Vectors, attitudes and frame changes of the shared 3D bricks.
 * @details One world frame and one body frame, SI units and radians everywhere:
 *
 * - world: local tangent plane (north, east, up), in metres; Vec3{x, y, z} = {north, east, up};
 * - body: (forward, right, up) of an aircraft; Vec3{x, y, z} = {forward, right, up};
 * - attitude: roll positive right wing low, pitch positive nose up, true heading
 *   clockwise from north.
 *
 * Both frames have their third axis up, so a rotation is the usual aerospace direction
 * cosine matrix (north-east-down, forward-right-down) with its third row and third column
 * negated. Nothing here knows an aircraft, a game or a learner.
 */
#pragma once

namespace ppo::shared::math3d {

inline constexpr double Pi = 3.14159265358979323846; /**< Pi. */
inline constexpr double DegreesToRadians = Pi / 180.0; /**< Factor from degrees to radians. */
/** @brief Standard gravity, in metres per second squared. */
inline constexpr double StandardGravity = 9.80665;

/** @brief Three components, in the world frame or in a body frame (see the file comment). */
struct Vec3 final
{
    double x{}; /**< North, or forward. */
    double y{}; /**< East, or right. */
    double z{}; /**< Up. */
};

/** @brief Component-wise sum. */
Vec3 operator+(Vec3 first, Vec3 second) noexcept;
/** @brief Component-wise difference. */
Vec3 operator-(Vec3 first, Vec3 second) noexcept;
/** @brief Opposite vector. */
Vec3 operator-(Vec3 value) noexcept;
/** @brief Vector scaled by a number. */
Vec3 operator*(Vec3 value, double scale) noexcept;
/** @brief Vector scaled by a number. */
Vec3 operator*(double scale, Vec3 value) noexcept;

/** @brief Scalar product. */
double Dot(Vec3 first, Vec3 second) noexcept;
/** @brief Euclidean length. */
double Norm(Vec3 value) noexcept;
/** @brief Distance between two points. */
double Distance(Vec3 first, Vec3 second) noexcept;
/** @brief Length of the horizontal part (x, y) of a world vector. */
double HorizontalNorm(Vec3 value) noexcept;
/** @brief `value` scaled to length 1; `fallback` when its length is below 1e-12. */
Vec3 Normalized(Vec3 value, Vec3 fallback = {1.0, 0.0, 0.0}) noexcept;
/** @brief Whether the three components are finite. */
bool IsFinite(Vec3 value) noexcept;

/** @brief An angle brought back into (-pi, pi]. */
double WrapAngle(double radians) noexcept;
/** @brief True heading of a horizontal world direction (0 for a vertical one). */
double HeadingOf(Vec3 worldDirection) noexcept;
/** @brief Elevation of a world direction above the horizontal, in [-pi/2, pi/2]. */
double ElevationOf(Vec3 worldDirection) noexcept;
/** @brief Unit world direction of a true heading and an elevation above the horizontal. */
Vec3 DirectionOf(double heading, double elevation) noexcept;

/** @brief Attitude of a body, in radians (see the file comment for the signs). */
struct Attitude final
{
    double roll{};    /**< Right wing low positive, radians. */
    double pitch{};   /**< Nose up positive, radians. */
    double heading{}; /**< True heading, clockwise from north, radians. */
};

/** @brief Rotation between a body frame and the world frame, as a direction cosine matrix. */
class Rotation final
{
public:
    /** @brief The identity: body axes along north, east and up. */
    Rotation() noexcept;
    /** @brief The rotation of an attitude (heading, then pitch, then roll). */
    explicit Rotation(Attitude attitude) noexcept;

    /** @brief Expresses a body vector (forward, right, up) in world axes (north, east, up). */
    Vec3 ToWorld(Vec3 body) const noexcept;
    /** @brief Expresses a world vector (north, east, up) in body axes (forward, right, up). */
    Vec3 ToBody(Vec3 world) const noexcept;
    /** @brief World direction of the body's forward axis (the nose). */
    Vec3 Forward() const noexcept;

private:
    /** @brief Row-major body-to-world matrix. */
    double matrix_[3][3];
};

/**
 * @brief Image of a world point by the half turn about the vertical axis through the origin.
 * @details The symmetry between the two camps of a game: (north, east, up) becomes
 * (-north, -east, up). Applying it twice gives the point back.
 */
Vec3 HalfTurn(Vec3 world) noexcept;
/** @brief Image of a true heading by the same half turn. */
double HalfTurnHeading(double heading) noexcept;

} // namespace ppo::shared::math3d
