// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_airspeed_range.hpp
 * @brief The airspeed of an aircraft between its own two limits, as the network sees it.
 *
 * 56 m/s is not the same speed for a T-6 and for a PC-7: they do not stall at the same speed, and their flaps and gear
 * do not stand the same one. The three values are given raw, in m/s: the dynamic range block of network.json compares
 * them.
 *
 * Read next: RL/Environment/fleet_environment.hpp (who writes them).
 */
#pragma once

#include "flight_config.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace ppo::examples::flight {

/** @brief Flap or gear position from which the limit of an extended aircraft applies. */
inline constexpr double ExtendedPosition = 0.01;

/** @brief Values shown to the network: the airspeed, its minimum and its maximum. */
inline constexpr std::size_t AirspeedRangeSize = 3;
/** @brief Their names in task.json. */
inline constexpr std::array<char const*, AirspeedRangeSize> AirspeedRangeNames{
    "calibrated_airspeed", "minimum_airspeed", "maximum_airspeed"};

/** @brief A calibrated airspeed and its limits, in metres per second; the minimum is always below the maximum. */
struct AirspeedRange final
{
    double speed{};
    /** @brief Stall speed with the present flaps. */
    double minimum{};
    /** @brief Maximum operating speed, lower once the gear or the flaps are out. */
    double maximum{};
};

/**
 * @brief The range of an aircraft in its present configuration.
 * @param performance Data of its model.
 * @param aircraft Its state. A state that is not finite (the step that ends such an episode) gives the limits of the
 *        clean aircraft and the minimum as its speed: an observation always holds valid limits.
 */
inline AirspeedRange AirspeedRangeOf(AircraftPerformance const& performance, AircraftState const& aircraft) noexcept
{
    bool const finite = IsFinite(aircraft);
    double const flap = finite ? aircraft.flapPosition : 0.0;
    double const gear = finite ? aircraft.gearPosition : 0.0;
    bool const extended = flap > ExtendedPosition || gear > ExtendedPosition;
    AirspeedRange range;
    range.minimum = StallCalibratedSpeed(performance, flap);
    range.maximum = KnotsToMetersPerSecond
        * (extended ? performance.extendedMaximumKnots : performance.cleanMaximumKnots);
    range.speed = finite ? aircraft.airspeed : range.minimum;
    return range;
}

} // namespace ppo::examples::flight
