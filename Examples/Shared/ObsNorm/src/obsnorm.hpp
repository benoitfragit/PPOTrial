// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/ObsNorm/src/obsnorm.hpp
 * @brief Normalization of physical quantities by their domain, with a soft saturation.
 * @details A quantity x of domain [minimum, maximum] is first brought to
 * x_n = (x - minimum) / (maximum - minimum), then centred: z = 2 x_n - 1, so that the
 * domain is [-1, 1]. Inside the domain z is kept as it is; outside, it is bent instead of
 * clamped:
 *
 *     z_soft = z                              when |z| <= 1
 *     z_soft = sign(z) (1 + tanh(|z| - 1))    otherwise
 *
 * z_soft is continuous with a continuous derivative (slope 1 on both sides of |z| = 1),
 * strictly increasing, and bounded by +/- 2: a network input never explodes, and two values
 * outside the domain still differ. Header-only, no dependency, no learner.
 */
#pragma once

#include <cmath>

namespace ppo::shared::obsnorm {

/** @brief Domain of a physical quantity, in its own unit; maximum is above minimum. */
struct Domain final
{
    double minimum{}; /**< Lower end of the domain. */
    double maximum{}; /**< Upper end of the domain. */
};

/** @brief Whether a domain is finite and not empty. */
inline bool IsValid(Domain domain) noexcept
{
    return std::isfinite(domain.minimum) && std::isfinite(domain.maximum) && domain.maximum > domain.minimum;
}

/** @brief Largest magnitude SoftSaturate returns. */
inline constexpr double SoftLimit = 2.0;

/** @brief (value - minimum) / (maximum - minimum): 0 at the minimum, 1 at the maximum, no clamp. */
inline double Normalize(double value, Domain domain) noexcept
{
    return (value - domain.minimum) / (domain.maximum - domain.minimum);
}

/** @brief Centred coordinate z = 2 x_n - 1: -1 at the minimum, 1 at the maximum, no clamp. */
inline double Centre(double value, Domain domain) noexcept
{
    return 2.0 * Normalize(value, domain) - 1.0;
}

/** @brief The soft saturation of the file comment, applied to a centred coordinate. */
inline double SoftSaturate(double centred) noexcept
{
    double const magnitude = std::abs(centred);
    if (magnitude <= 1.0)
    {
        return centred;
    }
    return std::copysign(1.0 + std::tanh(magnitude - 1.0), centred);
}

/** @brief Centred and softly saturated value of a quantity: the observation of that quantity. */
inline double Observe(double value, Domain domain) noexcept
{
    return SoftSaturate(Centre(value, domain));
}

/** @brief How far a centred coordinate is outside its domain: max(|z| - 1, 0). */
inline double Excess(double centred) noexcept
{
    double const outside = std::abs(centred) - 1.0;
    if (outside > 0.0)
    {
        return outside;
    }
    return 0.0;
}

} // namespace ppo::shared::obsnorm
