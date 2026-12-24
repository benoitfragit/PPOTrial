// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/ObsNorm/tests/obsnorm_tests.cpp
 * @brief Regressions of the normalization: values at the domain's ends, identity inside,
 *        continuity and slope at the junction, monotony and bound outside.
 */
#include "obsnorm.hpp"

#include "check.hpp"

#include <limits>

namespace {

using namespace ppo::shared::obsnorm;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

/** @brief (x - min) / (max - min), then centred on [-1, 1]. */
void DomainEnds()
{
    Domain const speed{40.0, 160.0};
    Check(IsValid(speed), "a finite, non-empty domain is valid");
    Check(!IsValid({1.0, 1.0}) && !IsValid({2.0, 1.0}), "an empty or reversed domain is refused");
    Check(!IsValid({0.0, std::numeric_limits<double>::infinity()}), "an infinite domain is refused");
    Check(Near(Normalize(40.0, speed), 0.0) && Near(Normalize(160.0, speed), 1.0), "the ends normalize to 0 and 1");
    Check(Near(Centre(100.0, speed), 0.0) && Near(Centre(40.0, speed), -1.0) && Near(Centre(160.0, speed), 1.0),
        "the centred coordinate is -1, 0 and 1 at the minimum, the middle and the maximum");
    Check(Near(Normalize(190.0, speed), 1.25), "no hard clamp: a value above the domain normalizes above 1");
}

/** @brief Identity inside, C1 junction, strictly increasing and bounded outside, odd. */
void SoftSaturation()
{
    for (double const inside : {-1.0, -0.4, 0.0, 0.7, 1.0})
    {
        Check(SoftSaturate(inside) == inside, "a value inside the domain is unchanged");
    }
    // Continuity and slope 1 at the junction.
    constexpr double Step = 1e-6;
    Check(Near(SoftSaturate(1.0 + Step), 1.0 + Step, 1e-10), "the saturation is continuous at 1");
    double const slope = (SoftSaturate(1.0 + Step) - SoftSaturate(1.0)) / Step;
    Check(Near(slope, 1.0, 1e-5), "the slope is 1 right after the junction");
    // Strictly increasing and bounded.
    double previous = SoftSaturate(1.0);
    for (double value = 1.25; value < 8.0; value += 0.25)
    {
        double const saturated = SoftSaturate(value);
        Check(saturated > previous && saturated < SoftLimit, "the saturation grows and stays below its limit");
        previous = saturated;
    }
    Check(Near(SoftSaturate(1e9), SoftLimit, 1e-12), "a huge value saturates at the limit");
    Check(SoftSaturate(-3.0) == -SoftSaturate(3.0), "the saturation is odd");
    Check(Near(Excess(0.5), 0.0) && Near(Excess(-1.5), 0.5) && Near(Excess(3.0), 2.0),
        "the excess is the distance outside the domain");
}

/** @brief Observe is the saturated centred coordinate, finite for any finite input. */
void Observation()
{
    Domain const altitude{300.0, 4000.0};
    Check(Near(Observe(2150.0, altitude), 0.0), "the middle of the domain observes 0");
    Check(Observe(1e12, altitude) <= SoftLimit && Observe(-1e12, altitude) >= -SoftLimit,
        "an observation never leaves [-2, 2]");
    Check(Observe(4500.0, altitude) > 1.0, "a value above the domain observes above 1");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("ObsNormTests", [] {
        DomainEnds();
        SoftSaturation();
        Observation();
    });
}
