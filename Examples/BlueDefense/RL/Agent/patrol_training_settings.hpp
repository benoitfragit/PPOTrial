// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/RL/Agent/patrol_training_settings.hpp
 * @brief The settings of config/patrol.json about the episodes and the rewards.
 */
#pragma once

#include "generalized_cooperative_reward.hpp"
#include "patrol_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ppo::examples::bluedefense::defenders {

/** @brief "rewards.noThreatPatrol": how a team without a red must fly its patrol, and what each step is worth. */
struct PatrolNoThreatSettings final
{
    bool enabled{true};
    float positionToleranceMeters{2500.F};
    float speedToleranceFraction{0.20F};
    float headingToleranceRadians{0.35F};
    float stepRewardScale{0.002F};
    float minimumSeparationMeters{2500.F};
    /** @brief Anticipation in observations; measurement targets stay instantaneous. */
    float lookaheadSeconds{3.F};
    /** @brief Share of a lap that must be flown within the tolerances: 1 is the whole lap. */
    float minimumQualifiedFraction{1.F};
    /** @brief Cross-track distance that arms FOLLOW; an invalid lap goes back to RALLY. */
    float rallyEnterDistanceMeters{2500.F};
    /** @brief Wider release threshold used by the RALLY corridor latch. */
    float rallyExitDistanceMeters{3000.F};
    /** @brief N=0 simulated-time horizon; other scenarios keep their own limit. */
    float maxEpisodeSeconds{480.F};
};

/**
 * @brief Checks the patrol tolerances and the bounded shaping.
 * @return The first invalid field, a key of "rewards.noThreatPatrol" in config/patrol.json, or null.
 */
inline char const* InvalidField(PatrolNoThreatSettings const& settings) noexcept
{
    auto const positive = [](float const value) { return std::isfinite(value) && value > 0.F; };
    // False for NaN too.
    auto const within = [](float const value, float const minimum, float const maximum) {
        return value >= minimum && value <= maximum;
    };
    if (!positive(settings.positionToleranceMeters)) return "positionToleranceMeters";
    if (!positive(settings.speedToleranceFraction) || settings.speedToleranceFraction > 1.F)
        return "speedToleranceFraction";
    if (!positive(settings.headingToleranceRadians) || settings.headingToleranceRadians > kPi)
        return "headingToleranceRadians";
    if (!within(settings.stepRewardScale, 0.F, 0.02F)) return "stepRewardScale";
    if (!positive(settings.minimumSeparationMeters)) return "minimumSeparationMeters";
    if (!within(settings.lookaheadSeconds, 0.F, 30.F)) return "lookaheadSeconds";
    if (!within(settings.minimumQualifiedFraction, 0.8F, 1.F)) return "minimumQualifiedFraction";
    if (!positive(settings.rallyEnterDistanceMeters)) return "rallyEnterDistanceMeters";
    if (!positive(settings.rallyExitDistanceMeters)
        || settings.rallyExitDistanceMeters <= settings.rallyEnterDistanceMeters)
        return "rallyExitDistanceMeters";
    if (!positive(settings.maxEpisodeSeconds)) return "maxEpisodeSeconds";
    return nullptr;
}

/** @brief Whether every value can be applied. */
inline bool Valid(PatrolNoThreatSettings const& settings) noexcept
{
    return InvalidField(settings) == nullptr;
}

/**
 * @brief Converts the N=0 simulated-time horizon to a bounded step count.
 * @param settings Valid no-threat patrol settings.
 * @param dt Simulation step duration in seconds.
 * @param fallbackSteps Existing scenario or evaluation step horizon.
 * @return The earlier positive horizon, rounded up to the first expired step.
 */
inline std::size_t NoThreatEpisodeLimitSteps(
    PatrolNoThreatSettings const& settings, float const dt,
    std::size_t const fallbackSteps) noexcept
{
    if (!Valid(settings) || !std::isfinite(dt) || dt <= 0.F
        || fallbackSteps == 0U)
    {
        return fallbackSteps;
    }
    double const exact = static_cast<double>(settings.maxEpisodeSeconds)
        / static_cast<double>(dt);
    double const bounded = std::min(
        std::ceil(exact), static_cast<double>(fallbackSteps));
    return static_cast<std::size_t>(std::max(1.0, bounded));
}

/** @brief Largest step limit of an evaluation episode ("evaluation.maxSteps"). */
inline constexpr std::size_t MaximumEvaluationSteps = 1000000U;

/**
 * @brief Episode and reward settings of the blue team (config/patrol.json); its learner is
 *        in training.json.
 */
struct PatrolTrainingSettings final
{
    std::uint32_t seed{42U};
    std::size_t evaluationMaxSteps{4096U}; // Step limit of an evaluation episode.
    float rewardClamp{100.F};
    // Generalized blue-only channels; legacy weights retain their mapping.
    float ownLossWeight{24.F};
    float lowSpeedRiskWeight{5.F};
    RewardValues rewardWeights{1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F};
    PatrolNoThreatSettings noThreatPatrol{};
};

/**
 * @brief Validates one blue MAPPO configuration.
 * @param settings Candidate settings.
 * @return True when every value can be applied safely.
 */
inline bool Valid(PatrolTrainingSettings const& settings) noexcept
{
    if (settings.evaluationMaxSteps == 0U || settings.evaluationMaxSteps > MaximumEvaluationSteps
        || !std::isfinite(settings.rewardClamp) || settings.rewardClamp <= 0.F
        || !ValidRewardWeight(settings.ownLossWeight) || !ValidRewardWeight(settings.lowSpeedRiskWeight)
        || !Valid(settings.noThreatPatrol))
        return false;
    return std::all_of(settings.rewardWeights.begin(), settings.rewardWeights.end(), &ValidRewardWeight);
}

} // namespace ppo::examples::bluedefense::defenders
