// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/RL/Rewards/generalized_cooperative_reward.hpp
 * @brief Quinze canaux de récompenses coopératives et individuelles, avec masques et normalisation P/N.
 */
#pragma once

#include "blue_team_roles.hpp"
#include "team_capacity.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ppo::examples::bluedefense::defenders {

/** @brief Number of teammate formation slots at maximum blue capacity. */
inline constexpr std::size_t kMaximumFormationSlots =
    TeamCapacity::MaximumBlueMobiles - 1U;

/**
 * @brief Episode participation and current survival masks for both teams.
 *
 * Active masks are immutable episode membership. Alive masks may only lose
 * entries during a transition. This distinction prevents destroyed entities
 * from being confused with unused fixed-capacity storage.
 */
struct GeneralizedCombatStateMask final
{
    /** @brief Blue compact episode indices participating in the episode. */
    std::array<bool, TeamCapacity::MaximumBlueMobiles> blueActive{};
    /** @brief Surviving blue participants in compact episode order. */
    std::array<bool, TeamCapacity::MaximumBlueMobiles> blueAlive{};
    /** @brief Red physical indices participating in the episode. */
    std::array<bool, TeamCapacity::MaximumRedMobiles> redActive{};
    /** @brief Surviving red participants. */
    std::array<bool, TeamCapacity::MaximumRedMobiles> redAlive{};
    /** @brief Whether the fixed defended objective remains available. */
    bool objectiveAvailable{true};
};

/** @brief Explainable channels of a generalized cooperative reward. */
enum class GeneralizedRewardChannel : std::size_t
{
    PatrolTracking,
    FormationKeeping,
    PursuitProgress,
    ControlEffort,
    BlueSurvival,
    RedNeutralization,
    ThreatContainment,
    ObjectiveSurvival,
    MissionOutcome,
    Timeout,
    BlueSeparation,
    RestrictedZoneClearance,
    BoundaryClearance,
    LowSpeedRisk,
    OwnLoss,
    Count
};

/** @brief Number of generalized reward channels. */
inline constexpr std::size_t kGeneralizedRewardChannelCount =
    static_cast<std::size_t>(GeneralizedRewardChannel::Count);

/** @brief Channel labels shared by snapshots and regression tests. */
inline constexpr std::array kGeneralizedRewardChannelNames{
    "Patrol tracking", "Formation keeping", "Pursuit progress",
    "Control effort", "Blue survival", "Red neutralization",
    "Threat containment", "Objective survival", "Mission outcome", "Timeout",
    "Blue separation", "Restricted zone clearance", "Boundary clearance",
    "Low speed risk", "Own loss"};
static_assert(kGeneralizedRewardChannelNames.size() == kGeneralizedRewardChannelCount,
              "Generalized reward labels must match channel storage");

/** @brief Fixed reward-channel storage used by training and telemetry. */
using GeneralizedRewardValues =
    std::array<float, kGeneralizedRewardChannelCount>;

/** @brief The one rule of the reward weights, read from patrol.json or set while running: finite, 0 or more. */
inline bool ValidRewardWeight(float const weight) noexcept
{
    return std::isfinite(weight) && weight >= 0.F;
}

/**
 * @brief Weights and clamp used when reducing reward channels to a scalar.
 */
struct GeneralizedRewardSettings final
{
    /** @brief Per-channel multipliers in enum order. */
    GeneralizedRewardValues weights{1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F,
        1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F};
    /** @brief Symmetric scalar reward limit. */
    float clampMagnitude{100.F};
};

/**
 * @brief Dense responsibility signals of one step, measured by GeneralizedPatrolMappoAgent.
 *
 * No red target identity is represented. The leader owns the single patrol
 * signal and every teammate owns the signal of its immutable formation slot.
 */
struct GeneralizedResponsibilitySignals final
{
    /** @brief Leader patrol progress/quality contribution, normally [-1, 1]. */
    float leaderPatrol{};
    /** @brief Team-average reduction of objective danger, in [-1, 1]. */
    float threatContainment{};
    /** @brief Objective risk in [0,1] for each Red immediately before loss. */
    std::array<float, TeamCapacity::MaximumRedMobiles> redNeutralizationRiskBefore{};
    /** @brief Blue-motion-only progress towards the living red set. */
    float pursuitProgress{};
    /** @brief Teammate contributions indexed by unique formation slot. */
    std::array<float, kMaximumFormationSlots> formationSlots{};
    /** @brief Non-negative normalized control effort by physical blue index. */
    std::array<float, TeamCapacity::MaximumBlueMobiles> controlEffort{};
    /** @brief Normalized per-blue risk penalties in [0,1]. */
    std::array<float, TeamCapacity::MaximumBlueMobiles> blueSeparation{};
    std::array<float, TeamCapacity::MaximumBlueMobiles> restrictedZoneClearance{};
    std::array<float, TeamCapacity::MaximumBlueMobiles> boundaryClearance{};
    std::array<float, TeamCapacity::MaximumBlueMobiles> lowSpeedRisk{};
};

/**
 * @brief Complete pure input for one cooperative reward transition.
 */
struct GeneralizedRewardTransition final
{
    /** @brief State immediately before physics and resolution. */
    GeneralizedCombatStateMask before{};
    /** @brief State after physics and resolution. */
    GeneralizedCombatStateMask after{};
    /** @brief Role-specific dense shaping signals. */
    GeneralizedResponsibilitySignals responsibilities{};
    /** @brief Sticky generalized mission failure from physics/world rules. */
    bool missionFailed{};
    /** @brief True while a delayed red participant remains scheduled. */
    bool pendingThreats{};
    /** @brief True when the episode exhausted its step budget. */
    bool timeout{};
    /** @brief Completed a qualified full lap in a scenario with N=0. */
    bool patrolCompleted{};
};

/** @brief Reward channels of one blue mobile. */
struct GeneralizedRewardBreakdown final
{
    /** @brief Unweighted, normalized channel values. */
    GeneralizedRewardValues values{};

    /**
     * @brief Reduces channels with finite settings.
     * @param settings Runtime weights and symmetric clamp.
     * @return Weighted scalar reward.
     */
    float Total(GeneralizedRewardSettings const& settings) const noexcept
    {
        float total = 0.F;
        for (std::size_t channel = 0U; channel < values.size(); ++channel)
            total += values[channel] * settings.weights[channel];
        return std::clamp(total, -settings.clampMagnitude,
                          settings.clampMagnitude);
    }
};

/** @brief Allocation-free reward channels of all the blue mobiles. */
struct GeneralizedCooperativeRewards final
{
    /** @brief Role and cooperative channels by physical blue index. */
    std::array<GeneralizedRewardBreakdown,
               TeamCapacity::MaximumBlueMobiles> perBlue{};
};

/** @brief Validation result for cooperative reward aggregation. */
enum class GeneralizedRewardStatus : std::uint8_t
{
    Applied,
    InvalidRoles,
    InvalidMasks,
    InvalidSignals,
    InvalidSettings
};

namespace generalized_reward_detail {

template<std::size_t Capacity>
/**
 * @brief Retourne une vue ou une valeur calculée depuis l'état courant.
 */
inline std::size_t Count(std::array<bool, Capacity> const& mask) noexcept
{
    return static_cast<std::size_t>(std::count(mask.begin(), mask.end(), true));
}

template<std::size_t Capacity>
inline bool IsSubset(std::array<bool, Capacity> const& subset,
                     std::array<bool, Capacity> const& superset) noexcept
{
    for (std::size_t index = 0U; index < Capacity; ++index)
        if (subset[index] && !superset[index])
            return false;
    return true;
}

/** @brief Whether the two masks are the same. */
template<std::size_t Capacity>
inline bool Same(std::array<bool, Capacity> const& first,
                 std::array<bool, Capacity> const& second) noexcept
{
    return std::equal(first.begin(), first.end(), second.begin());
}

inline bool ValidMasks(GeneralizedCombatStateMask const& before,
                       GeneralizedCombatStateMask const& after,
                       std::size_t const blueCount) noexcept
{
    std::size_t const redCount = Count(before.redActive);
    if (!Valid(ActiveTeamCounts{blueCount, redCount})
        || Count(before.blueActive) != blueCount
        || !Same(before.blueActive, after.blueActive)
        || !Same(before.redActive, after.redActive)
        || !IsSubset(before.blueAlive, before.blueActive)
        || !IsSubset(after.blueAlive, after.blueActive)
        || !IsSubset(before.redAlive, before.redActive)
        || !IsSubset(after.redAlive, after.redActive)
        || !IsSubset(after.blueAlive, before.blueAlive)
        || (!before.objectiveAvailable && after.objectiveAvailable))
    {
        return false;
    }
    // BlueTeamRoles currently names dense physical indices [0, P). Reject a
    // sparse mask instead of silently associating a role with the wrong body.
    for (std::size_t index = 0U; index < before.blueActive.size(); ++index)
        if (before.blueActive[index] != (index < blueCount))
            return false;
    return true;
}

/** @brief Whether every signal of the team is finite and in its range. */
inline bool ValidSignals(GeneralizedResponsibilitySignals const& signals,
                         std::size_t const blueCount) noexcept
{
    if (!std::isfinite(signals.leaderPatrol)
        || !std::isfinite(signals.threatContainment)
        || std::abs(signals.threatContainment) > 1.F
        || !std::isfinite(signals.pursuitProgress)
        || std::abs(signals.pursuitProgress) > 1.F)
        return false;
    for (float const risk : signals.redNeutralizationRiskBefore)
        if (!std::isfinite(risk) || risk < 0.F || risk > 1.F)
            return false;
    for (std::size_t slot = 0U; slot + 1U < blueCount; ++slot)
        if (!std::isfinite(signals.formationSlots[slot]))
            return false;
    for (std::size_t index = 0U; index < blueCount; ++index)
        if (!std::isfinite(signals.controlEffort[index])
            || signals.controlEffort[index] < 0.F
            || !std::isfinite(signals.blueSeparation[index])
            || signals.blueSeparation[index] < 0.F
            || signals.blueSeparation[index] > 1.F
            || !std::isfinite(signals.restrictedZoneClearance[index])
            || signals.restrictedZoneClearance[index] < 0.F
            || signals.restrictedZoneClearance[index] > 1.F
            || !std::isfinite(signals.boundaryClearance[index])
            || signals.boundaryClearance[index] < 0.F
            || signals.boundaryClearance[index] > 1.F
            || !std::isfinite(signals.lowSpeedRisk[index])
            || signals.lowSpeedRisk[index] < 0.F
            || signals.lowSpeedRisk[index] > 1.F)
        {
            return false;
        }
    return true;
}

/** @brief Whether the clamp is above 0 and every weight is a ValidRewardWeight. */
inline bool ValidSettings(GeneralizedRewardSettings const& settings) noexcept
{
    if (!std::isfinite(settings.clampMagnitude)
        || settings.clampMagnitude <= 0.F)
    {
        return false;
    }
    return std::all_of(settings.weights.begin(), settings.weights.end(), &ValidRewardWeight);
}

} // namespace generalized_reward_detail

/**
 * @brief Aggregates normalized role-specific and cooperative rewards.
 *
 * Red neutralization credits (1 + pre-loss objective risk) / active N.
 * Its channel lies in [0,2]. The shared blue-loss channel is
 * divided by P. OwnLoss is a separate undiluted individual event. Collective
 * rewards remain present after death so earlier actions retain mission credit;
 * a mobile dead before the step receives no local responsibility signal.
 * Combat outcome is shared; a no-threat completed-lap bonus goes only to the
 * leader. Only the living leader receives patrol tracking, while teammates
 * receive their own formation signal.
 *
 * @param roles Stable leader and formation-slot assignment for the episode.
 * @param transition Pre/post masks and pure shaping signals.
 * @param settings Weights and scalar clamp configuration.
 * @param result Output, reset to zero before validation.
 * @return Applied, or the rejected contract category.
 */
inline GeneralizedRewardStatus AggregateGeneralizedCooperativeRewards(
    BlueTeamRoles const& roles,
    GeneralizedRewardTransition const& transition,
    GeneralizedRewardSettings const& settings,
    GeneralizedCooperativeRewards& result) noexcept
{
    result = {};
    if (!roles.IsValid())
        return GeneralizedRewardStatus::InvalidRoles;
    std::size_t const blueCount = roles.ActiveBlueCount();
    if (!generalized_reward_detail::ValidMasks(
            transition.before, transition.after, blueCount))
    {
        return GeneralizedRewardStatus::InvalidMasks;
    }
    if (!generalized_reward_detail::ValidSignals(
            transition.responsibilities, blueCount))
    {
        return GeneralizedRewardStatus::InvalidSignals;
    }
    if (!generalized_reward_detail::ValidSettings(settings))
        return GeneralizedRewardStatus::InvalidSettings;

    std::size_t const redCount = generalized_reward_detail::Count(
        transition.before.redActive);
    std::size_t blueLosses = 0U;
    float redNeutralizationCredit = 0.F;
    std::size_t remainingReds = 0U;
    for (std::size_t index = 0U; index < blueCount; ++index)
        blueLosses += transition.before.blueAlive[index]
            && !transition.after.blueAlive[index] ? 1U : 0U;
    for (std::size_t index = 0U;
         index < TeamCapacity::MaximumRedMobiles; ++index)
    {
        if (transition.before.redAlive[index] && !transition.after.redAlive[index])
            redNeutralizationCredit += 1.F
                + transition.responsibilities.redNeutralizationRiskBefore[index];
        remainingReds += transition.after.redAlive[index] ? 1U : 0U;
    }

    float const blueSurvival = -static_cast<float>(blueLosses)
        / static_cast<float>(blueCount);
    float const redNeutralization = redCount > 0U
        ? redNeutralizationCredit / static_cast<float>(redCount)
        : 0.F;
    // Sparse loss avoids a positive per-step living bonus that would make
    // reward depend on episode duration.
    float const objectiveSurvival = transition.before.objectiveAvailable
        && !transition.after.objectiveAvailable ? -1.F : 0.F;
    float outcome = 0.F;
    if (transition.missionFailed || !transition.after.objectiveAvailable)
        outcome = -1.F;
    else if ((redCount > 0U && remainingReds == 0U
              && !transition.pendingThreats)
             || (redCount == 0U && transition.patrolCompleted))
        outcome = 1.F;
    float const timeout = transition.timeout
        && (remainingReds > 0U || transition.pendingThreats
            || (redCount == 0U && !transition.patrolCompleted)) ? -1.F : 0.F;

    auto const shared = [&](GeneralizedRewardBreakdown& breakdown) {
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::BlueSurvival)] = blueSurvival;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::RedNeutralization)] = redNeutralization;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::ThreatContainment)] =
                transition.responsibilities.threatContainment;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::PursuitProgress)] =
                transition.responsibilities.pursuitProgress;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::ObjectiveSurvival)] = objectiveSurvival;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::MissionOutcome)] = outcome;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::Timeout)] = timeout;
    };
    for (std::size_t physicalIndex = 0U;
         physicalIndex < blueCount; ++physicalIndex)
    {
        GeneralizedRewardBreakdown& breakdown = result.perBlue[physicalIndex];
        shared(breakdown);
        BlueRoleAssignment const assignment = *roles.Assignment(physicalIndex);
        // The existing Mission outcome bonus rewards the pilot of the lap,
        // not a wingman whose formation quality is learned separately.
        if (redCount == 0U && transition.patrolCompleted
            && assignment.role != BlueRole::Leader)
        {
            breakdown.values[static_cast<std::size_t>(
                GeneralizedRewardChannel::MissionOutcome)] = 0.F;
        }
        if (!transition.before.blueAlive[physicalIndex])
            continue;
        if (!transition.after.blueAlive[physicalIndex])
            breakdown.values[static_cast<std::size_t>(
                GeneralizedRewardChannel::OwnLoss)] = -1.F;
        if (assignment.role == BlueRole::Leader)
        {
            float const patrol = std::clamp(
                transition.responsibilities.leaderPatrol, -1.F, 1.F);
            breakdown.values[static_cast<std::size_t>(
                GeneralizedRewardChannel::PatrolTracking)] = patrol;
        }
        else
        {
            float const formation = std::clamp(
                transition.responsibilities.formationSlots[
                    assignment.formationSlot], -1.F, 1.F);
            breakdown.values[static_cast<std::size_t>(
                GeneralizedRewardChannel::FormationKeeping)] = formation;
        }
        float const effort = std::clamp(
            transition.responsibilities.controlEffort[physicalIndex], 0.F, 1.F);
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::ControlEffort)] = -effort;
        float const separation = -transition.responsibilities.blueSeparation[
            physicalIndex];
        float const zone = -transition.responsibilities.restrictedZoneClearance[
            physicalIndex];
        float const boundary = -transition.responsibilities.boundaryClearance[
            physicalIndex];
        float const lowSpeed = -transition.responsibilities.lowSpeedRisk[
            physicalIndex];
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::LowSpeedRisk)] = lowSpeed;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::BlueSeparation)] = separation;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::RestrictedZoneClearance)] = zone;
        breakdown.values[static_cast<std::size_t>(
            GeneralizedRewardChannel::BoundaryClearance)] = boundary;
    }
    return GeneralizedRewardStatus::Applied;
}

static_assert(std::is_trivially_copyable_v<GeneralizedCombatStateMask>,
    "Generalized reward masks must remain fixed-capacity values");
static_assert(std::is_trivially_copyable_v<GeneralizedCooperativeRewards>,
    "Generalized cooperative rewards must not own dynamic storage");

} // namespace ppo::examples::bluedefense::defenders
