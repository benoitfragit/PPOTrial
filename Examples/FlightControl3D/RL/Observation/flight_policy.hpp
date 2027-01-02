// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_policy.hpp
 * @brief The policy's action for one step and its mapping to physical controls.
 *
 * Role in the chain: observation -> actor network (the project's network.json, run by
 * ppokit-run) -> **action** -> physical controls -> environment. The actor outputs one raw
 * value per continuous action axis and one gear draw.
 *
 * Continuous axes: elevator, aileron, rudder, throttle, brake. The brake axis is "active"
 * only during the ground roll; in flight it is released whatever the actor outputs.
 *
 * Gear: an extension request. It is active only while the extension is not yet commanded;
 * the environment latches a request held for GearRequestDecisions, so the gear is never retracted.
 *
 * Why actions are offsets around a trimmed approach: a zero output already descends on the
 * glide slope, so an untrained policy does not simply dive.
 *
 * Not here: the networks, the sampling and the optimizer (PPOKit, task.json "actions").
 *
 * Read next: flight_types.hpp (Controls), RL/Environment/flight_environment_library.hpp.
 */
#pragma once

#include "flight_config.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace ppo::examples::flight {

/** @brief Actor outputs: one value per continuous control, then the gear draw. */
inline constexpr std::size_t PolicyOutputs = ContinuousActions + 1;
/** @brief Index of the gear extension draw in the actor output. */
inline constexpr std::size_t GearOutput = ContinuousActions;
/** @brief Index of the brake action, active only on the ground. */
inline constexpr std::size_t BrakeAction = 4;
/** @brief Index of the throttle action. */
inline constexpr std::size_t ThrottleAction = 3;
/**
 * @brief Consecutive decisions that must request the gear before it extends (0.6 s).
 *
 * Training draws the request at every decision, an evaluation takes it above a probability of 0.5.
 * If one draw were enough, a probability of 0.3 would extend the gear within a second in training
 * and never in an evaluation. Held requests need a probability well above 0.5 in both.
 */
inline constexpr std::size_t GearRequestDecisions = 6;
/** @brief Names of the continuous action axes, in the order of task.json "actions". */
inline constexpr std::array<char const*, ContinuousActions> ActionNames{
    "elevator", "aileron", "rudder", "throttle", "brake"};

/** @brief One action of the policy: its raw continuous values and its gear draw. */
struct PolicyAction final
{
    /** @brief Raw value per axis, before clipping by ToControls. */
    std::array<double, ContinuousActions> raw{};
    /** @brief The brake acts only while rolling on the ground. */
    bool brakeActive{true};
    /** @brief Gear draw: true requests the extension. */
    bool gearDown{};
    /** @brief The gear draw counts only while its extension is not yet commanded. */
    bool gearActive{};
};

/** @brief Whether an action axis acts on the aircraft in this phase. */
inline bool ActiveAxis(std::size_t axis, bool brakeActive) noexcept
{
    return axis != BrakeAction || brakeActive;
}

/** @brief Filtered physical controls in action-axis order. */
inline std::array<double, ContinuousActions> Applied(Controls const& controls) noexcept
{
    return {controls.elevator, controls.aileron, controls.rudder, controls.throttle, controls.brake};
}

/**
 * @brief Whether a raw action saturates.
 *
 * The brake counts a raw value that is non-positive (at most half braking with BrakeCommand,
 * released only at -1) or at least the threshold; the other axes count |raw| >= threshold.
 * Only the diagnostics use this.
 */
inline bool RawSaturated(std::size_t axis, double raw, double threshold) noexcept
{
    if (axis == BrakeAction)
    {
        return raw <= 0 || raw >= threshold;
    }
    return std::abs(raw) >= threshold;
}

/** @brief Whether an applied control saturates; throttle and brake are one-sided physical ranges. */
inline bool AppliedSaturated(std::size_t axis, double applied, double threshold) noexcept
{
    if (axis >= ThrottleAction)
    {
        return applied <= 1 - threshold || applied >= threshold;
    }
    return std::abs(applied) >= threshold;
}

/**
 * @brief Maps the raw brake action to a brake command.
 *
 * Raw -1 releases the brakes, zero applies half braking and +1 full braking.
 * Clamping a Gaussian at zero instead would map every negative sample to the
 * same released brake: the policy then drifts into that dead zone and never
 * explores braking. A neutral output now stops the T-6 on the runway.
 * @param raw Raw brake action.
 * @return Brake command within [0, 1].
 */
inline double BrakeCommand(double raw) noexcept
{
    return 0.5 * (std::clamp(raw, -1.0, 1.0) + 1.0);
}

/**
 * @brief Maps clipped raw actions to physical controls around the trimmed approach.
 *
 * A zero actor output flies the trimmed 3-degree approach: the elevator adds the
 * action to its trim with a uniform gain, and the throttle spans from its trim
 * to idle for negative actions and to full power for positive ones. The brake
 * follows BrakeCommand during the ground roll and stays released in flight. The gear lever
 * requests the extension only when an active gear draw asks for it; the environment keeps a
 * latched extension.
 * @param action Raw actor action.
 * @param initial Trimmed approach controls.
 * @return Physically bounded controls.
 */
inline Controls ToControls(PolicyAction const& action, InitialSettings const& initial) noexcept
{
    double const neutralThrottle = initial.throttle;
    double const throttleCommand = std::clamp(action.raw[ThrottleAction], -1.0, 1.0);
    // Piecewise-linear throttle: [-1, 0] -> [0, trim], [0, 1] -> [trim, 1].
    double throttleSpan = neutralThrottle;
    if (throttleCommand >= 0)
    {
        throttleSpan = 1.0 - neutralThrottle;
    }
    double const throttle = neutralThrottle + throttleCommand * throttleSpan;
    Controls controls{};
    controls.elevator = std::clamp(initial.elevatorTrim + action.raw[0], -1.0, 1.0);
    controls.aileron = std::clamp(action.raw[1], -1.0, 1.0);
    controls.rudder = std::clamp(action.raw[2], -1.0, 1.0);
    controls.throttle = std::clamp(throttle, 0.0, 1.0);
    controls.brake = 0.0;
    if (action.brakeActive)
    {
        controls.brake = BrakeCommand(action.raw[BrakeAction]);
    }
    if (action.gearActive && action.gearDown)
    {
        controls.gear = 1.0;
    }
    return controls;
}

} // namespace ppo::examples::flight
