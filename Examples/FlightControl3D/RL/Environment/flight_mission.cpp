// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_mission.cpp
 * @brief Implementation of the substep state machine and of the per-substep shaping.
 *
 * Order of one substep (it matters for the rewards):
 * 1. potentials Phi(s) of the state before the substep;
 * 2. guidance and contact detection on the state after the substep, first contact recorded;
 * 3. crash rules, else envelope timeout, else the running Direction cost, the route gates,
 *    the touchdown, the rollout and the time limit;
 * 4. potentials Phi(s') after the outcome update (zero if absorbing), then the shaping
 *    gamma_sub * Phi(s') - Phi(s) is added to each channel.
 *
 * Why this order: Phi(s) must be evaluated before the mission changes (phase, route gate),
 * Phi(s') after, so a gate or a touchdown is one step of the potential from s to s'.
 *
 * Read next: flight_landing.cpp (contact rules), flight_reward.cpp (formulas).
 */
#include "flight_mission.hpp"
#include "flight_landing.hpp"
#include "flight_reward.hpp"
#include <algorithm>

namespace ppo::examples::flight {
namespace {
/** @brief Unweighted value of the Crash event; its weight is non-positive. */
constexpr double CrashEventValue = 1.0;

/** @brief Stores the weighted value of a channel for this substep. */
void SetReward(StepResult& result, Config const& config, Reward channel, double value) noexcept
{
    result.rewards[static_cast<std::size_t>(channel)] = Weight(config.reward, channel) * value;
}

/** @brief Records where and how the first ground contact happened, once per episode. */
void RecordFirstContact(Config const& config, MissionState& mission, AircraftState const& before,
    AircraftState const& after, Guidance const& guidance) noexcept
{
    if (mission.contactAttempted || !IsFinite(after))
    {
        return;
    }
    mission.contactAttempted = true;
    mission.firstWheelContact = after.weightOnWheels;
    // The contact point is the first wheel on the ground, or the CG without wheel data.
    auto contactPoint = after.position;
    if (after.wheelDataValid)
    {
        for (auto const& wheel : after.wheels)
        {
            if (wheel.onGround)
            {
                contactPoint = wheel.point;
                break;
            }
        }
    }
    auto const local = DeckCoordinates(config.runway, contactPoint);
    mission.touchdownFromThreshold = local.north;
    mission.touchdownCrossMeters = local.east;
    // Sink: worst of before and after, since the solver may already have stopped the descent in
    // "after". Speed: the value after the substep only.
    auto const velocityBefore = DeckRelativeVelocity(config.runway, before.velocity);
    mission.touchdownSinkMps = std::max(-velocityBefore.up, -guidance.relativeVelocity.up);
    mission.touchdownSpeedMps = std::hypot(guidance.relativeVelocity.north, guidance.relativeVelocity.east);
    mission.touchdownGearPosition = after.gearPosition;
}

/** @brief Crash rules: invalid state, unsafe or off-surface contact, or leaving the runway while rolling. */
bool Crashed(Config const& config, MissionState const& mission, AircraftState const& before,
    AircraftState const& after, Guidance const& guidance, bool contact) noexcept
{
    if (!IsFinite(before) || !IsFinite(after))
    {
        return true;
    }
    // "contact" is also true on every rolling substep, so these rules guard the rollout too.
    bool const onSurface = OnLandingSurface(config.runway, guidance.along, guidance.cross)
        && WheelsInside(config, after);
    // Landing before the last route gate is a shortcut, never a completed mission.
    bool const routeIncomplete = mission.nextGate < mission.route.count;
    if (contact && (!onSurface || !LandingSafe(config, before, after) || !after.weightOnWheels
        || routeIncomplete))
    {
        return true;
    }
    return mission.phase == Phase::Rollout && !onSurface;
}

/** @brief Converts the first safe contact into the rollout phase and pays the touchdown reward. */
void Touchdown(Config const& config, MissionState& mission, StepResult& result) noexcept
{
    // Both factors are frozen here: the quality scales Touchdown now, the area factor Stop later.
    mission.touchedDown = true;
    mission.touchdownQuality = TouchdownQuality(config, mission);
    mission.landingAreaFactor = LandingRewardFactor(config.runway, mission.touchdownFromThreshold,
        mission.touchdownCrossMeters);
    mission.phase = Phase::Rollout;
    SetReward(result, config, Reward::Touchdown, mission.touchdownQuality);
}

/** @brief Tracks the ground roll and ends the episode after a confirmed stop. */
void Rollout(Config const& config, MissionState& mission, AircraftState const& before,
    AircraftState const& after, Guidance const& guidance, StepResult& result) noexcept
{
    double const dt = config.mission.physicsDt;
    // The previous position is taken in the deck frame of the previous substep, so a moving
    // deck carrying a stopped aircraft adds no ground roll.
    auto const deckDisplacement = Scale(config.runway.velocity, dt);
    auto const previous = DeckCoordinates(config.runway, Add(before.position, deckDisplacement));
    mission.groundRoll += std::hypot(guidance.along - previous.north, guidance.cross - previous.east);
    double const groundSpeed = std::hypot(guidance.relativeVelocity.north, guidance.relativeVelocity.east);
    // The stop timer accumulates only while every wheel is down below the
    // stopped speed; any movement or bounce restarts it.
    bool const stopped = AllWheelsDown(after) && groundSpeed <= config.mission.stoppedSpeed;
    if (stopped)
    {
        mission.stoppedSeconds = mission.stoppedSeconds + dt;
    }
    else
    {
        mission.stoppedSeconds = 0;
    }
    if (mission.stoppedSeconds < config.mission.stoppedHoldSeconds)
    {
        return;
    }
    mission.stopFromThreshold = guidance.along;
    mission.outcome = Outcome::Stopped;
    SetReward(result, config, Reward::Stop, mission.landingAreaFactor);
}

/** @brief Moves past every route gate the aircraft has passed; at most route.count iterations. */
void AdvanceRoute(MissionState& mission, Guidance const& guidance) noexcept
{
    while (mission.nextGate < mission.route.count
        && GatePassed(mission.route, mission.nextGate, guidance.along, guidance.cross))
    {
        ++mission.nextGate;
    }
}

/**
 * @brief Running cost, route progress, touchdown, rollout and time limit of a substep that
 *        neither crashed nor left the envelope.
 */
void AdvanceNominal(Config const& config, MissionState& mission, AircraftState const& before,
    AircraftState const& after, Guidance const& guidance, bool contact, StepResult& result) noexcept
{
    double const dt = config.mission.physicsDt;
    if (mission.phase == Phase::Approach)
    {
        // The cost follows the command of the state reached, then the route advances,
        // so the potentials Phi(s') below already see the next gate.
        SetReward(result, config, Reward::Direction, DirectionCost(guidance, dt));
        AdvanceRoute(mission, guidance);
    }
    if (contact && !mission.touchedDown)
    {
        Touchdown(config, mission, result);
    }
    if (mission.phase == Phase::Rollout)
    {
        Rollout(config, mission, before, after, guidance, result);
    }
    bool const timeElapsed = static_cast<double>(mission.steps) * dt >= config.mission.maxSeconds;
    if (mission.outcome == Outcome::Flying && timeElapsed)
    {
        mission.outcome = Outcome::Timeout;
    }
}

/**
 * @brief Adds the potential-based shaping of one substep to every channel.
 *
 * F = gamma_sub * Phi(s') - Phi(s), with gamma_sub = gamma^(1 / actionSubsteps) so that
 * the substep terms of one action telescope to gamma * Phi(s_next) - Phi(s_now) once the
 * environment discounts them inside the action. A terminal state has zero potential; a
 * truncated Timeout keeps its potential for the critic bootstrap.
 */
void AddShaping(Config const& config, MissionState const& mission, AircraftState const& after,
    std::array<double, RewardCount> const& previousPotentials, StepResult& result) noexcept
{
    double const gammaSub = std::pow(config.training.gamma, 1.0
        / static_cast<double>(config.mission.actionSubsteps));
    auto const potentials = ShapingPotentials(config, mission, after);
    // Non-potential channels have a zero potential, so the loop leaves them unchanged.
    for (std::size_t channel = 0; channel < RewardCount; ++channel)
    {
        result.rewards[channel] += gammaSub * potentials[channel] - previousPotentials[channel];
    }
}
} // namespace

StepResult AdvanceMission(Config const& config, MissionState& mission, AircraftState const& before,
    AircraftState const& after, CrashDiagnostic* crashDiagnostic) noexcept
{
    // On a static deck the state before the substep is evaluated with the same runway pose.
    auto const previousPotentials = ShapingPotentials(config, mission, before);
    return AdvanceMission(config, mission, before, after, previousPotentials, crashDiagnostic);
}

StepResult AdvanceMission(Config const& config, MissionState& mission, AircraftState const& before,
    AircraftState const& after, std::array<double, RewardCount> const& previousPotentials,
    CrashDiagnostic* crashDiagnostic) noexcept
{
    StepResult result{};
    // After a boundary the mission is frozen: only the flags are reported.
    if (mission.outcome != Outcome::Flying)
    {
        result.terminated = mission.outcome != Outcome::Timeout;
        result.truncated = mission.outcome == Outcome::Timeout;
        return result;
    }
    // Contact is recorded before the crash rules so that a fatal first contact keeps its
    // measurements. A crash takes precedence over the envelope timeout.
    ++mission.steps;
    auto const guidance = Guide(config, mission, after);
    bool const contact = ContactDetected(config, after);
    if (contact)
    {
        RecordFirstContact(config, mission, before, after, guidance);
    }
    bool const outsideLimits = guidance.distance > config.mission.maxDistanceMeters
        || guidance.height > config.mission.maxAltitudeMeters;
    if (Crashed(config, mission, before, after, guidance, contact))
    {
        if (crashDiagnostic)
        {
            *crashDiagnostic = DiagnoseCrash(config, mission, before, after, contact);
        }
        mission.outcome = Outcome::Crash;
        SetReward(result, config, Reward::Crash, CrashEventValue);
    }
    else if (outsideLimits)
    {
        mission.outcome = Outcome::Timeout;
    }
    else
    {
        AdvanceNominal(config, mission, before, after, guidance, contact, result);
    }
    AddShaping(config, mission, after, previousPotentials, result);
    for (double const reward : result.rewards)
    {
        result.reward += reward;
    }
    result.terminated = mission.outcome == Outcome::Crash || mission.outcome == Outcome::Stopped;
    result.truncated = mission.outcome == Outcome::Timeout;
    return result;
}
} // namespace ppo::examples::flight
