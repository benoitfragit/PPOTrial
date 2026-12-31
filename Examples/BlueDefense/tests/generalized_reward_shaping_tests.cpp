// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/generalized_reward_shaping_tests.cpp
 * @brief The dense rewards of BlueDefense: pursuit, formation, safety and control effort.
 */
#include "check.hpp"
#include "generalized_reward_shaping.hpp"
#include "generalized_cooperative_reward.hpp"

#include <cmath>
#include <cstddef>
#include <string>

namespace patrol = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

namespace {
/** @brief Tolerance of the checks that do not name another one. */
constexpr float kTolerance = 1.e-4F;

patrol::GeneralizedRuntimeState MakeState(
    std::size_t const blues, std::size_t const reds)
{
    patrol::GeneralizedRuntimeState state{};
    state.counts = {blues, reds};
    for (std::size_t index = 0; index < blues; ++index)
        state.blues[index] = {0.F, 0.F, 0.F, 0.F, 0.F, true};
    for (std::size_t index = 0; index < reds; ++index)
        state.reds[index] = {90000.F, 0.F, 3.14159265F, 400.F, 0.F, true};
    state.objectiveNorth = 0.F;
    state.objectiveEast = 0.F;
    return state;
}

void TestControlEffortPenalty()
{
    patrol::Parameters parameters{};
    parameters.controlEffortWeight = 0.002F;
    Check(Near(patrol::GeneralizedControlEffortPenalty(parameters, patrol::Action{0.F, 0.F}), 0.F, 1.e-7F)
            && Near(patrol::GeneralizedControlEffortPenalty(parameters, patrol::Action{1.F, -1.F}), 0.002F, 1.e-7F)
            && Near(patrol::GeneralizedControlEffortPenalty(parameters, patrol::Action{0.5F, -0.5F}), 0.001F, 1.e-7F)
            && Near(patrol::GeneralizedControlEffortPenalty(parameters, patrol::Action{2.F, -3.F}), 0.002F, 1.e-7F),
        "the control effort follows the size of the commands, up to its weight");
    parameters.controlEffortWeight = 0.F;
    Check(Near(patrol::GeneralizedControlEffortPenalty(parameters, patrol::Action{1.F, 1.F}), 0.F, 1.e-7F),
        "the control effort costs nothing without a weight");
}

void TestWedgeReference()
{
    patrol::Parameters parameters{};
    auto const roles = patrol::BlueTeamRoles::Create(2U, 0U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    auto state = MakeState(2U, 0U);
    state.blues[0] = {5000.F, -2000.F, 1.25F, 450.F, 0.F, true};
    auto const offset = patrol::EvaluateFormationOffset(
        0U, parameters.geometry.separationDistance,
        parameters.geometry.separationAngle);
    float const cosHeading = std::cos(state.blues[0].heading);
    float const sinHeading = std::sin(state.blues[0].heading);
    float const inside = static_cast<float>(parameters.geometry.direction)
        * offset.inwardMeters;
    state.blues[1].north = state.blues[0].north
        + offset.longitudinalMeters * cosHeading - inside * sinHeading;
    state.blues[1].east = state.blues[0].east
        + offset.longitudinalMeters * sinHeading + inside * cosHeading;
    std::array<patrol::GeneralizedObservation,
               patrol::TeamCapacity::MaximumBlueMobiles> observations{};
    Check(patrol::BuildGeneralizedObservations(parameters, state, *roles, observations,
                patrol::ComputePatrolTargets(parameters, state, *roles)),
        "the team can be observed");
    std::size_t const offsetInObservation =
        patrol::GeneralizedObservationLayout::PatrolOffset;
    Check(Near(patrol::GeneralizedFormationQuality(parameters, state, *roles, 1U), 1.F, kTolerance)
            && Near(observations[1].values[offsetInObservation + 7U], 1.F, kTolerance)
            && Near(observations[1].values[offsetInObservation + 8U], 1.F, kTolerance),
        "a teammate on its slot has the best quality, and observes it");
}

void TestPursuit()
{
    patrol::Parameters parameters{};
    auto before = MakeState(3U, 2U);
    before.reds[0].north = 75000.F;
    before.reds[1].north = 120000.F;
    auto approaching = before;
    approaching.blues[0].north += 80.F;
    approaching.blues[1].north += 80.F;
    approaching.blues[2].north += 80.F;
    auto withdrawing = before;
    withdrawing.blues[0].north -= 80.F;
    withdrawing.blues[1].north -= 80.F;
    withdrawing.blues[2].north -= 80.F;
    auto redOnly = before;
    redOnly.reds[0].north -= 80.F;
    redOnly.reds[1].north -= 80.F;
    Check(patrol::GeneralizedPursuitProgress(parameters, before, approaching) > 0.F
            && patrol::GeneralizedPursuitProgress(parameters, before, withdrawing) < 0.F
            && Near(patrol::GeneralizedPursuitProgress(parameters, before, redOnly), 0.F, kTolerance)
            && Near(patrol::GeneralizedPursuitProgress(parameters, MakeState(1U, 0U), MakeState(1U, 0U)), 0.F,
                kTolerance),
        "only a blue that closes on a red earns progress");
}

void TestCooperation()
{
    patrol::Parameters parameters{};
    auto noRed = MakeState(2U, 0U);
    auto farRed = MakeState(2U, 1U);
    farRed.reds[0].north = 250000.F;
    auto objectiveThreat = farRed;
    objectiveThreat.reds[0].north = 90000.F;
    auto closeRed = farRed;
    closeRed.reds[0].north = 20000.F;
    Check(Near(patrol::GeneralizedCooperationWeight(parameters, noRed), 1.F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, farRed), 1.F, kTolerance)
            && patrol::GeneralizedCooperationWeight(parameters, closeRed) > 0.F
            && patrol::GeneralizedCooperationWeight(parameters, closeRed) < 1.F
            && Near(patrol::GeneralizedEngagementWeight(parameters, noRed), 0.F, kTolerance)
            && Near(patrol::GeneralizedEngagementWeight(parameters, farRed), 0.F, kTolerance)
            && patrol::GeneralizedEngagementWeight(parameters, closeRed) > 0.F
            && patrol::GeneralizedEngagementWeight(parameters, objectiveThreat) > 0.F,
        "the cooperation gives way to the fight when a red is near the team or the objective");
}
/**
 * @brief Check multi-Red geometry without changing single-Red engagement.
 */
void TestCooperationWithDispersedReds()
{
    patrol::Parameters parameters{};
    auto oneRed = MakeState(2U, 1U);
    oneRed.reds[0].north = 10000.F;
    auto twoGrouped = MakeState(2U, 2U);
    twoGrouped.reds[0].north = 10000.F;
    twoGrouped.reds[1].north = 10000.F;
    auto twoDispersed = twoGrouped;
    twoDispersed.reds[1].north = 25000.F;
    auto threeDispersed = MakeState(2U, 3U);
    threeDispersed.reds[0].north = 10000.F;
    threeDispersed.reds[1].north = 17500.F;
    threeDispersed.reds[2].north = 25000.F;
    auto threeWidelyDispersed = threeDispersed;
    threeWidelyDispersed.reds[2].north = 40000.F;
    auto inactiveThird = threeDispersed;
    inactiveThird.reds[2].north = 900000.F;
    inactiveThird.reds[2].available = false;
    auto noEngagement = MakeState(2U, 2U);
    noEngagement.reds[0].north = 250000.F;
    noEngagement.reds[1].north = 320000.F;
    auto partiallyEngaged = MakeState(2U, 2U);
    partiallyEngaged.reds[0].north = 45000.F;
    partiallyEngaged.reds[1].north = 60000.F;
    // Heading away from the objective isolates the exact E=0.5 range case.
    partiallyEngaged.reds[0].heading = 0.F;
    partiallyEngaged.reds[1].heading = 0.F;

    float const halfEngagement = patrol::GeneralizedEngagementWeight(
        parameters, partiallyEngaged);
    float const halfExpected = std::pow(1.F - 0.75F * halfEngagement,
                                       1.F + 0.5F * halfEngagement);
    float const inactiveDispersion = patrol::GeneralizedRedDispersion(
        parameters, inactiveThird);
    float const inactiveExpected = std::pow(
        0.25F, 1.F + inactiveDispersion);
    Check(Near(patrol::GeneralizedCooperationWeight(parameters, oneRed), 0.25F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, twoGrouped), 0.25F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, twoDispersed), 0.125F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, threeDispersed), 0.125F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, threeWidelyDispersed), 0.0625F, kTolerance)
            && Near(inactiveDispersion, 0.25F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, inactiveThird), inactiveExpected, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, noEngagement), 1.F, kTolerance)
            && Near(halfEngagement, 0.5F, kTolerance)
            && Near(patrol::GeneralizedCooperationWeight(parameters, partiallyEngaged), halfExpected, kTolerance)
            && Near(patrol::GeneralizedRedDispersion(parameters, MakeState(2U, 0U)), 0.F, kTolerance),
        "the cooperation weighs less when the reds that are present are far from each other");
}

void TestFormationAndLowSpeed()
{
    patrol::Parameters parameters{};
    auto const roles = patrol::BlueTeamRoles::Create(2U, 0U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    auto before = MakeState(2U, 0U);
    before.blues[0] = {0.F, 0.F, 0.F, parameters.cruiseSpeed, 0.F, true};
    patrol::FormationOffset const slot = patrol::EvaluateFormationOffset(
        0U, parameters.geometry.separationDistance,
        parameters.geometry.separationAngle);
    before.blues[1] = {
        slot.longitudinalMeters + 2000.F,
        static_cast<float>(parameters.geometry.direction) * slot.inwardMeters,
        0.F, parameters.cruiseSpeed, 0.F, true};
    auto closer = before;
    closer.blues[1].north -= 1000.F;
    Check(Near(patrol::GeneralizedFormationProgressReward(parameters, before, before, *roles, 1U), 0.F, kTolerance)
            && patrol::GeneralizedFormationProgressReward(parameters, before, closer, *roles, 1U) > 0.F
            && patrol::GeneralizedFormationProgressReward(parameters, closer, before, *roles, 1U) < 0.F,
        "closing on the formation slot pays, leaving it costs and staying earns nothing");
    auto leaderLost = closer;
    leaderLost.blues[0].available = false;
    Check(Near(patrol::GeneralizedFormationProgressReward(parameters, before, leaderLost, *roles, 1U), 0.F, kTolerance),
        "the loss of the leader gives no formation progress");
    auto teammateLost = closer;
    teammateLost.blues[1].available = false;
    Check(Near(patrol::GeneralizedFormationProgressReward(parameters, before, teammateLost, *roles, 1U), 0.F,
                kTolerance),
        "the loss of a teammate gives it no formation progress");

    patrol::Mobile mobile{0.F, 0.F, 0.F,
                          parameters.cruiseSpeed, 0.F, true};
    float const cruiseRisk = patrol::GeneralizedLowSpeedRisk(
        parameters, mobile);
    mobile.speed = 0.2F * parameters.cruiseSpeed;
    float const cautionRisk = patrol::GeneralizedLowSpeedRisk(
        parameters, mobile);
    mobile.speed = 0.F;
    float const zeroRisk = patrol::GeneralizedLowSpeedRisk(
        parameters, mobile);
    mobile.available = false;
    auto beforeLoss = mobile;
    beforeLoss.available = true;
    beforeLoss.speed = 0.1F * parameters.cruiseSpeed;
    float const fatalPenalty = patrol::GeneralizedLowSpeedTransitionPenalty(
        parameters, beforeLoss, mobile);
    float const maskedPenalty = patrol::GeneralizedLowSpeedTransitionPenalty(
        parameters, mobile, mobile);
    Check(fatalPenalty > 0.F && Near(maskedPenalty, 0.F, kTolerance) && Near(cruiseRisk, 0.F, kTolerance)
            && cautionRisk > 0.F && cautionRisk < 1.F && Near(zeroRisk, 1.F, kTolerance)
            && Near(patrol::GeneralizedLowSpeedRisk(parameters, mobile), 0.F, kTolerance),
        "only a blue below the caution speed takes a risk, also in the step that loses it");
}

void TestSafetyRisks()
{
    patrol::Parameters parameters{};
    auto state = MakeState(2U, 0U);
    state.blues[0] = {0.F, 0.F, 0.F, 500.F, 0.F, true};
    state.blues[1] = {5000.F, 0.F, patrol::kPi, 500.F, 0.F, true};
    float const approaching = patrol::GeneralizedBlueSeparationRisk(
        parameters, state, 0U);
    state.blues[1].heading = 0.F;
    Check(approaching > 0.F && Near(patrol::GeneralizedBlueSeparationRisk(parameters, state, 0U), 0.F, kTolerance),
        "two blues that fly towards each other take a risk, and none when they fly the same way");

    // P=1/N=0 and dead peers produce no friendly-separation penalty.
    state.blues[1].available = false;
    Check(Near(patrol::GeneralizedBlueSeparationRisk(parameters, state, 0U), 0.F, kTolerance)
            && Near(patrol::GeneralizedBlueSeparationRisk(parameters, state, 1U), 0.F, kTolerance),
        "a lost blue causes no separation risk");
    auto alone = MakeState(1U, 0U);
    Check(Near(patrol::GeneralizedBlueSeparationRisk(parameters, alone, 0U), 0.F, kTolerance),
        "a blue alone has no separation risk");

    // Anticipate the soft world edge, not only the terminal hard boundary.
    alone.blues[0] = {0.F, 0.F, 0.F, 500.F, 0.F, true};
    float const inside = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    alone.blues[0].north = parameters.halfNorth - 3500.F;
    float const approach = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    alone.blues[0].north = parameters.halfNorth + 100.F;
    float const justOutside = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    alone.blues[0].north = parameters.halfNorth
        * (1.F + 0.5F * (parameters.hardBoundaryScale - 1.F));
    float const midwayOutside = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    // Approaching the hard boundary must never saturate a full step early
    // because projected position is already beyond the terminal limit.
    alone.blues[0].north = parameters.halfNorth
        * parameters.hardBoundaryScale - 1000.F;
    float const beforeTerminal = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    alone.blues[0].north = parameters.halfNorth
        * parameters.hardBoundaryScale;
    float const terminal = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    alone.blues[0].north = parameters.halfNorth
        * (parameters.hardBoundaryScale + 0.5F);
    float const beyond = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    alone.blues[0].available = false;
    float const dead = patrol::GeneralizedBoundaryRisk(
        parameters, alone.blues[0]);
    Check(Near(inside, 0.F, kTolerance) && approach > inside
            && justOutside > approach && justOutside < midwayOutside && midwayOutside < beforeTerminal
            && beforeTerminal < terminal && Near(terminal, 1.F, kTolerance) && Near(beyond, 1.F, kTolerance)
            && Near(dead, 0.F, kTolerance) && patrol::GeneralizedSafetyPenalty(justOutside, midwayOutside) < 0.5F,
        "the boundary risk grows from the edge of the world to the limit that ends the episode");
    // A sustained worst-case risk must remain below one red
    // neutralization event even over 200 steps of dense shaping.
    Check(200.F * patrol::kGeneralizedBoundaryClearanceWeight * patrol::GeneralizedSafetyPenalty(1.F, 1.F)
            < 0.25F * 2.F,
        "200 steps at the limit of the world cost less than the neutralization of a red pays");

    // Red-zone band: 1.75 NEZ caution / 1.10 NEZ physical danger.
    float const nearFacing = patrol::GeneralizedRestrictedZoneProximityRisk(
        1400.F, 1000.F, 1.F);
    float const nearReceding = patrol::GeneralizedRestrictedZoneProximityRisk(
        1400.F, 1000.F, -1.F);
    Check(Near(patrol::GeneralizedRestrictedZoneProximityRisk(2000.F, 1000.F, 1.F), 0.F, kTolerance)
            && Near(patrol::GeneralizedRestrictedZoneProximityRisk(1000.F, 1000.F, -1.F), 1.F, kTolerance)
            && nearFacing > nearReceding && nearReceding > 0.F
            && Near(patrol::GeneralizedRestrictedZoneProximityRisk(1500.F, 0.F, 1.F), 0.F, kTolerance),
        "the risk of a red zone depends on the distance and on the heading");

    Check(Near(patrol::GeneralizedSafetyPenalty(0.F, 0.F), 0.F, kTolerance)
            && patrol::GeneralizedSafetyPenalty(0.1F, 0.9F) > patrol::GeneralizedSafetyPenalty(0.9F, 0.1F)
            && patrol::GeneralizedSafetyPenalty(0.9F, 0.1F) > 0.F,
        "a growing risk costs more than a falling one");
}

/** @brief Observes a step with the references of its two states, as the controller does. */
bool ObserveStep(patrol::GeneralizedPatrolLapProgress& lap, patrol::Parameters const& parameters,
    patrol::GeneralizedRuntimeState const& before, patrol::GeneralizedRuntimeState const& after,
    patrol::BlueTeamRoles const& roles, patrol::PatrolNoThreatSettings const& settings)
{
    return lap.Observe(parameters, before, after, roles, settings,
        patrol::ComputePatrolTargets(parameters, before, roles, settings.lookaheadSeconds),
        patrol::ComputePatrolTargets(parameters, after, roles, settings.lookaheadSeconds));
}

/**
 * @brief Pvs0 leader laps require progress, position, speed and heading.
 */
void TestNoThreatPatrolLap()
{
    patrol::Parameters parameters{};
    parameters.cruiseSpeed = 300.F;
    parameters.maxSpeed = 750.F;
    auto roles = patrol::BlueTeamRoles::Create(1U, 0U);
    Check(roles.has_value(), "a blue alone leads");
    patrol::PatrolNoThreatSettings settings{};
    settings.enabled = true;
    settings.stepRewardScale = 0.0005F;
    auto previous = MakeState(1U, 0U);
    auto next = previous;
    patrol::GeneralizedPatrolLapProgress lap{};
    float const circuit = patrol::CircuitLength(parameters.geometry);
    constexpr std::size_t segments = 2000U;
    float const step = circuit / static_cast<float>(segments);
    bool completed = false;
    for (std::size_t index = 0U; index < segments; ++index)
    {
        auto const from = patrol::EvaluatePatrolCurve(
            parameters.geometry, 1000.F + step * static_cast<float>(index));
        auto const to = patrol::EvaluatePatrolCurve(
            parameters.geometry, 1000.F + step * static_cast<float>(index + 1U));
        previous.blues[0] = {from.north, from.east, from.heading,
                             parameters.cruiseSpeed, 0.F, true};
        next.blues[0] = {to.north, to.east, to.heading,
                         parameters.cruiseSpeed, 0.F, true};
        completed = ObserveStep(lap, parameters, previous, next, *roles, settings);
        Check(completed == (index + 1U == segments),
            "the lap is complete at its last step only (step " + std::to_string(index + 1U) + " of "
                + std::to_string(segments) + ")");
    }
    Check(completed && lap.Completed(), "the lap stays complete after its last step");

    // A stationary leader cannot earn another lap, even on the curve.
    lap.Reset();
    Check(!ObserveStep(lap, parameters, next, next, *roles, settings) && !lap.Completed(),
        "a leader that does not move completes no other lap");
    // The shaping must retain a recovery gradient far beyond tolerance.
    patrol::GeneralizedPatrolError const moderatelyOff{2.F, 0.F, 0.F};
    patrol::GeneralizedPatrolError const severelyOff{6.F, 0.F, 0.F};
    Check(moderatelyOff.BoundedCost() < severelyOff.BoundedCost() && severelyOff.BoundedCost() < 1.F,
        "the cost of an error grows with the error and stays below 1");
    auto stopped = next;
    stopped.blues[0].speed = 0.F;
    Check(!patrol::GeneralizedNoThreatError(stopped, patrol::ComputePatrolTargets(parameters, stopped, *roles)[0U],
                0U, settings).InTolerance(),
        "a blue without speed is out of the tolerances");
}

/** @brief Follower slots use projected racetrack, never a drifting leader. */
void TestProjectedWedgeAndInactiveRedMask()
{
    patrol::Parameters parameters{};
    parameters.cruiseSpeed = 300.F;
    parameters.maxSpeed = 750.F;
    patrol::PatrolNoThreatSettings settings{};
    settings.enabled = true;
    auto roles = patrol::BlueTeamRoles::Create(2U, 0U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    auto state = MakeState(2U, 1U);
    state.reds[0].available = false; // Delayed activation.
    Check(!patrol::GeneralizedHasActiveRed(state), "a red that is still to come is not active");

    auto const leader = patrol::EvaluatePatrolCurve(
        parameters.geometry, 2000.F);
    state.blues[0] = {leader.north + 4000.F, leader.east,
                      leader.heading, parameters.cruiseSpeed, 0.F, true};
    auto const target = patrol::ComputePatrolTargets(
        parameters, state, *roles)[1U];
    state.blues[1] = {target.pose.north, target.pose.east,
        target.pose.heading, target.speed, 0.F, true};

    std::array<patrol::GeneralizedObservation,
               patrol::TeamCapacity::MaximumBlueMobiles> projected{};
    auto const targets = patrol::ComputePatrolTargets(parameters, state, *roles);
    Check(patrol::BuildGeneralizedObservations(parameters, state, *roles, projected, targets),
        "the team can be observed");
    std::size_t const index = patrol::GeneralizedObservationLayout::PatrolOffset;
    Check(Near(projected[1].values[index],
                (targets[1].guidancePose.north - state.blues[1].north) / (2.F * parameters.halfNorth), kTolerance)
            && Near(projected[1].values[index + 7U], 1.F, kTolerance)
            && patrol::GeneralizedNoThreatError(state, targets[1], 1U, settings).InTolerance()
            && !patrol::GeneralizedNoThreatError(state, targets[0], 0U, settings).InTolerance(),
        "the teammate observes its slot on the track, even when the leader is off the track");

    // On a turn, a wedge slot has its own tangent and speed.
    auto const turn = patrol::EvaluatePatrolCurve(
        parameters.geometry,
        parameters.geometry.length - parameters.geometry.width
            + 0.25F * patrol::kPatrolPi * parameters.geometry.width);
    state.blues[0] = {turn.north, turn.east, turn.heading,
                      parameters.cruiseSpeed, 0.F, true};
    auto const turningTarget = patrol::ComputePatrolTargets(
        parameters, state, *roles)[1U];
    Check(!Near(turningTarget.speed, parameters.cruiseSpeed, 1.F),
        "in a bend, the slot of the teammate has its own speed");

    state.reds[0].available = true;
    Check(patrol::GeneralizedHasActiveRed(state), "a red that is present is active");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense reward shaping", [] {
        TestWedgeReference();
        TestPursuit();
        TestCooperation();
        TestCooperationWithDispersedReds();
        TestControlEffortPenalty();
        TestSafetyRisks();
        TestFormationAndLowSpeed();
        TestNoThreatPatrolLap();
        TestProjectedWedgeAndInactiveRedMask();
    });
}
