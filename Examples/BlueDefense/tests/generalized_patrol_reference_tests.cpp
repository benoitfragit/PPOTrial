// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/** @file
 * @brief Deterministic patrol references, physical laps and reward regressions.
 */
#include "check.hpp"
#include "generalized_reward_shaping.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <string>

namespace blue = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
namespace {
/** @brief Tolerance of the checks that do not name another one. */
constexpr float kTolerance = 0.02F;

blue::Parameters Parameters()
{
    blue::Parameters parameters{};
    parameters.cruiseSpeed = 300.F;
    parameters.maxSpeed = 750.F;
    parameters.geometry.length = 40000.F;
    parameters.geometry.width = 16000.F;
    parameters.geometry.separationDistance = 2800.F;
    parameters.geometry.separationAngle = 0.55F;
    return parameters;
}

blue::GeneralizedRuntimeState OnTargets(
    blue::Parameters const& parameters, blue::BlueTeamRoles const& roles,
    float const arc)
{
    blue::GeneralizedRuntimeState state{};
    state.counts = {roles.ActiveBlueCount(), 0U};
    auto const pose = blue::EvaluatePatrolCurve(parameters.geometry, arc);
    for (std::size_t index = 0U; index < state.counts.blueMobiles; ++index)
        state.blues[index] = {pose.north, pose.east, pose.heading,
            parameters.cruiseSpeed, 0.F, true};
    auto const targets = blue::ComputePatrolTargets(parameters, state, roles);
    for (std::size_t index = 0U; index < state.counts.blueMobiles; ++index)
    {
        auto const& target = targets[index];
        state.blues[index] = {target.pose.north, target.pose.east,
            target.pose.heading, target.speed, 0.F, true};
    }
    return state;
}

void TestReferences()
{
    auto parameters = Parameters();
    for (int direction : {-1, 1})
    {
        parameters.geometry.direction = direction;
        for (std::size_t count : {1U, 2U, 3U, 9U})
        {
            auto const roles = *blue::BlueTeamRoles::Create(count, count - 1U);
            for (float phase : {0.05F, 0.27F, 0.51F, 0.79F})
            {
                std::string const where = " (direction " + std::to_string(direction) + ", " + std::to_string(count)
                    + " blues, phase " + std::to_string(phase) + ")";
                float const arc = phase * blue::CircuitLength(parameters.geometry);
                auto state = OnTargets(parameters, roles, arc);
                auto const targets = blue::ComputePatrolTargets(parameters, state, roles);
                std::array<blue::GeneralizedObservation, 9> observations{};
                Check(blue::BuildGeneralizedObservations(parameters, state, roles, observations, targets),
                    "the team can be observed" + where);
                for (std::size_t index = 0U; index < count; ++index)
                {
                    auto const& target = targets[index];
                    Check(target.valid && std::isfinite(target.speed)
                            && blue::GeneralizedNoThreatError(state, target, index, {}).InTolerance(),
                        "blue_" + std::to_string(index + 1U) + " starts on its reference, within the tolerances"
                            + where);
                    auto const offset = blue::GeneralizedObservationLayout::PatrolOffset;
                    Check(Near(observations[index].values[offset + 7U], 1.F, kTolerance)
                            && Near(observations[index].values[offset],
                                (target.guidancePose.north - state.blues[index].north)
                                    / (2.F * parameters.halfNorth), kTolerance),
                        "blue_" + std::to_string(index + 1U) + " observes its reference" + where);
                    if (index != roles.LeaderPhysicalIndex())
                    {
                        auto const slot = roles.Assignment(index)->formationSlot;
                        auto const from = blue::EvaluateFormationPose(parameters.geometry,
                            blue::EvaluatePatrolCurve(parameters.geometry, arc - 2.F), slot);
                        auto const to = blue::EvaluateFormationPose(parameters.geometry,
                            blue::EvaluatePatrolCurve(parameters.geometry, arc + 2.F), slot);
                        float const northVelocity = (to.north - from.north)
                            * parameters.cruiseSpeed / 4.F;
                        float const eastVelocity = (to.east - from.east)
                            * parameters.cruiseSpeed / 4.F;
                        Check(Near(target.speed * std::cos(target.pose.heading), northVelocity, 0.7F)
                                && Near(target.speed * std::sin(target.pose.heading), eastVelocity, 0.7F),
                            "the reference of blue_" + std::to_string(index + 1U) + " has the speed of its own path"
                                + where);
                    }
                }
                for (std::size_t index = count; index < 9U; ++index)
                    Check(!targets[index].valid, "there is no reference beyond the team" + where);
                // Availability and priority are independent: a distant active
                // red leaves the reference intact; delayed reds remain masked.
                state.counts.redMobiles = 1U;
                state.reds[0] = {250000.F, 250000.F, 0.F, 300.F, 0.F, true};
                Check(Near(blue::GeneralizedEngagementWeight(parameters, state), 0.F, kTolerance),
                    "a distant red does not start the combat" + where);
                auto const distant = blue::ComputePatrolTargets(parameters, state, roles);
                Check(Near(distant[0].pose.north, targets[0].pose.north, kTolerance),
                    "a distant red does not move the references" + where);
                state.reds[0].north = state.blues[0].north;
                state.reds[0].east = state.blues[0].east;
                Check(blue::GeneralizedEngagementWeight(parameters, state) >= 0.99F,
                    "a red among the blues starts the combat" + where);
                state.reds[0].available = false;
                state.blues[roles.LeaderPhysicalIndex()].available = false;
                auto const lost = blue::ComputePatrolTargets(parameters, state, roles);
                Check(blue::BuildGeneralizedObservations(parameters, state, roles, observations, lost),
                    "the team can be observed without its leader" + where);
                for (std::size_t index = 0U; index < count; ++index)
                {
                    Check(!lost[index].valid, "without its leader, the team has no reference" + where);
                    for (std::size_t feature = 0U; feature < 8U; ++feature)
                        Check(observations[index].values[
                                blue::GeneralizedObservationLayout::PatrolOffset + feature] == 0.F,
                            "without a reference, the patrol features of blue_" + std::to_string(index + 1U)
                                + " are 0" + where);
                }
            }
        }
    }
    auto state = OnTargets(parameters, *blue::BlueTeamRoles::Create(1U, 0U), 0.F);
    state.blues[0].north = std::numeric_limits<float>::quiet_NaN();
    Check(!blue::ComputePatrolTargets(parameters, state, *blue::BlueTeamRoles::Create(1U, 0U))[0].valid,
        "a blue whose position is not a number has no reference");
}

void TestFeasibility()
{
    auto parameters = Parameters();
    blue::PatrolGeometrySettings settings{};
    blue::PatrolSamplingConstraints constraints{parameters.halfNorth,
        parameters.halfEast, 300.F, 0.8F, 1000.F, 2500.F, 750.F};
    for (std::size_t count : {1U, 2U, 3U, 9U})
    {
        Check(blue::GeneralizedFormationCircuitFeasible(parameters.geometry, settings, constraints, count),
            "the circuit suits " + std::to_string(count) + " blues");
        for (std::size_t sample = 0U; sample < 1024U; ++sample)
            Check(blue::GeneralizedFormationFitsBounds(parameters.geometry, settings, constraints, count,
                        blue::CircuitLength(parameters.geometry) * sample / 1024.F),
                "the wedge of " + std::to_string(count) + " blues stays in the world all along the circuit");
    }
    for (std::size_t count : {1U, 2U, 3U, 9U})
        for (unsigned seed = 0U; seed < 64U; ++seed)
        {
            std::mt19937 rng{seed};
            Check(blue::SampleGeneralizedPatrolStart(settings, constraints, count, rng).has_value(),
                "the seed " + std::to_string(seed) + " gives a start to " + std::to_string(count) + " blues");
        }
    auto impossible = parameters.geometry;
    impossible.separationDistance = 6000.F;
    impossible.separationAngle = 11.F * blue::kPatrolPi / 180.F;
    Check(!blue::GeneralizedFormationCircuitFeasible(impossible, settings, constraints, 3U),
        "a wedge whose two sides are too close is refused");
    constraints.maximumSpeed = 310.F;
    Check(!blue::GeneralizedFormationCircuitFeasible(parameters.geometry, settings, constraints, 9U),
        "a circuit whose outer slots fly faster than the blues is refused");
}

/** @brief Observes a step with the references of its two states, as the controller does. */
bool ObserveStep(blue::GeneralizedPatrolLapProgress& lap, blue::Parameters const& parameters,
    blue::GeneralizedRuntimeState const& before, blue::GeneralizedRuntimeState const& after,
    blue::BlueTeamRoles const& roles, blue::PatrolNoThreatSettings const& settings)
{
    return lap.Observe(parameters, before, after, roles, settings,
        blue::ComputePatrolTargets(parameters, before, roles, settings.lookaheadSeconds),
        blue::ComputePatrolTargets(parameters, after, roles, settings.lookaheadSeconds));
}

void TestLaps()
{
    auto parameters = Parameters();
    auto const roles = *blue::BlueTeamRoles::Create(3U, 1U);
    blue::PatrolNoThreatSettings settings{};
    settings.enabled = true;
    settings.stepRewardScale = 0.004F;
    settings.minimumQualifiedFraction = 0.95F;
    auto before = OnTargets(parameters, roles, 2000.F);
    auto after = OnTargets(parameters, roles, 2060.F);
    blue::GeneralizedPatrolLapProgress lap{};
    constexpr std::size_t segments = 2000U;
    float const circuit = blue::CircuitLength(parameters.geometry);
    // A brief speed transient must not erase the whole lap. A consistently
    // wrong speed must never qualify. Test both turn directions and all slots.
    for (int direction : {-1, 1})
    {
        parameters.geometry.direction = direction;
        for (bool transient : {false, true})
        {
            std::string const where = " (direction " + std::to_string(direction)
                + (transient ? ", a short stop at the start)" : ")");
            lap.Reset();
            bool completed = false;
            for (std::size_t step = 0U; step < segments; ++step)
            {
                before = OnTargets(parameters, roles, circuit * step / segments);
                after = OnTargets(parameters, roles, circuit * (step + 1U) / segments);
                if (transient && step < 20U)
                    after.blues[roles.LeaderPhysicalIndex()].speed = 0.F;
                completed = ObserveStep(lap, parameters, before, after, roles, settings);
                Check(!completed || step + 1U == segments, "the lap is not complete before its last step" + where);
            }
            Check(completed && lap.QualifiedDistanceMeters() >= 0.95F * circuit,
                "a lap flown on the track is complete, with 95 % of its length qualified" + where);
        }
    }
    lap.Reset();
    for (std::size_t step = 0U; step < segments; ++step)
    {
        before = OnTargets(parameters, roles, circuit * step / segments);
        after = OnTargets(parameters, roles, circuit * (step + 1U) / segments);
        after.blues[roles.LeaderPhysicalIndex()].speed = 0.F;
        Check(!ObserveStep(lap, parameters, before, after, roles, settings),
            "a lap flown without speed is never complete");
    }
    lap.Reset();
    before = OnTargets(parameters, roles, 1000.F);
    after = before;
    Check(!ObserveStep(lap, parameters, before, after, roles, settings),
        "a leader that does not move completes no lap");
    after.blues[0] = after.blues[1]; // unsafe separation
    Check(!ObserveStep(lap, parameters, before, after, roles, settings) && lap.DistanceMeters() == 0.F,
        "two blues at the same place give no progress");
    after.blues[1].available = false;
    Check(blue::GeneralizedNoThreatTeamLost(after, roles.LeaderPhysicalIndex())
            && !ObserveStep(lap, parameters, before, after, roles, settings),
        "the loss of the leader loses the patrol, and completes no lap");
    after.counts.redMobiles = 1U;
    Check(!blue::GeneralizedNoThreatTeamLost(after, roles.LeaderPhysicalIndex()),
        "with a red, the loss of the leader does not lose the team");
}

/** @brief Convergence uses flight-step scales, not global-world distances. */
void TestConvergenceAndSingleRed()
{
    auto parameters = Parameters();
    blue::PatrolNoThreatSettings settings{};
    settings.stepRewardScale = 0.004F;
    for (int direction : {-1, 1})
    {
        parameters.geometry.direction = direction;
        for (std::size_t count : {1U, 3U})
        {
            auto const roles = *blue::BlueTeamRoles::Create(count, count - 1U);
            std::string const where =
                " (direction " + std::to_string(direction) + ", " + std::to_string(count) + " blues)";
            auto const before = OnTargets(parameters, roles, 2000.F);
            auto const after = OnTargets(parameters, roles, 2060.F);
            auto const beforeTargets = blue::ComputePatrolTargets(parameters, before, roles);
            auto const afterTargets = blue::ComputePatrolTargets(parameters, after, roles);
            std::size_t const leader = roles.LeaderPhysicalIndex();
            float const perfect = blue::GeneralizedUnifiedPatrolConvergenceShaping(
                parameters, before, after, beforeTargets, afterTargets, roles, leader, settings);
            // 60 m at cruise speed must have the same effective scale as
            // 2 * the single-Red progress channel (60 / 150 = 0.4).
            Check(perfect >= 0.75F && perfect <= 0.85F, "a step along the track is worth about 0.8" + where);
            // Station keeping earns nothing, a stop on the track costs, and
            // the same movement with a wrong heading is worth less.
            auto const shaping = [&](blue::GeneralizedRuntimeState const& state) {
                return blue::GeneralizedUnifiedPatrolConvergenceShaping(
                    parameters, before, state, beforeTargets,
                    blue::ComputePatrolTargets(parameters, state, roles),
                    roles, leader, settings);
            };
            auto stopped = before;
            stopped.blues[leader].speed = 0.F;
            auto misheaded = after;
            misheaded.blues[leader].heading += 0.5F * blue::kPatrolPi;
            Check(shaping(before) <= 0.F && shaping(stopped) < 0.F && shaping(misheaded) < perfect,
                "standing still earns nothing, a stop costs and a wrong heading is worth less" + where);
            auto overspeed = OnTargets(parameters, roles, 2150.F);
            overspeed.blues[leader].speed = 750.F;
            float const fastReward = blue::GeneralizedUnifiedPatrolConvergenceShaping(
                parameters, before, overspeed, beforeTargets,
                blue::ComputePatrolTargets(parameters, overspeed, roles),
                roles, leader, settings);
            Check(fastReward < perfect && fastReward < 0.75F, "flying too fast is worth less" + where);
            auto offset = before;
            float const heading = offset.blues[leader].heading;
            float const nNorth = -std::sin(heading);
            float const nEast = std::cos(heading);
            offset.blues[leader].north += 2500.F * nNorth;
            offset.blues[leader].east += 2500.F * nEast;
            auto const offsetTargets = blue::ComputePatrolTargets(parameters, offset, roles);
            auto parallel = offset;
            parallel.blues[leader].north += 60.F * std::cos(heading);
            parallel.blues[leader].east += 60.F * std::sin(heading);
            auto closer = offset;
            closer.blues[leader].north -= 50.F * nNorth;
            closer.blues[leader].east -= 50.F * nEast;
            auto farther = offset;
            farther.blues[leader].north += 50.F * nNorth;
            farther.blues[leader].east += 50.F * nEast;
            auto reward = [&](blue::GeneralizedRuntimeState const& state) {
                return blue::GeneralizedUnifiedPatrolConvergenceShaping(
                    parameters, offset, state, offsetTargets,
                    blue::ComputePatrolTargets(parameters, state, roles),
                    roles, leader, settings);
            };
            // A 2.5-km lateral offset must NOT earn a positive reward for
            // travelling parallel to the curve while never converging.
            Check(reward(parallel) <= 0.F && reward(closer) > 0.1F && reward(farther) < -0.1F,
                "closing on the track pays, leaving it costs and a parallel flight earns nothing" + where);
        }
    }
}

/** @brief Moves only the leader along its local track normal, in metres. */
void OffsetLeader(
    blue::GeneralizedRuntimeState& state, blue::BlueTeamRoles const& roles,
    float const distanceMeters) noexcept
{
    auto& leader = state.blues[roles.LeaderPhysicalIndex()];
    leader.north -= distanceMeters * std::sin(leader.heading);
    leader.east += distanceMeters * std::cos(leader.heading);
}

/** @brief Fixed guidance must preserve every legacy track measurement. */
bool SamePatrolMeasurements(
    blue::GeneralizedRuntimeState const& state,
    blue::GeneralizedPatrolTargets const& legacy,
    blue::GeneralizedPatrolTargets const& fixed,
    blue::PatrolNoThreatSettings const& settings) noexcept
{
    for (std::size_t index = 0U; index < state.counts.blueMobiles; ++index)
    {
        auto const& from = legacy[index];
        auto const& to = fixed[index];
        auto const previous = blue::GeneralizedNoThreatError(
            state, from, index, settings);
        auto const current = blue::GeneralizedNoThreatError(
            state, to, index, settings);
        if (!from.valid || !to.valid
            || !Near(from.pose.north, to.pose.north, 0.0001F)
            || !Near(from.pose.east, to.pose.east, 0.0001F)
            || !Near(from.pose.heading, to.pose.heading, 0.0001F)
            || !Near(from.pose.arclength, to.pose.arclength, 0.0001F)
            || !Near(from.pose.phase, to.pose.phase, 0.0001F)
            || !Near(from.pose.curvature, to.pose.curvature, 0.0001F)
            || !Near(from.speed, to.speed, 0.0001F)
            || !Near(previous.position, current.position, 0.0001F)
            || !Near(previous.speed, current.speed, 0.0001F)
            || !Near(previous.heading, current.heading, 0.0001F))
            return false;
    }
    return true;
}

/**
 * @brief Checks numerical rewards and isolates a waypoint change after physics.
 * @param startArc Arclength at which the FOLLOW lap began.
 * @param expectedConvergence Independently calculated dense convergence reward.
 * @param where The case, for the message of a failure.
 */
void CheckFrozenWaypointRewards(
    blue::Parameters const& parameters, blue::BlueTeamRoles const& roles,
    blue::GeneralizedRuntimeState const& before,
    blue::GeneralizedRuntimeState const& after, float const startArc,
    float const expectedConvergence, std::string const& where)
{
    blue::PatrolNoThreatSettings settings{};
    settings.stepRewardScale = 0.004F;
    float const spacing = blue::CircuitLength(parameters.geometry) / 10.F;
    auto const waypoint = blue::EvaluatePatrolCurve(
        parameters.geometry, startArc + spacing);
    auto const nextWaypoint = blue::EvaluatePatrolCurve(
        parameters.geometry, startArc + 2.F * spacing);
    auto const beforeTargets = blue::ComputePatrolWaypointTargets(
        parameters, before, roles, waypoint);
    auto const afterTargets = blue::ComputePatrolWaypointTargets(
        parameters, after, roles, waypoint);
    auto const advancedTargets = blue::ComputePatrolWaypointTargets(
        parameters, after, roles, nextWaypoint);
    Check(SamePatrolMeasurements(before,
                blue::ComputePatrolTargets(parameters, before, roles), beforeTargets, settings)
            && SamePatrolMeasurements(after,
                blue::ComputePatrolTargets(parameters, after, roles), afterTargets, settings)
            && SamePatrolMeasurements(after, afterTargets, advancedTargets, settings),
        "a fixed waypoint does not change what the patrol measures" + where);

    std::size_t const leader = roles.LeaderPhysicalIndex();
    float const convergence = blue::GeneralizedUnifiedPatrolConvergenceShaping(
        parameters, before, after, beforeTargets, afterTargets, roles, leader, settings);
    Check(Near(convergence, expectedConvergence, 0.00015F),
        "the leader earns " + std::to_string(convergence) + " instead of " + std::to_string(expectedConvergence)
            + where);
    // A newly selected after-step waypoint changes the next observation, not
    // the reward for movement made towards the beginning-of-step waypoint.
    for (std::size_t index = 0U; index < before.counts.blueMobiles; ++index)
    {
        float const originalConvergence = blue::GeneralizedUnifiedPatrolConvergenceShaping(
            parameters, before, after, beforeTargets, afterTargets, roles, index, settings);
        Check(Near(originalConvergence, blue::GeneralizedUnifiedPatrolConvergenceShaping(
                    parameters, before, after, beforeTargets, advancedTargets, roles, index, settings), 0.000001F)
                && std::hypot(afterTargets[index].guidancePose.north - advancedTargets[index].guidancePose.north,
                    afterTargets[index].guidancePose.east - advancedTargets[index].guidancePose.east) >= 1000.F,
            "the next waypoint does not change what blue_" + std::to_string(index + 1U) + " earns in this step"
                + where);
    }
}

/** @brief Locks fixed-waypoint reward values on and off a straight in both directions. */
void TestFrozenWaypointRewardRegression()
{
    auto parameters = Parameters();
    parameters.dt = 0.2F;
    parameters.geometry.heading = 0.F;
    for (int direction : {-1, 1})
    {
        parameters.geometry.direction = direction;
        // Both starts and WPT1 lie on a straight; no turn approximation is
        // involved in the independent 60-m / 150-m reward calculations.
        float const start = direction > 0 ? 6000.F
            : blue::CircuitLength(parameters.geometry) - 18000.F;
        for (std::size_t count : {1U, 3U})
        {
            auto const roles = *blue::BlueTeamRoles::Create(count, count - 1U);
            std::string const where =
                ", direction " + std::to_string(direction) + ", " + std::to_string(count) + " blues)";
            auto const onTrack = OnTargets(parameters, roles, start);
            auto const forward = OnTargets(parameters, roles, start + 60.F);
            CheckFrozenWaypointRewards(parameters, roles, onTrack, forward,
                    start, 0.804F, " (on the track" + where);

            auto nearBefore = onTrack;
            auto nearAfter = forward;
            OffsetLeader(nearBefore, roles, 1250.F);
            OffsetLeader(nearAfter, roles, 1250.F);
            CheckFrozenWaypointRewards(parameters, roles, nearBefore, nearAfter,
                    start, 0.3890886F, " (1250 m from the track" + where);

            auto farBefore = onTrack;
            auto farParallel = forward;
            OffsetLeader(farBefore, roles, 3000.F);
            OffsetLeader(farParallel, roles, 3000.F);
            CheckFrozenWaypointRewards(parameters, roles, farBefore, farParallel,
                    start, -0.008162837F, " (3000 m from the track" + where);
            auto recovering = onTrack;
            OffsetLeader(recovering, roles, 2940.F);
            CheckFrozenWaypointRewards(parameters, roles, farBefore, recovering,
                    start, 0.7998379F, " (closing on the track" + where);
        }
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense patrol references", [] {
        TestReferences();
        TestFeasibility();
        TestLaps();
        TestConvergenceAndSingleRed();
        TestFrozenWaypointRewardRegression();
    });
}
