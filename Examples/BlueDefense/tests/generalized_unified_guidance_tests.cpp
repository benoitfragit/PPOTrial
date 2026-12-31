// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file generalized_unified_guidance_tests.cpp
 * @brief The physical slots of the wedge: their place, their speed and their reward.
 */
#include "check.hpp"
#include "generalized_patrol_waypoint_sequencer.hpp"
#include "generalized_reward_shaping.hpp"

#include <cmath>
#include <string>

namespace blue = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
namespace {

/** @brief Tolerance of the checks that do not name another one. */
constexpr float kTolerance = 0.08F;

blue::Parameters Config(int const direction = 1)
{
    blue::Parameters p{};
    p.geometry.length = 40000.F;
    p.geometry.width = 16000.F;
    p.geometry.separationDistance = 2800.F;
    p.geometry.separationAngle = 0.55F;
    p.geometry.direction = direction;
    p.cruiseSpeed = 300.F;
    p.maxSpeed = 750.F;
    p.maxRotationRate = 0.8F;
    p.dt = 0.2F;
    return p;
}

blue::GeneralizedRuntimeState Sample(
    blue::Parameters const& p, blue::BlueTeamRoles const& roles,
    float const arc = 2000.F)
{
    blue::GeneralizedRuntimeState state{};
    state.counts = {roles.ActiveBlueCount(), 0U};
    auto const curve = blue::EvaluatePatrolCurve(p.geometry, arc);
    for (std::size_t i = 0U; i < state.counts.blueMobiles; ++i)
        state.blues[i] = {curve.north, curve.east, curve.heading,
                          300.F, 0.F, true};
    return state;
}

void TestPhysicalSlots()
{
    for (std::size_t count : {1U, 2U, 3U, 4U, 9U})
        for (int direction : {-1, 1})
            for (float omega : {0.F, 0.12F, -0.12F})
            {
                std::string const where = " (" + std::to_string(count) + " blues, direction "
                    + std::to_string(direction) + ", turn rate " + std::to_string(omega) + ")";
                auto const p = Config(direction);
                auto const roles = *blue::BlueTeamRoles::Create(count, count - 1U);
                auto state = Sample(p, roles);
                auto& leader = state.blues[roles.LeaderPhysicalIndex()];
                leader.heading = 0.65F;
                leader.north = 10000.F;
                leader.east = 5000.F;
                leader.speed = 300.F;
                leader.turnRate = omega;
                blue::GeneralizedPatrolWaypointSequencer seq{};
                blue::PatrolNoThreatSettings settings{};
                auto const reference = seq.PhysicalTargets(p, state, roles, settings);
                auto const original = seq.Targets(p, state, roles, settings);
                Check(Near(reference[roles.LeaderPhysicalIndex()].pose.north,
                            original[roles.LeaderPhysicalIndex()].pose.north, kTolerance)
                        && Near(reference[roles.LeaderPhysicalIndex()].guidancePose.east,
                            original[roles.LeaderPhysicalIndex()].guidancePose.east, kTolerance),
                    "the leader keeps the target of its track" + where);
                std::array<blue::GeneralizedObservation, 9U> observations{};
                Check(blue::BuildGeneralizedObservations(p, state, roles, observations, reference),
                    "the team can be observed" + where);
                for (std::size_t i = 0U; i < count; ++i)
                {
                    if (i == roles.LeaderPhysicalIndex()) continue;
                    auto const& t = reference[i];
                    auto const slot = blue::EvaluateFormationOffset(
                        roles.Assignment(i)->formationSlot,
                        p.geometry.separationDistance, p.geometry.separationAngle);
                    float const c = std::cos(leader.heading);
                    float const s = std::sin(leader.heading);
                    float const inward = direction * slot.inwardMeters;
                    float const rNorth = slot.longitudinalMeters * c - inward * s;
                    float const rEast = slot.longitudinalMeters * s + inward * c;
                    float const vNorth = leader.speed * c - omega * rEast;
                    float const vEast = leader.speed * s + omega * rNorth;
                    Check(t.valid && Near(t.pose.north, leader.north + rNorth, kTolerance)
                            && Near(t.pose.east, leader.east + rEast, kTolerance)
                            && Near(t.speed, std::hypot(vNorth, vEast), kTolerance)
                            && Near(t.guidanceSpeed, t.speed, 0.F) && Near(t.pose.north, t.guidancePose.north, 0.F)
                            && Near(t.pose.east, t.guidancePose.east, 0.F)
                            && Near(t.pose.heading, t.guidancePose.heading, 0.F)
                            && Near(t.speed * std::cos(t.pose.heading), vNorth, kTolerance)
                            && Near(t.speed * std::sin(t.pose.heading), vEast, kTolerance),
                        "the slot of blue_" + std::to_string(i + 1U) + " turns with its leader" + where);
                    Check(omega != 0.F || Near(t.speed, leader.speed, kTolerance),
                        "in a straight flight, the slot of blue_" + std::to_string(i + 1U)
                            + " has the speed of its leader" + where);
                    auto const offset = blue::GeneralizedObservationLayout::PatrolOffset;
                    Check(Near(observations[i].values[offset + 7U], 1.F, kTolerance),
                        "blue_" + std::to_string(i + 1U) + " observes that its slot is valid" + where);
                }
                for (std::size_t i = count; i < 9U; ++i)
                    Check(!reference[i].valid, "there is no slot beyond the team" + where);
                // A destroyed participant has its old availability mask.
                if (count > 1U)
                {
                    state.blues[0].available = false;
                    auto const absent = seq.PhysicalTargets(p, state, roles, settings);
                    Check(0U == roles.LeaderPhysicalIndex() || !absent[0].valid, "a lost teammate has no slot" + where);
                }
                state.blues[roles.LeaderPhysicalIndex()].available = false;
                auto const leaderLost = seq.PhysicalTargets(p, state, roles, settings);
                for (std::size_t i = 0U; i < count; ++i)
                    Check(!leaderLost[i].valid, "without its leader, the team has no slot" + where);
            }
    auto p = Config();
    auto const roles = *blue::BlueTeamRoles::Create(2U, 1U);
    auto stationary = Sample(p, roles);
    stationary.blues[1].speed = 0.F;
    stationary.blues[1].turnRate = 0.F;
    auto const zero = blue::GeneralizedPhysicalSlot(
        p, stationary.blues[1], blue::EvaluateFormationOffset(
            0U, p.geometry.separationDistance, p.geometry.separationAngle));
    Check(zero.valid && zero.speed == 0.F && std::isfinite(zero.pose.heading),
        "the slot of a leader that does not move has no speed, and a finite heading");
}

void TestTurnsAndWaypoints()
{
    auto p = Config();
    auto const roles = *blue::BlueTeamRoles::Create(9U, 8U);
    auto previous = Sample(p, roles);
    previous.blues[8].speed = 750.F;
    previous.blues[8].turnRate = 0.F;
    blue::GeneralizedPatrolWaypointSequencer seq{};
    blue::PatrolNoThreatSettings settings{};
    Check(seq.Observe(p, previous, previous, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && seq.Observe(p, previous, previous, roles, settings) == blue::GeneralizedWaypointUpdate::EnteredFollow,
        "the leader on its track enters FOLLOW");
    Check(seq.Following() && seq.ActiveWaypoint(), "FOLLOW has an active waypoint");
    auto curved = previous;
    curved.blues[8].turnRate = 0.6F;
    auto after = seq.PhysicalTargets(p, curved, roles, settings);
    bool anyOverSpeed = false;
    for (std::size_t i = 0U; i < 8U; ++i)
    {
        Check(after[i].valid, "blue_" + std::to_string(i + 1U) + " keeps its slot in a turn");
        if (after[i].speed > p.maxSpeed)
            anyOverSpeed = true;
    }
    Check(anyOverSpeed, "a fast turn moves an outer slot faster than a blue can fly");
    // Changing leader WPT must never move the follower's physical slot.
    auto const wpt1 = blue::ComputePatrolWaypointTargets(
        p, curved, roles, seq.Waypoints()[0].pose);
    auto const wpt10 = blue::ComputePatrolWaypointTargets(
        p, curved, roles, seq.Waypoints()[9].pose);
    auto const physical1 = blue::ComputePhysicalWedgeTargets(
        p, curved, roles, wpt1);
    auto const physical10 = blue::ComputePhysicalWedgeTargets(
        p, curved, roles, wpt10);
    Check(Near(physical1[0].pose.north, physical10[0].pose.north, 0.F)
            && Near(physical1[0].guidancePose.east, physical10[0].guidancePose.east, 0.F)
            && std::hypot(physical1[8].guidancePose.north - physical10[8].guidancePose.north,
                physical1[8].guidancePose.east - physical10[8].guidancePose.east) > 100.F,
        "another waypoint moves the guidance of the leader, not the slots of its wedge");
}

void TestRewardOfSpeed()
{
    auto p = Config();
    auto const roles = *blue::BlueTeamRoles::Create(2U, 0U);
    blue::PatrolNoThreatSettings settings{};
    settings.stepRewardScale = 0.004F;
    auto before = Sample(p, roles, 2600.F);
    auto const beforeTargets = blue::ComputePhysicalWedgeTargets(
        p, before, roles,
        blue::ComputePatrolTargets(p, before, roles));
    float const heading = before.blues[0].heading;
    auto const fixed = beforeTargets[0].guidancePose;
    // Fixed target well ahead, common initial geometry for the speed sweep.
    before.blues[0].north = fixed.north - 12000.F * std::cos(heading);
    before.blues[0].east = fixed.east - 12000.F * std::sin(heading);
    float previous = 2.F;
    float at300 = 0.F;
    float at750 = 0.F;
    for (int speed = 0; speed <= 750; ++speed)
    {
        auto after = before;
        after.blues[0].speed = static_cast<float>(speed);
        after.blues[0].north += speed * p.dt * std::cos(heading);
        after.blues[0].east += speed * p.dt * std::sin(heading);
        // Keep before reference frozen: only after measurement is recomputed.
        auto afterTargets = blue::ComputePhysicalWedgeTargets(
            p, after, roles, blue::ComputePatrolTargets(p, after, roles));
        float const value = blue::GeneralizedUnifiedPatrolConvergenceShaping(
            p, before, after, beforeTargets, afterTargets, roles, 0U, settings);
        float const weighted = blue::Clamp(2.F * value, -1.F, 1.F);
        Check(std::isfinite(value) && std::isfinite(weighted) && value >= -1.F && value <= 1.F,
            "the shaping at " + std::to_string(speed) + " m/s is from -1 to 1");
        if (speed == 300) at300 = weighted;
        if (speed == 750) at750 = weighted;
        Check(speed <= 300 || weighted <= previous + 0.001F,
            "flying at " + std::to_string(speed) + " m/s is not worth more than a slower flight");
        if (speed >= 300) previous = weighted;
    }
    Check(at750 < at300, "750 m/s is worth less than 300 m/s");
    auto movedLeader = before;
    movedLeader.blues[0].north += 50.F;
    movedLeader.blues[0].east += 10.F;
    auto noMotionTargets = blue::ComputePhysicalWedgeTargets(
        p, movedLeader, roles,
        blue::ComputePatrolTargets(p, movedLeader, roles));
    float const idle = blue::GeneralizedUnifiedPatrolConvergenceShaping(
        p, before, movedLeader, beforeTargets, noMotionTargets,
        roles, 1U, settings);
    // A frozen wingman with a moving reference cannot collect positive bonus.
    Check(idle <= 0.F, "a teammate that does not move earns nothing from a slot that moves");
    auto backward = before;
    backward.blues[0].speed = 750.F;
    backward.blues[0].north -= 60.F * std::cos(heading);
    backward.blues[0].east -= 60.F * std::sin(heading);
    auto const backwardTargets = blue::ComputePhysicalWedgeTargets(
        p, backward, roles,
        blue::ComputePatrolTargets(p, backward, roles));
    float const retreat = blue::GeneralizedUnifiedPatrolConvergenceShaping(
        p, before, backward, beforeTargets, backwardTargets,
        roles, 0U, settings);
    Check(retreat < 0.F, "flying away from the target costs");
}


/** The same physical guidance is observable with 0, 1 or multiple Reds.
 * No scenario-specific target mask or choice of actor actions exists here.
 */
void TestSharedPhysicalGuidance()
{
    auto const p = Config();
    blue::PatrolNoThreatSettings settings{};
    auto const roles = *blue::BlueTeamRoles::Create(3U, 1U);
    blue::GeneralizedPatrolWaypointSequencer seq{};
    for (std::size_t n : {0U, 1U, 2U, 4U})
        for (int activeMode = 0; activeMode < 3; ++activeMode)
        {
            auto state = Sample(p, roles);
            state.counts.redMobiles = n;
            std::string const where = " (" + std::to_string(n) + " reds, mode " + std::to_string(activeMode) + ")";
            state.blues[roles.LeaderPhysicalIndex()].speed = 500.F;
            for (std::size_t red = 0U; red < n; ++red)
                state.reds[red] = {10000.F, 9000.F, 0.F, 300.F, 0.F,
                    activeMode == 0 || (activeMode == 1 && red == 0U)};
            auto const baseline = seq.Targets(p, state, roles, settings);
            auto const expected = blue::ComputePhysicalWedgeTargets(
                p, state, roles, baseline);
            auto const selected = seq.PhysicalTargets(p, state, roles, settings);
            Check(selected[roles.LeaderPhysicalIndex()].valid
                    && selected[roles.LeaderPhysicalIndex()].guidanceSpeed
                        == baseline[roles.LeaderPhysicalIndex()].guidanceSpeed,
                "the leader keeps the target of its track" + where);
            for (std::size_t i = 0U; i < state.counts.blueMobiles; ++i)
            {
                Check(selected[i].valid == expected[i].valid && selected[i].guidanceSpeed == expected[i].guidanceSpeed
                        && selected[i].guidancePose.north == expected[i].guidancePose.north
                        && selected[i].guidancePose.east == expected[i].guidancePose.east,
                    "blue_" + std::to_string(i + 1U) + " has the same slot, whatever the reds" + where);
            }
            std::array<blue::GeneralizedObservation, 9U> observation{};
            Check(blue::BuildGeneralizedObservations(p, state, roles, observation, selected),
                "the team can be observed" + where);
            for (std::size_t red = 0U; red < n; ++red)
            {
                std::size_t const offset =
                    blue::GeneralizedObservationLayout::RedOffset
                    + red * blue::GeneralizedObservationLayout::RedFeatures;
                // Last feature in the Red record is its actual availability mask.
                float const mask = observation[0].values[
                    offset + blue::GeneralizedObservationLayout::RedFeatures - 1U];
                Check(mask == (state.reds[red].available ? 1.F : 0.F),
                    "the mask of red_" + std::to_string(red + 1U) + " tells whether it is present" + where);
            }
            auto after = state;
            for (std::size_t i = 0U; i < state.counts.blueMobiles; ++i)
            {
                after.blues[i].north += 60.F;
                after.blues[i].east += 20.F;
            }
            auto const afterTargets = seq.PhysicalTargets(p, after, roles, settings);
            float const guidance = blue::GeneralizedUnifiedPatrolConvergenceShaping(
                p, state, after, selected, afterTargets,
                roles, roles.LeaderPhysicalIndex(), settings);
            Check(std::isfinite(guidance), "the shaping is finite" + where);
        }
}

/** Hostiles must provide a full interception gradient at arbitrary range,
 * for one or several visible Reds. No proximity selector may suppress it.
 */
void TestDistantHostilePursuit()
{
    auto const p = Config();
    for (std::size_t count : {1U, 2U, 4U})
    {
        blue::GeneralizedRuntimeState before{};
        before.counts = {1U, count};
        before.blues[0] = {0.F, 0.F, 0.F, 300.F, 0.F, true};
        before.objectiveNorth = 0.F;
        before.objectiveEast = 0.F;
        before.objectiveAvailable = true;
        for (std::size_t i = 0U; i < count; ++i)
            before.reds[i] = {200000.F + 1000.F * static_cast<float>(i),
                              0.F, 0.F, 300.F, 0.F, true};
        auto after = before;
        after.blues[0].north = 60.F;
        float const forward = blue::GeneralizedPursuitProgress(
            p, before, after);
        Check(Near(forward, 60.F / (p.maxSpeed * p.dt), 0.01F),
            "closing on " + std::to_string(count) + " reds 200 km away gives the progress of the step");
        after.blues[0].north = -60.F;
        float const retreat = blue::GeneralizedPursuitProgress(
            p, before, after);
        Check(Near(retreat, -60.F / (p.maxSpeed * p.dt), 0.01F),
            "flying away from " + std::to_string(count) + " reds costs the progress of the step");
    }
}

/** Regression: real Red presence, not configured P/N or their proximity,
 * determines whether patrol shaping is relevant to a transition.
 */
void TestPatrolRewardRelevance()
{
    blue::GeneralizedRuntimeState before{};
    before.counts = {1U, 4U};
    before.blues[0].available = true;
    auto after = before;
    // Delayed or destroyed Reds: navigation remains useful.
    Check(blue::GeneralizedPatrolRewardRelevant(before, after),
        "the patrol counts while the reds are still to come, or once they are lost");
    before.reds[3].available = true;
    // Red destroyed during the step.
    Check(!blue::GeneralizedPatrolRewardRelevant(before, after),
        "the patrol does not count in the step that destroys the red");
    after.reds[3].available = true;
    Check(!blue::GeneralizedPatrolRewardRelevant(before, after), "the patrol does not count while a red is present");
    before.reds[3].available = false;
    // Red spawned during the step.
    Check(!blue::GeneralizedPatrolRewardRelevant(before, after),
        "the patrol does not count in the step that brings a red");
    after.reds[3].available = false;
    Check(blue::GeneralizedPatrolRewardRelevant(before, after), "the patrol counts again without a red");
}

/** @brief Quantifies virtual slot motion independently of vehicle motion. */
void TestHeadingSensitiveReferences()
{
    auto const parameters = Config();
    blue::Mobile leader{10000.F, 5000.F, 0.F, 300.F, 0.F, true};
    auto const offset = blue::EvaluateFormationOffset(0U, 8000.F, 0.55F);
    auto const first = blue::GeneralizedPhysicalSlot(parameters, leader, offset);
    for (float const delta : {0.08726646F, -0.08726646F, 0.5F, -0.5F})
    {
        leader.heading = delta;
        auto const next = blue::GeneralizedPhysicalSlot(parameters, leader, offset);
        float const displacement = std::hypot(next.pose.north - first.pose.north,
            next.pose.east - first.pose.east);
        Check(first.valid && next.valid && Near(displacement, 16000.F * std::abs(std::sin(0.5F * delta)), kTolerance)
                && leader.north == 10000.F && leader.east == 5000.F,
            "a turn of " + std::to_string(delta) + " rad moves the slot around the leader, which does not move");
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense unified guidance", [] {
        TestPhysicalSlots();
        TestTurnsAndWaypoints();
        TestRewardOfSpeed();
        TestSharedPhysicalGuidance();
        TestPatrolRewardRelevance();
        TestDistantHostilePursuit();
        TestHeadingSensitiveReferences();
    });
}
