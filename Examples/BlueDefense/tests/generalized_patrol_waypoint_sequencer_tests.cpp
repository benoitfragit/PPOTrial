// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file generalized_patrol_waypoint_sequencer_tests.cpp
 * @brief Deterministic RALLY/FOLLOW, waypoint, wedge and timeout regressions.
 */
#include "check.hpp"
#include "generalized_patrol_waypoint_sequencer.hpp"

#include <array>
#include <cmath>
#include <string>

namespace blue = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
namespace {

blue::Parameters TestParameters(int const direction = 1)
{
    blue::Parameters parameters{};
    parameters.dt = 0.2F;
    parameters.cruiseSpeed = 300.F;
    parameters.maxSpeed = 750.F;
    parameters.geometry.length = 40000.F;
    parameters.geometry.width = 16000.F;
    parameters.geometry.separationDistance = 2800.F;
    parameters.geometry.separationAngle = 0.55F;
    parameters.geometry.direction = direction;
    return parameters;
}

blue::GeneralizedRuntimeState StateAt(
    blue::Parameters const& parameters, blue::BlueTeamRoles const& roles,
    float const arclength)
{
    blue::GeneralizedRuntimeState state{};
    state.counts = {roles.ActiveBlueCount(), 0U};
    blue::PatrolCurvePose const leader = blue::EvaluatePatrolCurve(
        parameters.geometry, arclength);
    for (std::size_t index = 0U; index < state.counts.blueMobiles; ++index)
    {
        blue::BlueRoleAssignment const assignment = *roles.Assignment(index);
        blue::PatrolFormationReference const reference =
            assignment.role == blue::BlueRole::Leader
            ? blue::PatrolFormationReference{leader, parameters.cruiseSpeed}
            : blue::EvaluateFormationReference(parameters.geometry, leader,
                assignment.formationSlot, parameters.cruiseSpeed);
        state.blues[index] = {reference.pose.north, reference.pose.east,
            reference.pose.heading, reference.speed, 0.F, true};
    }
    return state;
}

/** @brief Tolerance of the checks that do not name another one. */
constexpr float kTolerance = 0.05F;

/** @brief Arms and confirms RALLY acquisition on two consecutive samples. */
bool EnterFollow(
    blue::GeneralizedPatrolWaypointSequencer& sequencer,
    blue::Parameters const& parameters,
    blue::GeneralizedRuntimeState const& state,
    blue::BlueTeamRoles const& roles,
    blue::PatrolNoThreatSettings const& settings)
{
    return sequencer.Observe(parameters, state, state, roles, settings)
            == blue::GeneralizedWaypointUpdate::None
        && !sequencer.Following()
        && sequencer.Observe(parameters, state, state, roles, settings)
            == blue::GeneralizedWaypointUpdate::EnteredFollow
        && sequencer.Following();
}

void TestRallyAndGeneration()
{
    blue::Parameters parameters = TestParameters();
    auto const roles = *blue::BlueTeamRoles::Create(1U, 0U);
    blue::PatrolNoThreatSettings settings{};
    blue::GeneralizedPatrolWaypointSequencer sequencer{};
    auto far = StateAt(parameters, roles, 1700.F);
    float const heading = far.blues[0].heading;
    far.blues[0].north += 4000.F * -std::sin(heading);
    far.blues[0].east += 4000.F * std::cos(heading);
    Check(sequencer.Observe(parameters, far, far, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && !sequencer.Following(),
        "a leader 4000 m from its track stays in RALLY");

    auto deadband = StateAt(parameters, roles, 1700.F);
    deadband.blues[0].north += 2700.F * -std::sin(heading);
    deadband.blues[0].east += 2700.F * std::cos(heading);
    Check(sequencer.Observe(parameters, far, deadband, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && !sequencer.Following(),
        "a leader 2700 m from its track stays in RALLY");

    auto acquired = StateAt(parameters, roles, 1700.F);
    acquired.blues[0].north += 2490.F * -std::sin(heading);
    acquired.blues[0].east += 2490.F * std::cos(heading);
    Check(sequencer.Observe(parameters, deadband, acquired, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && !sequencer.Following() && sequencer.ActiveWaypoint() == nullptr,
        "the first sample in the corridor does not start FOLLOW yet");

    // Crossing the outer threshold cancels the first acquired sample. A
    // subsequent deadband sample alone must not confirm the cancelled latch.
    Check(sequencer.Observe(parameters, acquired, far, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && sequencer.Observe(parameters, far, deadband, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && !sequencer.Following(),
        "a leader that leaves the corridor has to enter it again");

    // Reacquisition is retained in the deadband and confirmed on the next
    // resolved step, making both thresholds observable before FOLLOW.
    Check(sequencer.Observe(parameters, deadband, acquired, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && !sequencer.Following()
            && sequencer.Observe(parameters, acquired, deadband, roles, settings)
                == blue::GeneralizedWaypointUpdate::EnteredFollow
            && sequencer.Following() && sequencer.ActiveWaypointIndex() == 0U,
        "the second sample in the corridor starts FOLLOW, at its first waypoint");

    float const circuit = blue::CircuitLength(parameters.geometry);
    float previousDistance = 0.F;
    for (std::size_t index = 0U;
         index < blue::GeneralizedPatrolWaypointSequencer::WaypointCount; ++index)
    {
        auto const& waypoint = sequencer.Waypoints()[index];
        auto const expected = blue::EvaluatePatrolCurve(
            parameters.geometry, 1700.F + waypoint.requiredDistanceMeters);
        Check(waypoint.requiredDistanceMeters > previousDistance && waypoint.requiredDistanceMeters <= circuit + 0.05F
                && Near(waypoint.pose.north, expected.north, kTolerance)
                && Near(waypoint.pose.east, expected.east, kTolerance)
                && Near(std::remainder(waypoint.pose.heading - expected.heading, blue::kPatrolTwoPi), 0.F, kTolerance)
                && Near(waypoint.speed, parameters.cruiseSpeed, kTolerance),
            "WPT" + std::to_string(index + 1U) + " is on the track, after the waypoint before it");
        previousDistance = waypoint.requiredDistanceMeters;
    }
    Check(Near(previousDistance, circuit, kTolerance), "the last waypoint ends the lap");
    // Once confirmed, FOLLOW and its frozen waypoints cannot be reset by
    // leaving the outer corridor.
    Check(sequencer.Observe(parameters, far, far, roles, settings) == blue::GeneralizedWaypointUpdate::None
            && sequencer.Following() && sequencer.ActiveWaypointIndex() == 0U
            && Near(sequencer.Waypoints()[0].pose.arclength,
                1700.F + sequencer.Waypoints()[0].requiredDistanceMeters, kTolerance),
        "FOLLOW keeps its waypoints when the leader leaves the corridor");
}


/** @brief Locks the 3/10/3/10 distribution for both driving directions. */
void TestWaypointDensity()
{
    for (int const direction : {-1, 1})
    {
        blue::Parameters const parameters = TestParameters(direction);
        auto const roles = *blue::BlueTeamRoles::Create(1U, 0U);
        blue::PatrolNoThreatSettings const settings{};
        float const straight = parameters.geometry.length
            - parameters.geometry.width;
        float const bend = 0.5F * blue::kPatrolPi
            * parameters.geometry.width;
        float const circuit = blue::CircuitLength(parameters.geometry);
        for (float const start : {1700.F, straight + 0.37F * bend,
                 straight + bend + 1700.F,
                 2.F * straight + 1.37F * bend})
        {
            std::string const where =
                " (direction " + std::to_string(direction) + ", start at " + std::to_string(start) + " m)";
            blue::GeneralizedPatrolWaypointSequencer sequencer{};
            auto const initial = StateAt(parameters, roles, start);
            Check(EnterFollow(sequencer, parameters, initial, roles, settings),
                "the leader on its track enters FOLLOW" + where);
            std::array<std::size_t, 4U> counts{};
            float previousDistance = 0.F;
            for (auto const& waypoint : sequencer.Waypoints())
            {
                float const distance = waypoint.requiredDistanceMeters;
                auto const expected = blue::EvaluatePatrolCurve(
                    parameters.geometry, start + distance);
                Check(distance > previousDistance && distance <= circuit + 0.05F
                        && Near(waypoint.pose.north, expected.north, 0.5F)
                        && Near(waypoint.pose.east, expected.east, 0.5F),
                    "each waypoint is on the track, after the waypoint before it" + where);
                previousDistance = distance;
                float canonical = waypoint.pose.arclength;
                if (direction < 0)
                    canonical = std::fmod(circuit - canonical, circuit);
                std::size_t const sector = canonical < straight ? 0U
                    : canonical < straight + bend ? 1U
                    : canonical < 2.F * straight + bend ? 2U : 3U;
                ++counts[sector];
            }
            Check(counts == std::array<std::size_t, 4U>{3U, 10U, 3U, 10U}
                    && Near(previousDistance, circuit, kTolerance),
                "each straight has 3 waypoints and each bend 10, up to the end of the lap" + where);
        }
    }
}

void TestCompleteSequence(int const direction, std::size_t const blueCount,
    bool const wingmanOffFormation = false)
{
    std::string const where = " (direction " + std::to_string(direction) + ", " + std::to_string(blueCount) + " blues"
        + (wingmanOffFormation ? ", a teammate out of formation)" : ")");
    blue::Parameters parameters = TestParameters(direction);
    auto const roles = *blue::BlueTeamRoles::Create(
        blueCount, blueCount - 1U);
    blue::PatrolNoThreatSettings settings{};
    settings.minimumQualifiedFraction = 0.95F;
    blue::GeneralizedPatrolWaypointSequencer sequencer{};
    auto initial = StateAt(parameters, roles, 0.F);
    Check(EnterFollow(sequencer, parameters, initial, roles, settings),
        "the leader on its track enters FOLLOW" + where);

    constexpr std::size_t steps = 2000U;
    float const circuit = blue::CircuitLength(parameters.geometry);
    std::size_t previousCount = 0U;
    for (std::size_t step = 0U; step < steps; ++step)
    {
        auto const before = StateAt(
            parameters, roles, circuit * static_cast<float>(step) / steps);
        auto after = StateAt(parameters, roles,
            circuit * static_cast<float>(step + 1U) / steps);
        if (wingmanOffFormation && blueCount > 1U)
        {
            // Wingman violations must not block physically crossed leader gates.
            after.blues[0].heading += 1.F;
            after.blues[0].speed += 100.F;
        }
        sequencer.Observe(parameters, before, after, roles, settings);
        std::size_t const count = sequencer.ValidatedWaypointCount();
        Check(count >= previousCount && count <= previousCount + 1U, "a step passes one waypoint at most" + where);
        previousCount = count;
    }
    Check(sequencer.Completed() && sequencer.CircuitValid()
            && sequencer.ValidatedWaypointCount() == blue::GeneralizedPatrolWaypointSequencer::WaypointCount
            && sequencer.ActiveWaypointIndex() == blue::GeneralizedPatrolWaypointSequencer::WaypointCount,
        "the lap is complete, with all its waypoints" + where);
}

void TestNoPrematureAdvanceOrShortcut()
{
    blue::Parameters parameters = TestParameters();
    auto const roles = *blue::BlueTeamRoles::Create(1U, 0U);
    blue::PatrolNoThreatSettings settings{};
    blue::GeneralizedPatrolWaypointSequencer sequencer{};
    auto const start = StateAt(parameters, roles, 0.F);
    Check(EnterFollow(sequencer, parameters, start, roles, settings), "the leader on its track enters FOLLOW");
    float const circuit = blue::CircuitLength(parameters.geometry);
    auto const oneStep = StateAt(parameters, roles, 60.F);
    sequencer.Observe(parameters, start, oneStep, roles, settings);
    Check(sequencer.ValidatedWaypointCount() == 0U && sequencer.CircuitValid(),
        "a first step of 60 m passes no waypoint");

    blue::GeneralizedPatrolWaypointSequencer shortcut{};
    Check(EnterFollow(shortcut, parameters, start, roles, settings),
        "the leader on its track enters FOLLOW before its shortcut");
    auto const halfway = StateAt(parameters, roles, 0.04F * circuit);
    shortcut.Observe(parameters, start, halfway, roles, settings);
    // A physically impossible branch-cut shortcut invalidates the lap and
    // cannot advance WPT1.
    Check(shortcut.ValidatedWaypointCount() == 0U && !shortcut.CircuitValid() && !shortcut.Following()
            && shortcut.ActiveWaypoint() == nullptr,
        "a shortcut passes no waypoint and ends FOLLOW");
    // Recovery starts a new lap and never inherits the shortcut's progress.
    Check(EnterFollow(shortcut, parameters, halfway, roles, settings) && shortcut.CircuitValid()
            && shortcut.ValidatedWaypointCount() == 0U,
        "a new lap starts where the leader is, without the waypoints of the former one");
}

void TestOrbitCannotAdvanceSequence()
{
    blue::Parameters parameters = TestParameters();
    auto const roles = *blue::BlueTeamRoles::Create(1U, 0U);
    blue::PatrolNoThreatSettings settings{};
    blue::GeneralizedPatrolWaypointSequencer sequencer{};
    auto previous = StateAt(parameters, roles, 0.F);
    Check(EnterFollow(sequencer, parameters, previous, roles, settings), "the leader on its track enters FOLLOW");

    float const firstWaypointDistance =
        sequencer.Waypoints()[0].requiredDistanceMeters;
    constexpr std::size_t approachSteps = 400U;
    for (std::size_t step = 1U; step <= approachSteps; ++step)
    {
        auto const current = StateAt(parameters, roles,
            firstWaypointDistance * static_cast<float>(step)
                / static_cast<float>(approachSteps));
        sequencer.Observe(parameters, previous, current, roles, settings);
        previous = current;
    }
    Check(sequencer.ValidatedWaypointCount() == 1U, "the leader passes its first waypoint");

    blue::PatrolCurvePose const centre = sequencer.Waypoints()[0].pose;
    constexpr float orbitRadius = 100.F;
    constexpr std::size_t orbitSteps = 720U;
    for (std::size_t step = 0U; step < orbitSteps; ++step)
    {
        float const angle = blue::kPatrolTwoPi
            * static_cast<float>(step) / 120.F;
        auto current = previous;
        current.blues[0].north = centre.north
            + orbitRadius * std::cos(angle);
        current.blues[0].east = centre.east
            + orbitRadius * std::sin(angle);
        current.blues[0].heading = std::remainder(
            angle + 0.5F * blue::kPatrolPi, blue::kPatrolTwoPi);
        current.blues[0].speed = parameters.cruiseSpeed;
        sequencer.Observe(parameters, previous, current, roles, settings);
        previous = current;
    }
    // Recovery may restart at WPT1; local orbiting must never complete a lap.
    Check(!sequencer.Completed(), "flying around a waypoint never completes a lap");
}

void TestWedgeAndCombatCompatibility()
{
    blue::Parameters parameters = TestParameters(-1);
    blue::PatrolNoThreatSettings settings{};
    for (std::size_t count : {2U, 3U, 4U})
    {
        auto const roles = *blue::BlueTeamRoles::Create(count, count - 1U);
        std::string const where = " (" + std::to_string(count) + " blues)";
        auto state = StateAt(parameters, roles, 2500.F);
        blue::GeneralizedPatrolWaypointSequencer sequencer{};
        Check(EnterFollow(sequencer, parameters, state, roles, settings),
            "the leader on its track enters FOLLOW" + where);
        auto const targets = sequencer.Targets(
            parameters, state, roles, settings);
        auto const* active = sequencer.ActiveWaypoint();
        Check(active != nullptr, "FOLLOW has an active waypoint" + where);
        for (std::size_t index = 0U; index < count; ++index)
        {
            auto const assignment = *roles.Assignment(index);
            auto const expected = assignment.role == blue::BlueRole::Leader
                ? blue::PatrolFormationReference{
                    active->pose, parameters.cruiseSpeed}
                : blue::EvaluateFormationReference(
                    parameters.geometry, active->pose,
                    assignment.formationSlot, parameters.cruiseSpeed);
            Check(targets[index].valid && Near(targets[index].guidancePose.north, expected.pose.north, kTolerance)
                    && Near(targets[index].guidancePose.east, expected.pose.east, kTolerance),
                "blue_" + std::to_string(index + 1U) + " has its slot of the wedge at the waypoint" + where);
        }

        for (std::size_t redCount : {1U, 2U})
        {
            state.counts.redMobiles = redCount;
            for (std::size_t red = 0U; red < redCount; ++red)
            {
                state.reds[red] = {100000.F + 1000.F * red,
                    100000.F, 0.F, 250.F, 0.F, true};
            }
            auto const combat = sequencer.Targets(
                parameters, state, roles, settings);
            auto const legacy = blue::ComputePatrolTargets(
                parameters, state, roles, settings.lookaheadSeconds);
            Check(Near(combat[roles.LeaderPhysicalIndex()].guidancePose.north,
                        legacy[roles.LeaderPhysicalIndex()].guidancePose.north, kTolerance)
                    && Near(combat[roles.LeaderPhysicalIndex()].guidancePose.east,
                        legacy[roles.LeaderPhysicalIndex()].guidancePose.east, kTolerance),
                "with " + std::to_string(redCount) + " reds, the leader follows its track, not the waypoint" + where);
        }
    }
}

void TestTimeoutConversion()
{
    blue::PatrolNoThreatSettings settings{};
    Check(blue::NoThreatEpisodeLimitSteps(settings, 0.2F, 4096U) == 2400U
            && blue::NoThreatEpisodeLimitSteps(settings, 0.3F, 4096U) == 1600U
            && blue::NoThreatEpisodeLimitSteps(settings, 0.2F, 1024U) == 1024U,
        "the 480 s of a patrol are given in steps, up to the horizon of the training");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense patrol waypoints", [] {
        TestRallyAndGeneration();
        TestWaypointDensity();
        for (int const direction : {-1, 1})
        {
            for (std::size_t const count : {1U, 2U, 3U, 4U, 9U})
                TestCompleteSequence(direction, count);
            // The waypoints are the leader's: a teammate out of formation does not stop them.
            for (std::size_t const count : {2U, 3U, 4U, 9U})
                TestCompleteSequence(direction, count, true);
        }
        TestNoPrematureAdvanceOrShortcut();
        TestOrbitCannotAdvanceSequence();
        TestWedgeAndCombatCompatibility();
        TestTimeoutConversion();
    });
}
