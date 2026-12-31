// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/generalized_runtime_state_tests.cpp
 * @brief The state read by the agent: observations, threat level, refused values and loss of the team.
 */
#include "check.hpp"
#include "generalized_runtime_state.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace blue = ppo::examples::bluedefense::defenders;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

namespace {

using Observations = std::array<blue::GeneralizedObservation, blue::TeamCapacity::MaximumBlueMobiles>;

blue::GeneralizedRuntimeState StateFor(std::size_t const blueCount,
                                       std::size_t const redCount) noexcept
{
    blue::GeneralizedRuntimeState state{};
    state.counts = {blueCount, redCount};
    state.objectiveEast = 25000.F;
    for (std::size_t index = 0U; index < blueCount; ++index)
    {
        state.blues[index] = {
            1000.F * static_cast<float>(index),
            2000.F + 500.F * static_cast<float>(index),
            0.1F * static_cast<float>(index), 300.F, 0.F, true};
        state.lidarAvailable[index] = true;
        state.lidar[index].fill(0.25F + 0.01F * static_cast<float>(index));
    }
    for (std::size_t index = 0U; index < redCount; ++index)
    {
        state.reds[index] = {
            -10000.F + 750.F * static_cast<float>(index),
            -15000.F + 1000.F * static_cast<float>(index),
            0.2F, 220.F, 0.F, true};
    }
    return state;
}

std::size_t MaskCount(blue::GeneralizedRawObservation const& observation,
                      std::size_t const offset, std::size_t const tracks,
                      std::size_t const features) noexcept
{
    std::size_t result = 0U;
    for (std::size_t track = 0U; track < tracks; ++track)
    {
        result += observation[blue::GeneralizedTrackMaskIndex(
            offset, track, features)] > 0.5F ? 1U : 0U;
    }
    return result;
}

/** @brief Number of the reds an observation shows. */
std::size_t RedCount(blue::GeneralizedObservation const& observation) noexcept
{
    using Layout = blue::GeneralizedObservationLayout;
    return MaskCount(observation.values, Layout::RedOffset, Layout::RedTracks, Layout::RedFeatures);
}

/** @brief Number of the other blues an observation shows. */
std::size_t TeammateCount(blue::GeneralizedObservation const& observation) noexcept
{
    using Layout = blue::GeneralizedObservationLayout;
    return MaskCount(observation.values, Layout::BlueOffset, Layout::BlueTracks, Layout::FriendlyFeatures);
}

/** @brief The observations of a team that follows its track. */
Observations Observe(blue::GeneralizedRuntimeState const& state, blue::BlueTeamRoles const& roles)
{
    blue::Parameters const parameters{};
    Observations observations{};
    Check(blue::BuildGeneralizedObservations(parameters, state, roles, observations,
            blue::ComputePatrolTargets(parameters, state, roles)),
        "a team of " + std::to_string(state.counts.blueMobiles) + " blues can be observed");
    return observations;
}

/** @brief Each blue observes every other mobile, its own LIDAR and its role. */
void TestObservations(std::size_t const blueCount, std::size_t const redCount, std::size_t const leader)
{
    std::string const where = " (" + std::to_string(blueCount) + " blues, " + std::to_string(redCount) + " reds)";
    auto const roles = blue::BlueTeamRoles::Create(blueCount, leader);
    Check(roles.has_value(), "the team has a leader" + where);
    Observations const observations = Observe(StateFor(blueCount, redCount), *roles);
    for (std::size_t index = 0U; index < blueCount; ++index)
    {
        std::string const name = "blue_" + std::to_string(index + 1U);
        auto const& observation = observations[index];
        Check(blue::Valid(observation), "the observation of " + name + " is valid" + where);
        Check(observation.metadata.activeBlueMobiles == blueCount && observation.metadata.activeRedMobiles == redCount,
            "the observation of " + name + " gives the sizes of the teams" + where);
        Check(RedCount(observation) == redCount, name + " observes every red" + where);
        Check(TeammateCount(observation) == blueCount - 1U, name + " observes every other blue" + where);
        Check(observation.values[blue::GeneralizedObservationLayout::LidarOffset]
                == 0.25F + 0.01F * static_cast<float>(index),
            name + " observes its own LIDAR" + where);
        auto const assignment = roles->Assignment(index);
        Check(assignment.has_value(), name + " has a role" + where);
        Check(observation.values[blue::GeneralizedObservationLayout::RoleOffset]
                == (assignment->role == blue::BlueRole::Leader ? -1.F : 1.F),
            name + " observes its role" + where);
    }
}

/** @brief The mobiles that are lost disappear, and a track mask is 0 or 1. */
void TestTrackMasks()
{
    auto state = StateFor(9U, 10U);
    state.blues[8U].available = false;
    state.reds[9U].available = false;
    Observations const observations = Observe(state, *blue::BlueTeamRoles::Create(9U, 0U));
    Check(TeammateCount(observations[0U]) == 7U, "the leader does not observe the lost blue");
    Check(RedCount(observations[0U]) == 9U, "the leader does not observe the lost red");
    Check(blue::Valid(observations[0U]), "the observation of the leader is valid");

    auto badMask = observations[0U];
    badMask.values[blue::GeneralizedTrackMaskIndex(
        blue::GeneralizedObservationLayout::RedOffset, 0U,
        blue::GeneralizedObservationLayout::RedFeatures)] = 0.5F;
    Check(!blue::Valid(badMask), "an observation with a track mask of 0.5 is refused");
}

/** @brief The threat level follows the reds that can reach the objective, whatever their order. */
void TestObjectiveThreatLevel()
{
    // The dense defensive reward must prioritize a red with imminent risk
    // over one that cannot reach the objective in the threat horizon.
    auto riskState = StateFor(3U, 2U);
    riskState.objectiveNorth = 0.F;
    riskState.objectiveEast = 0.F;
    riskState.reds[0U] = {15000.F, 0.F, blue::kPi, 400.F, 0.F, true};
    riskState.reds[1U] = {120000.F, 0.F, blue::kPi, 400.F, 0.F, true};
    float const beforeRisk = blue::ObjectiveThreatLevel(
        riskState, blue::Parameters{});
    auto farNeutralized = riskState;
    farNeutralized.reds[1U].available = false;
    auto closeNeutralized = riskState;
    closeNeutralized.reds[0U].available = false;
    float const farBenefit = beforeRisk - blue::ObjectiveThreatLevel(
        farNeutralized, blue::Parameters{});
    float const closeBenefit = beforeRisk - blue::ObjectiveThreatLevel(
        closeNeutralized, blue::Parameters{});
    Check(closeBenefit > 0.F && farBenefit >= 0.F, "the loss of a red never raises the threat level");
    Check(closeBenefit > farBenefit, "the loss of a close red lowers the threat level more than the loss of a far one");

    std::swap(riskState.reds[0U], riskState.reds[1U]);
    Check(Near(blue::ObjectiveThreatLevel(riskState, blue::Parameters{}), beforeRisk, 1.0e-6F),
        "the threat level does not depend on the order of the reds");
    Check(blue::ObjectiveThreatLevel(StateFor(1U, 0U), blue::Parameters{}) == 0.F, "without a red, there is no threat");
}

/** @brief Checks that a state is refused and that the explanation names the wrong value. */
void CheckRefused(blue::GeneralizedRuntimeState const& state, std::string const& value)
{
    Check(!blue::Valid(state), "a state whose " + value + " is wrong is refused");
    std::string const explanation = blue::DescribeInvalidGeneralizedRuntimeState(state);
    Check(explanation.find(value) != std::string::npos,
        "the refusal names " + value + " (it was: " + explanation + ")");
}

/** @brief What a mobile that is lost may hold, and what no mobile may hold. */
void TestInvalidStates()
{
    // The flight model marks an aircraft destroyed after speed drops
    // below its minimum; its last finite speed can be negative.
    // Dead tracks must not abort the MAPPO feedback for surviving blues.
    auto destroyed = StateFor(2U, 1U);
    destroyed.blues[1U].available = false;
    destroyed.blues[1U].speed = -12.F;
    destroyed.reds[0U].available = false;
    destroyed.reds[0U].speed = -3.F;
    Check(blue::Valid(destroyed), "the last speed of a lost mobile may be negative");
    Observe(destroyed, *blue::BlueTeamRoles::Create(2U, 0U));

    auto invalidLiveBlue = destroyed;
    invalidLiveBlue.blues[1U].available = true;
    CheckRefused(invalidLiveBlue, "blue_2.speed");

    auto invalidLiveRed = destroyed;
    invalidLiveRed.reds[0U].available = true;
    CheckRefused(invalidLiveRed, "red_1.speed");

    auto invalidDead = destroyed;
    invalidDead.reds[0U].speed =
        std::numeric_limits<float>::quiet_NaN();
    CheckRefused(invalidDead, "red_1.speed");

    // A malformed danger snapshot is rejected with the physical blue index.
    for (float const risk : {std::numeric_limits<float>::quiet_NaN(), 1.01F})
    {
        auto invalidRisk = StateFor(2U, 0U);
        invalidRisk.restrictedZoneRisk[1U] = risk;
        CheckRefused(invalidRisk, "blue_2.restrictedZoneRisk");
    }
}

/** @brief The team fails when no blue survives or when a live blue leaves the world. */
void TestTeamFailure()
{
    blue::Parameters const parameters{};
    // Any role can be lost without ending the episode if a blue survives.
    auto partiallyLost = StateFor(3U, 0U);
    constexpr std::size_t leaderIndex = 2U;
    partiallyLost.blues[1U].available = false;
    Check(!blue::GeneralizedBlueTeamFailed(partiallyLost, parameters, leaderIndex),
        "the loss of one blue out of three is not a failure");
    partiallyLost.blues[0U].available = false;
    Check(!blue::GeneralizedBlueTeamFailed(partiallyLost, parameters, leaderIndex),
        "the loss of two blues out of three is not a failure");
    partiallyLost.blues[2U].available = false;
    Check(blue::GeneralizedBlueTeamFailed(partiallyLost, parameters, leaderIndex),
        "the loss of the last blue is a failure");

    // Dead blues cannot terminate a living leader by drifting beyond bounds;
    // surviving blues must still obey the world boundary.
    auto oneSurvivor = StateFor(2U, 0U);
    oneSurvivor.blues[0U].available = false;
    oneSurvivor.blues[0U].north =
        parameters.hardBoundaryScale * parameters.halfNorth + 100.F;
    Check(!blue::GeneralizedBlueTeamFailed(oneSurvivor, parameters, 1U),
        "a lost blue out of the world is not a failure");
    oneSurvivor.blues[1U].north =
        parameters.hardBoundaryScale * parameters.halfNorth;
    Check(blue::GeneralizedBlueTeamFailed(oneSurvivor, parameters, 1U), "a live blue out of the world is a failure");

    // Same physical losses, different assigned leader: both may continue.
    auto leaderLost = StateFor(3U, 0U);
    leaderLost.blues[0U].available = false;
    Check(!blue::GeneralizedBlueTeamFailed(leaderLost, parameters, 0U), "the loss of the leader is not a failure");
    Check(!blue::GeneralizedBlueTeamFailed(leaderLost, parameters, 1U), "the loss of a teammate is not a failure");
    Check(blue::GeneralizedBlueTeamFailed(leaderLost, parameters, 3U), "a leader that is not in the team is a failure");

    auto solo = StateFor(1U, 0U);
    Check(!blue::GeneralizedBlueTeamFailed(solo, parameters, 0U), "a live blue alone is not a failure");
    solo.blues[0U].available = false;
    Check(blue::GeneralizedBlueTeamFailed(solo, parameters, 0U), "the loss of a blue alone is a failure");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense runtime state", [] {
        TestObservations(1U, 0U, 0U);
        TestObservations(2U, 2U, 1U);
        TestObservations(9U, 10U, 4U);
        TestTrackMasks();
        TestObjectiveThreatLevel();
        TestInvalidStates();
        TestTeamFailure();
    });
}
