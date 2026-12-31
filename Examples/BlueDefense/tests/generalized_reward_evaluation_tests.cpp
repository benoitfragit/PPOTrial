// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/generalized_reward_evaluation_tests.cpp
 * @brief The rewards of a step shared between the blues, and the results of an evaluation episode.
 */
#include "check.hpp"
#include "generalized_cooperative_reward.hpp"
#include "generalized_evaluation_case.hpp"
#include "generalized_evaluation_metrics.hpp"
#include "patrol_core.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <string>

using namespace ppo::examples::bluedefense::defenders;

using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

namespace {

/** @brief One episode's results, under the names of its rates (the campaign means of one episode). */
struct EpisodeMetrics final
{
    std::size_t episodes{};
    float blueSurvivalRate{};
    float redNeutralizationRate{};
    float objectiveSurvivalRate{};
    float leaderPatrolQuality{};
    float formationQuality{};
    float missionSuccessRate{};
    float timeoutRate{};
    float score{};
};

/** @brief Records episodes with EvaluateGeneralizedEpisode, as blue_environment does; keeps the last. */
class EpisodeResults final
{
public:
    void Reset() noexcept { metrics_ = {}; }

    GeneralizedEvaluationStatus Record(BlueTeamRoles const& roles, GeneralizedEvaluationSample const& sample) noexcept
    {
        GeneralizedEpisodeEvaluation episode{};
        GeneralizedEvaluationStatus const status = EvaluateGeneralizedEpisode(roles, sample, episode);
        if (status != GeneralizedEvaluationStatus::Recorded)
            return status;
        ++metrics_.episodes;
        metrics_.blueSurvivalRate = static_cast<float>(episode.blueSurvival);
        metrics_.redNeutralizationRate = static_cast<float>(episode.redNeutralization);
        metrics_.objectiveSurvivalRate = episode.objectiveSurvived ? 1.F : 0.F;
        metrics_.leaderPatrolQuality = static_cast<float>(episode.patrolQuality);
        metrics_.formationQuality = static_cast<float>(episode.formationQuality);
        metrics_.missionSuccessRate = episode.success ? 1.F : 0.F;
        metrics_.timeoutRate = episode.timeout ? 1.F : 0.F;
        metrics_.score = static_cast<float>(GeneralizedEpisodeScore(episode));
        return status;
    }

    EpisodeMetrics Metrics() const noexcept { return metrics_; }

private:
    EpisodeMetrics metrics_{};
};

/** @brief Tolerance of the checks that do not name another one. */
constexpr float kTolerance = 1.0e-6F;

GeneralizedCombatStateMask MakeState(std::size_t const blueCount,
                                     std::size_t const redCount) noexcept
{
    GeneralizedCombatStateMask state{};
    for (std::size_t index = 0U; index < blueCount; ++index)
    {
        state.blueActive[index] = true;
        state.blueAlive[index] = true;
    }
    for (std::size_t index = 0U; index < redCount; ++index)
    {
        state.redActive[index] = true;
        state.redAlive[index] = true;
    }
    state.objectiveAvailable = true;
    return state;
}

float Channel(GeneralizedRewardBreakdown const& breakdown,
              GeneralizedRewardChannel const channel) noexcept
{
    return breakdown.values[static_cast<std::size_t>(channel)];
}

void TestObjectiveThreatPriority()
{
    DefenseSettings const settings{};
    DefenseTrack const objective{0.F, 0.F, 0.F, 0.F, true};
    DefenseTrack const approachingClose{15000.F, 0.F, 3.14159265F, 400.F, true};
    DefenseTrack const approachingFar{120000.F, 0.F, 3.14159265F, 400.F, true};
    float const closeRisk = ObjectiveThreatRisk(settings, approachingClose, objective);
    float const farRisk = ObjectiveThreatRisk(settings, approachingFar, objective);
    Check(closeRisk > farRisk && closeRisk > 0.F, "a close red is a higher risk than a far one");
    // A lost attacker is no danger; an approaching one is more dangerous than
    // a receding one; inside the protected radius the danger is total.
    DefenseTrack attacker{40000.F, 0.F, 0.F, 300.F, false};
    Check(ObjectiveThreatRisk(settings, attacker, objective) == 0.F, "a lost red is no risk");
    attacker.available = true;
    float const receding = ObjectiveThreatRisk(settings, attacker, objective);
    attacker.heading = 3.14159265F;
    float const approaching = ObjectiveThreatRisk(settings, attacker, objective);
    Check(approaching > receding && approaching >= settings.activationRisk,
        "a red that comes closer is a higher risk than one that leaves, above the activation risk");
    attacker.north = 5000.F;
    Check(ObjectiveThreatRisk(settings, attacker, objective) == 1.F,
        "a red inside the protected radius is the highest risk");
    auto const roles = BlueTeamRoles::Create(3U, 0U);
    Check(roles.has_value(), "three blues have a leader and two teammates");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(3U, 2U);
    transition.after = transition.before;
    transition.responsibilities.threatContainment = (closeRisk - farRisk) / 2.F;
    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied,
        "the rewards of the step are computed");
    float const expected = (closeRisk - farRisk) / 2.F;
    for (std::size_t i = 0U; i < 3U; ++i)
        Check(Near(Channel(rewards.perBlue[i], GeneralizedRewardChannel::ThreatContainment), expected, kTolerance),
            "blue_" + std::to_string(i + 1U) + " earns the fall of the threat");
    transition.responsibilities.threatContainment = -expected;
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ThreatContainment), -expected, kTolerance),
        "a threat that grows costs what its fall pays");
}

/** @brief Applies exactly (1 + pre-loss risk) / N on the existing channel. */
void TestThreatWeightedNeutralization()
{
    auto const roles = *BlueTeamRoles::Create(4U, 2U);
    DefenseSettings const defense{};
    DefenseTrack const objective{0.F, 0.F, 0.F, 0.F, true};
    GeneralizedRewardSettings weights{};
    weights.weights.fill(0.F);
    weights.weights[static_cast<std::size_t>(
        GeneralizedRewardChannel::RedNeutralization)] = 2.F;
    weights.weights[static_cast<std::size_t>(
        GeneralizedRewardChannel::ThreatContainment)] = 2.F;
    std::array<float, 3U> const distances{120000.F, 63333.333F, 9999.F};
    std::array<float, 3U> const risks{0.F, 0.5F, 1.F};
    for (std::size_t const redCount : {1U, 4U, 10U})
        for (std::size_t sample = 0U; sample < risks.size(); ++sample)
        {
            std::string const where =
                " (" + std::to_string(redCount) + " reds, risk " + std::to_string(risks[sample]) + ")";
            float const risk = ObjectiveThreatRisk(defense,
                {distances[sample], 0.F, 3.14159265F, 1.F, true}, objective);
            Check(Near(risk, risks[sample], kTolerance), "the distance of the red gives the expected risk" + where);
            GeneralizedRewardTransition transition{};
            transition.before = MakeState(4U, redCount);
            transition.after = transition.before;
            transition.after.redAlive[0] = false;
            transition.responsibilities.redNeutralizationRiskBefore[0] = risk;
            transition.responsibilities.threatContainment = risk
                / static_cast<float>(redCount);
            GeneralizedCooperativeRewards rewards{};
            Check(AggregateGeneralizedCooperativeRewards(roles, transition, weights, rewards)
                        == GeneralizedRewardStatus::Applied
                    && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization),
                        (1.F + risks[sample]) / static_cast<float>(redCount), kTolerance)
                    && Near(rewards.perBlue[0].Total(weights),
                        2.F * (1.F + 2.F * risks[sample]) / static_cast<float>(redCount), kTolerance),
                "a destroyed red pays its share and its risk" + where);
            for (std::size_t index = 0U; index < roles.ActiveBlueCount(); ++index)
            {
                Check(Near(Channel(rewards.perBlue[index], GeneralizedRewardChannel::RedNeutralization),
                            Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization), kTolerance),
                    "blue_" + std::to_string(index + 1U) + " earns the same share of the destroyed red" + where);
            }
            transition.before = transition.after; // No new loss, no second credit.
            transition.responsibilities.threatContainment = 0.F;
            Check(AggregateGeneralizedCooperativeRewards(roles, transition, weights, rewards)
                        == GeneralizedRewardStatus::Applied && rewards.perBlue[0].Total(weights) == 0.F,
                "a red that is already lost pays nothing more" + where);
        }
    GeneralizedRewardTransition simultaneous{};
    simultaneous.before = MakeState(4U, 4U);
    simultaneous.before.redAlive[3] = false; // Delayed or already destroyed.
    simultaneous.after = simultaneous.before;
    simultaneous.after.redAlive.fill(false);
    simultaneous.pendingThreats = true;
    simultaneous.responsibilities.redNeutralizationRiskBefore = {0.F, 0.5F, 1.F, 1.F};
    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(roles, simultaneous, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization), 1.125F, kTolerance),
        "the reds destroyed in the same step pay together, without the one that was not there");
    // Activation is not a neutralization, even with a nonzero risk snapshot.
    simultaneous.before = simultaneous.after;
    simultaneous.after.redAlive[3] = true;
    Check(AggregateGeneralizedCooperativeRewards(roles, simultaneous, {}, rewards) == GeneralizedRewardStatus::Applied
            && Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization) == 0.F,
        "the arrival of a red is not a destruction");
    simultaneous.before = MakeState(4U, 0U);
    simultaneous.after = simultaneous.before;
    Check(AggregateGeneralizedCooperativeRewards(roles, simultaneous, {}, rewards) == GeneralizedRewardStatus::Applied
            && Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization) == 0.F,
        "without a red, no destruction is paid");
    for (float const invalid : {-0.1F, 1.1F, std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN()})
    {
        simultaneous.responsibilities.redNeutralizationRiskBefore[0] = invalid;
        Check(AggregateGeneralizedCooperativeRewards(roles, simultaneous, {}, rewards)
                    == GeneralizedRewardStatus::InvalidSignals,
            "a risk of " + std::to_string(invalid) + " is refused");
    }
}

void TestOneVersusZero()
{
    auto const roles = BlueTeamRoles::Create(1U, 0U);
    Check(roles.has_value(), "a blue alone leads");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(1U, 0U);
    transition.after = transition.before;
    transition.responsibilities.leaderPatrol = 0.8F;
    transition.responsibilities.controlEffort[0] = 0.2F;

    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied,
        "the rewards of the step are computed");
    Check(Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::PatrolTracking), 0.8F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ControlEffort), -0.2F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization), 0.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ObjectiveSurvival), 0.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::MissionOutcome), 0.F, kTolerance),
        "a blue alone earns its patrol and pays its commands, and nothing for a red or for the mission");

    GeneralizedEvaluationSample sample{};
    sample.finalState = transition.after;
    sample.leaderPatrolQuality = 0.8F;
    sample.patrolCompleted = true;
    EpisodeResults evaluation{};
    Check(evaluation.Record(*roles, sample) == GeneralizedEvaluationStatus::Recorded, "the episode is recorded");
    EpisodeMetrics const metrics = evaluation.Metrics();
    Check(metrics.episodes == 1U && Near(metrics.blueSurvivalRate, 1.F, kTolerance)
            && Near(metrics.redNeutralizationRate, 1.F, kTolerance)
            && Near(metrics.objectiveSurvivalRate, 1.F, kTolerance)
            && Near(metrics.leaderPatrolQuality, 0.8F, kTolerance) && Near(metrics.formationQuality, 1.F, kTolerance)
            && Near(metrics.missionSuccessRate, 1.F, kTolerance) && Near(metrics.score, 97.F, kTolerance),
        "the results are those of a complete patrol without a loss");
}

void TestNoRedNeedsCompletedLap()
{
    auto const roles = BlueTeamRoles::Create(2U, 1U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(2U, 0U);
    transition.after = transition.before;
    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::MissionOutcome), 0.F, kTolerance),
        "a lap that is not complete does not pay the mission");

    GeneralizedEvaluationSample sample{};
    sample.finalState = transition.after;
    sample.leaderPatrolQuality = 1.F;
    sample.formationSlotQuality[0] = 1.F;
    EpisodeResults evaluation{};
    Check(evaluation.Record(*roles, sample) == GeneralizedEvaluationStatus::Recorded
            && Near(evaluation.Metrics().missionSuccessRate, 0.F, kTolerance),
        "a lap that is not complete is not a success");

    transition.patrolCompleted = true;
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[roles->LeaderPhysicalIndex()], GeneralizedRewardChannel::MissionOutcome),
                1.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::MissionOutcome), 0.F, kTolerance),
        "a complete lap pays the mission, to the leader only");
    sample.patrolCompleted = true;
    evaluation.Reset();
    Check(evaluation.Record(*roles, sample) == GeneralizedEvaluationStatus::Recorded
            && Near(evaluation.Metrics().missionSuccessRate, 1.F, kTolerance),
        "a complete lap is a success");
}

void TestIndependentRoleAndPursuitWeights()
{
    auto const roles = BlueTeamRoles::Create(2U, 0U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(2U, 1U);
    transition.after = transition.before;
    transition.responsibilities.leaderPatrol = 0.5F;
    transition.responsibilities.formationSlots[0] = -0.25F;
    transition.responsibilities.pursuitProgress = 0.75F;

    GeneralizedRewardSettings settings{};
    settings.weights.fill(0.F);
    settings.weights[static_cast<std::size_t>(
        GeneralizedRewardChannel::PatrolTracking)] = 1.F;
    settings.weights[static_cast<std::size_t>(
        GeneralizedRewardChannel::FormationKeeping)] = 4.F;
    settings.weights[static_cast<std::size_t>(
        GeneralizedRewardChannel::PursuitProgress)] = 2.F;
    GeneralizedCooperativeRewards result{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, settings, result)
                == GeneralizedRewardStatus::Applied,
        "the rewards of the step are computed");

    Check(Near(result.perBlue[0].Total(settings), 2.F, kTolerance)
            && Near(result.perBlue[1].Total(settings), 0.5F, kTolerance)
            && Near(Channel(result.perBlue[0], GeneralizedRewardChannel::PursuitProgress), 0.75F, kTolerance),
        "each role is paid with its own weight, and both share the pursuit");
    transition.responsibilities.pursuitProgress =
        std::numeric_limits<float>::quiet_NaN();
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, settings, result)
                == GeneralizedRewardStatus::InvalidSignals,
        "a pursuit that is not a number is refused");
}

void TestSafetyRewardChannels()
{
    auto const roles = BlueTeamRoles::Create(2U, 0U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(2U, 0U);
    transition.after = transition.before;
    transition.responsibilities.blueSeparation[0] = 0.4F;
    transition.responsibilities.restrictedZoneClearance[0] = 0.2F;
    transition.responsibilities.boundaryClearance[1] = 0.6F;
    transition.responsibilities.lowSpeedRisk[0] = 0.8F;
    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied,
        "the rewards of the step are computed");
    Check(Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSeparation), -0.4F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RestrictedZoneClearance), -0.2F, kTolerance)
            && Near(Channel(rewards.perBlue[1], GeneralizedRewardChannel::BoundaryClearance), -0.6F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::LowSpeedRisk), -0.8F, kTolerance),
        "each risk is paid by the blue that takes it");
    transition.responsibilities.boundaryClearance[1] =
        std::numeric_limits<float>::quiet_NaN();
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards)
                == GeneralizedRewardStatus::InvalidSignals,
        "a boundary risk that is not a number is refused");
    transition.responsibilities.boundaryClearance[1] = 0.F;
    transition.responsibilities.lowSpeedRisk[0] =
        std::numeric_limits<float>::quiet_NaN();
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards)
                == GeneralizedRewardStatus::InvalidSignals,
        "a low speed risk that is not a number is refused");
    transition.responsibilities.lowSpeedRisk[0] = 0.F;
    transition.after.blueAlive[1] = false;
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSurvival), -0.5F, kTolerance)
            && Near(Channel(rewards.perBlue[1], GeneralizedRewardChannel::OwnLoss), -1.F, kTolerance)
            && Near(Channel(rewards.perBlue[1], GeneralizedRewardChannel::BlueSurvival), -0.5F, kTolerance),
        "the team shares the loss of a blue, which also pays its own loss");
    auto const solo = BlueTeamRoles::Create(1U, 0U);
    Check(solo.has_value(), "a blue alone leads");
    transition = {};
    transition.before = MakeState(1U, 0U);
    transition.after = transition.before;
    transition.responsibilities.restrictedZoneClearance[0] = 0.3F;
    Check(AggregateGeneralizedCooperativeRewards(*solo, transition, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RestrictedZoneClearance), -0.3F, kTolerance),
        "a blue alone pays the risk of a red zone");
}

void TestOwnLossNotDiluted()
{
    auto const roles = BlueTeamRoles::Create(4U, 0U);
    Check(roles.has_value(), "four blues have a leader and three teammates");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(4U, 0U);
    transition.after = transition.before;
    transition.after.blueAlive[2] = false;
    GeneralizedRewardSettings weights{};
    weights.weights.fill(0.F);
    weights.weights[static_cast<std::size_t>(
        GeneralizedRewardChannel::OwnLoss)] = 24.F;
    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, weights, rewards)
                == GeneralizedRewardStatus::Applied,
        "the rewards of the step are computed");
    // Own loss is independent of P. The normalized shared loss remains
    // a distinct channel rather than replacing individual loss credit.
    Check(Near(rewards.perBlue[2].Total(weights), -24.F, kTolerance)
            && Near(rewards.perBlue[1].Total(weights), 0.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSurvival), -0.25F, kTolerance),
        "a lost blue pays its whole loss, and each blue its share of the losses of the team");
}

void TestDelayedMissionCredit()
{
    for (std::size_t const count : {1U, 4U, 9U})
    {
        std::string const where = " (" + std::to_string(count) + " blues)";
        auto const roles = BlueTeamRoles::Create(count, 0U);
        Check(roles.has_value(), "the team has a leader" + where);
        GeneralizedRewardTransition transition{};
        transition.before = MakeState(count, 2U);
        transition.after = transition.before;
        transition.after.blueAlive[0] = false;
        GeneralizedCooperativeRewards rewards{};
        Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards)
                    == GeneralizedRewardStatus::Applied
                && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::OwnLoss), -1.F, kTolerance)
                && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSurvival),
                    -1.F / static_cast<float>(count), kTolerance),
            "the loss of a blue is paid in the step that loses it" + where);
        transition.before = transition.after;
        transition.after.objectiveAvailable = false;
        transition.missionFailed = true;
        // Local signals on a dead participant must be ignored.
        transition.responsibilities.controlEffort[0] = 1.F;
        Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards)
                    == GeneralizedRewardStatus::Applied
                && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ObjectiveSurvival), -1.F, kTolerance)
                && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::MissionOutcome), -1.F, kTolerance)
                && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::OwnLoss), 0.F, kTolerance)
                && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ControlEffort), 0.F, kTolerance),
            "the loss of the objective is paid later, also by the lost blue, which pays nothing else" + where);
    }
    Check(kGeneralizedRewardChannelNames.size() == kGeneralizedRewardChannelCount, "each reward channel has a name");
}

void TestTwoVersusTwo()
{
    auto const roles = BlueTeamRoles::Create(2U, 1U);
    Check(roles.has_value(), "two blues have a leader and a teammate");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(2U, 2U);
    transition.after = transition.before;
    transition.after.blueAlive[0] = false;
    transition.after.redAlive[0] = false;
    transition.responsibilities.leaderPatrol = 0.75F;
    transition.responsibilities.formationSlots[0] = -0.25F;
    transition.responsibilities.controlEffort[0] = 0.2F;
    transition.responsibilities.controlEffort[1] = 0.1F;
    transition.timeout = true;

    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied,
        "the rewards of the step are computed");
    Check(Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::FormationKeeping), -0.25F, kTolerance)
            && Near(Channel(rewards.perBlue[1], GeneralizedRewardChannel::PatrolTracking), 0.75F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSurvival), -0.5F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization), 0.5F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::Timeout), -1.F, kTolerance),
        "two blues against two reds earn their role, and share the losses and the timeout");

    GeneralizedRewardTransition objectiveLost = transition;
    objectiveLost.after.objectiveAvailable = false;
    Check(AggregateGeneralizedCooperativeRewards(*roles, objectiveLost, {}, rewards)
                == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ObjectiveSurvival), -1.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::MissionOutcome), -1.F, kTolerance),
        "the loss of the objective is a failure of the mission");

    // A scheduled red remains an episode participant while unavailable, then
    // may become alive at its activation step. This is not a resurrection and
    // must neither invalidate the transition nor count as a neutralization.
    GeneralizedRewardTransition delayedActivation{};
    delayedActivation.before = MakeState(2U, 2U);
    delayedActivation.before.redAlive[1] = false;
    delayedActivation.after = delayedActivation.before;
    delayedActivation.after.redAlive[1] = true;
    Check(AggregateGeneralizedCooperativeRewards(*roles, delayedActivation, {}, rewards)
                == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization), 0.F, kTolerance),
        "the arrival of a red is not a destruction");

    GeneralizedEvaluationSample sample{};
    sample.finalState = transition.after;
    sample.leaderPatrolQuality = 0.75F;
    sample.formationSlotQuality[0] = 1.F;
    sample.timeout = true;
    EpisodeResults evaluation{};
    Check(evaluation.Record(*roles, sample) == GeneralizedEvaluationStatus::Recorded, "the episode is recorded");
    EpisodeMetrics const metrics = evaluation.Metrics();
    Check(Near(metrics.blueSurvivalRate, 0.5F, kTolerance) && Near(metrics.redNeutralizationRate, 0.5F, kTolerance)
            && Near(metrics.leaderPatrolQuality, 0.75F, kTolerance) && Near(metrics.formationQuality, 0.F, kTolerance)
            && Near(metrics.missionSuccessRate, 0.F, kTolerance) && Near(metrics.timeoutRate, 1.F, kTolerance),
        "the results are those of a timeout with half of each team lost");
}

void TestNineVersusTenAndMaskValidation()
{
    auto const roles = BlueTeamRoles::Create(9U, 4U);
    Check(roles.has_value(), "nine blues have a leader and eight teammates");
    GeneralizedRewardTransition transition{};
    transition.before = MakeState(9U, 10U);
    transition.after = transition.before;
    transition.after.blueAlive[2] = false;
    transition.after.blueAlive[7] = false;
    for (std::size_t index = 0U; index < 5U; ++index)
        transition.after.redAlive[index] = false;
    transition.responsibilities.leaderPatrol = 0.5F;
    transition.responsibilities.formationSlots.fill(0.25F);

    GeneralizedCooperativeRewards rewards{};
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSurvival), -2.F / 9.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::RedNeutralization), 0.5F, kTolerance),
        "nine blues share their two losses and the five reds they destroy out of ten");

    GeneralizedEvaluationSample sample{};
    sample.finalState = transition.after;
    sample.leaderPatrolQuality = 0.5F;
    sample.formationSlotQuality.fill(1.F);
    EpisodeResults evaluation{};
    Check(evaluation.Record(*roles, sample) == GeneralizedEvaluationStatus::Recorded, "the episode is recorded");
    EpisodeMetrics const metrics = evaluation.Metrics();
    Check(Near(metrics.blueSurvivalRate, 7.F / 9.F, kTolerance)
            && Near(metrics.redNeutralizationRate, 0.5F, kTolerance)
            && Near(metrics.formationQuality, 0.75F, kTolerance),
        "the rates count nine blues and ten reds");

    // A dead participant keeps shared mission credit but receives no local
    // formation, effort or repeated own-loss cost, and cannot act.
    GeneralizedRewardTransition masked = transition;
    masked.before.blueAlive[0] = false;
    masked.after.blueAlive[0] = false;
    Check(AggregateGeneralizedCooperativeRewards(*roles, masked, {}, rewards) == GeneralizedRewardStatus::Applied
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::BlueSurvival), -2.F / 9.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::OwnLoss), 0.F, kTolerance)
            && Near(Channel(rewards.perBlue[0], GeneralizedRewardChannel::ControlEffort), 0.F, kTolerance),
        "a lost blue keeps its share of the mission, and pays neither its loss again nor its commands");

    // Unused capacity cannot masquerade as a destroyed participant.
    transition.after.blueAlive[8] = false;
    transition.after.blueAlive[0] = true;
    transition.after.blueActive[8] = false;
    transition.after.blueActive[0] = true;
    Check(AggregateGeneralizedCooperativeRewards(*roles, transition, {}, rewards)
                == GeneralizedRewardStatus::InvalidMasks,
        "a step that changes which blues are in the team is refused");
}

void TestPermutationInvarianceAndInvalidQuality()
{
    auto const firstRoles = BlueTeamRoles::Create(3U, 0U);
    auto const permutedRoles = BlueTeamRoles::Create(3U, 2U);
    Check(firstRoles && permutedRoles, "three blues have a leader and two teammates");

    GeneralizedRewardTransition first{};
    first.before = MakeState(3U, 2U);
    first.after = first.before;
    first.after.blueAlive[1] = false; // Slot zero.
    first.after.redAlive[0] = false;
    first.responsibilities.leaderPatrol = 0.8F;
    first.responsibilities.formationSlots[0] = 0.2F;
    first.responsibilities.formationSlots[1] = 0.6F;
    first.responsibilities.controlEffort[0] = 0.1F; // Leader.
    first.responsibilities.controlEffort[1] = 0.2F; // Slot zero.
    first.responsibilities.controlEffort[2] = 0.3F; // Slot one.

    GeneralizedRewardTransition permuted = first;
    permuted.after.blueAlive = {false, true, true};
    permuted.responsibilities.controlEffort[0] = 0.2F; // Slot zero.
    permuted.responsibilities.controlEffort[1] = 0.3F; // Slot one.
    permuted.responsibilities.controlEffort[2] = 0.1F; // Leader.

    GeneralizedCooperativeRewards firstRewards{};
    GeneralizedCooperativeRewards permutedRewards{};
    Check(AggregateGeneralizedCooperativeRewards(*firstRoles, first, {}, firstRewards)
                == GeneralizedRewardStatus::Applied
            && AggregateGeneralizedCooperativeRewards(*permutedRoles, permuted, {}, permutedRewards)
                == GeneralizedRewardStatus::Applied,
        "the rewards of both teams are computed");
    constexpr std::array<std::size_t, 3> permutedIndex{2U, 0U, 1U}; // The leader, slot zero, slot one.
    for (std::size_t blue = 0U; blue < permutedIndex.size(); ++blue)
        for (std::size_t channel = 0U; channel < kGeneralizedRewardChannelCount; ++channel)
            Check(Near(firstRewards.perBlue[blue].values[channel],
                      permutedRewards.perBlue[permutedIndex[blue]].values[channel], kTolerance),
                "the channel " + std::to_string(channel) + " of blue " + std::to_string(blue)
                    + " does not depend on the order of the blues");

    GeneralizedEvaluationSample firstSample{};
    firstSample.finalState = first.after;
    firstSample.leaderPatrolQuality = 0.8F;
    firstSample.formationSlotQuality[0] = 0.2F;
    firstSample.formationSlotQuality[1] = 0.6F;
    GeneralizedEvaluationSample permutedSample = firstSample;
    permutedSample.finalState = permuted.after;

    EpisodeResults firstEvaluation{};
    EpisodeResults permutedEvaluation{};
    Check(firstEvaluation.Record(*firstRoles, firstSample) == GeneralizedEvaluationStatus::Recorded
            && permutedEvaluation.Record(*permutedRoles, permutedSample) == GeneralizedEvaluationStatus::Recorded,
        "both episodes are recorded");
    EpisodeMetrics const firstMetrics = firstEvaluation.Metrics();
    EpisodeMetrics const permutedMetrics =
        permutedEvaluation.Metrics();
    Check(Near(firstMetrics.score, permutedMetrics.score, kTolerance)
            && Near(firstMetrics.blueSurvivalRate, permutedMetrics.blueSurvivalRate, kTolerance)
            && Near(firstMetrics.formationQuality, permutedMetrics.formationQuality, kTolerance),
        "the results do not depend on the order of the blues");

    firstSample.leaderPatrolQuality =
        std::numeric_limits<float>::quiet_NaN();
    Check(firstEvaluation.Record(*firstRoles, firstSample) == GeneralizedEvaluationStatus::InvalidQuality
            && firstEvaluation.Metrics().episodes == 1U,
        "a quality that is not a number is refused, and its episode is not counted");
}

/** @brief The cases of a suite: their seeds, alternating patrol sides and the four phases in turn. */
void TestEvaluationCases()
{
    for (std::size_t episode = 0U; episode < 8U; ++episode)
    {
        auto const seed = static_cast<std::uint32_t>(700U + episode);
        GeneralizedEvaluationCase const test = GeneralizedEvaluationCaseOf(seed, episode);
        Check(test.seed == seed && test.side == (episode % 2U == 0U ? 1 : -1)
                && Near(test.phaseFraction, static_cast<float>((episode / 2U) % 4U) / 4.F, kTolerance),
            "the evaluation case " + std::to_string(episode) + " has its own seed, side and phase");
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense rewards and evaluation", [] {
        TestObjectiveThreatPriority();
        TestThreatWeightedNeutralization();
        TestOneVersusZero();
        TestNoRedNeedsCompletedLap();
        TestDelayedMissionCredit();
        TestTwoVersusTwo();
        TestSafetyRewardChannels();
        TestOwnLossNotDiluted();
        TestIndependentRoleAndPursuitWeights();
        TestNineVersusTenAndMaskValidation();
        TestPermutationInvarianceAndInvalidQuality();
        TestEvaluationCases();
    });
}
