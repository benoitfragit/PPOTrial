// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/environment_tests.cpp
 * @brief The copilot environment library as ppokit-run drives it: how an episode that runs
 *        out of time ends for the learner.
 *
 * Why it matters: a time limit reported as a truncation makes PPO bootstrap on a state the
 * critic never trains on (decision 142).
 */
#include "check.hpp"
#include "test_project.hpp"

#include "cloudbreak_layout.hpp"

#include "ppokit/environment/environment_library.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using Layout = task::TaskLayout;
using ppo::examples::cloudbreak::tests::RepositoryProject;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppokit::runtime::StepEnd;

// cloudbreak@9 appends pressure to the actor's own features, before the entity sets.
using TeamInput = Layout::Observation::Team;
static_assert(TeamInput::Offset + static_cast<std::size_t>(TeamInput::Feature::Pressure) == 40);
static_assert(Layout::Observation::Size == 373);
static_assert(Layout::Critic::Own::Size == 185 && Layout::Critic::TeamMean::Size == 185
    && Layout::Critic::TeamMax::Size == 185 && Layout::Critic::Size == 557);

/** @brief A lone patrol of five seconds: nothing but the time limit can end it. */
constexpr char ShortPatrol[] = R"({"blue": 1, "mission": "patrol", "arena_km": 70, "max_seconds": 5})";
constexpr double ShortPatrolSeconds = 5.0;
/** @brief Seconds between two decisions of a copilot (config/arena.json: 10 Hz, five steps). */
constexpr double DecisionSeconds = 0.5;
/** @brief Game steps of one copilot decision (config/mission_control.json "pilot_steps"). */
constexpr int PilotSteps = 5;
/** @brief More decisions than the short patrol lasts: the loop below always ends. */
constexpr std::size_t DecisionBound = 100;

/** @brief Discount of one game step (config/rewards.json "gamma"). */
double GameStepDiscount()
{
    std::ifstream input(RepositoryProject() / "config" / "rewards.json");
    return nlohmann::json::parse(input).at("gamma").get<double>();
}

/**
 * @brief The time limit ends the mission for the learner as a termination, with the Timeout
 *        penalty on that step and no time left in the observation.
 * @details The copilots observe the clock and Timeout is paid at the limit, so the limit is a
 * state like a defeat: nothing follows it. Reported as a truncation, PPO bootstraps on the
 * value of a state the critic is never trained on, and that value chains to the penalty
 * update after update (the critic drifted without bound in training).
 */
void TimeLimitTerminatesTheEpisode()
{
    auto const library = ppokit::environment::EnvironmentLibrary::Open(CLOUDBREAK_ENVIRONMENT_LIBRARY);
    ppokit::environment::Environment environment(library, RepositoryProject(), 1);
    PpokitEnvironmentInfo const& info = environment.Info();
    Check(info.observationSize == Layout::Observation::Size, "the environment exports the actor observation size");
    environment.ApplyCurriculumStage("short-patrol", ShortPatrol);
    std::vector<float> observations(info.agentCapacity * info.observationSize);
    std::vector<float> world(info.agentCapacity * info.worldSize);
    std::vector<std::uint8_t> available(info.agentCapacity);
    // Null actions: the patrol flies straight on at its speed, far from every limit of the arena.
    std::vector<float> const actions(info.agentCapacity * info.actionSize, 0.F);
    std::vector<double> rewards(info.agentCapacity);
    std::vector<double> channels(info.agentCapacity * info.rewardChannels);
    std::vector<double> weights(info.rewardChannels);
    environment.Weights(weights.data());

    environment.Reset(observations.data(), available.data(), world.data());
    StepEnd end = StepEnd::Running;
    std::size_t decisions = 0;
    while (end == StepEnd::Running && decisions < DecisionBound)
    {
        end = environment.Step(actions.data(), observations.data(), available.data(), world.data(), rewards.data(),
            channels.data());
        ++decisions;
        if (end == StepEnd::Running)
        {
            environment.BeginStep(observations.data(), available.data(), world.data());
        }
    }
    auto const timeout = static_cast<std::size_t>(Layout::Reward::Channel::Timeout);
    auto const outOfArena = static_cast<std::size_t>(Layout::Reward::Channel::OutOfArena);
    Check(end == StepEnd::Terminated, "the time limit is reported as a termination, not as a truncation");
    Check(Near(static_cast<double>(decisions) * DecisionSeconds, ShortPatrolSeconds, 1e-9),
        "the episode lasted its five seconds");
    // The limit falls on the last game step of the last decision: its penalty is discounted
    // once per game step before it.
    Check(Near(channels[timeout], -weights[timeout] * std::pow(GameStepDiscount(), PilotSteps - 1)) && Near(channels[outOfArena], 0.0),
        "the last step pays the timeout penalty, and nothing else ended the episode");
    using Clock = Layout::Observation::Clock;
    Check(Near(observations[Clock::Offset + static_cast<std::size_t>(Clock::Feature::TimeRemaining)], 0.0),
        "no time is left in the last observation");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakEnvironmentTests", [] { TimeLimitTerminatesTheEpisode(); });
}
