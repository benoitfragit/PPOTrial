/**
 * @file Examples/Cloudbreak/tests/environment_tests.cpp
 * @brief The copilot environment library as ppokit-run drives it: how an episode that runs
 *        out of time ends for the learner, and the metrics that tell how a patrol was flown
 *        and where an aircraft was lost.
 */
#include "check.hpp"
#include "test_project.hpp"

#include "cloudbreak_layout.hpp"

#include "ppokit/environment/environment_library.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using Layout = task::TaskLayout;
using ppo::examples::cloudbreak::tests::RepositoryProject;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppokit::runtime::StepEnd;

/** @brief A lone patrol of five seconds: nothing but the time limit can end it. */
constexpr char ShortPatrol[] = R"({"blue": 1, "mission": "patrol", "arena_km": 15, "max_seconds": 5})";
constexpr double ShortPatrolSeconds = 5.0;
/** @brief Seconds between two decisions of a copilot (config/arena.json: 10 Hz, two steps). */
constexpr double DecisionSeconds = 0.2;
/** @brief More decisions than the short patrol lasts: the loop below always ends. */
constexpr std::size_t DecisionBound = 100;

/** @brief A lone patrol of one minute: a dive from any start altitude reaches the floor before the limit. */
constexpr char MinutePatrol[] = R"({"blue": 1, "mission": "patrol", "arena_km": 15, "max_seconds": 60})";
/** @brief More decisions than the minute lasts. */
constexpr std::size_t MinuteDecisionBound = 400;
/** @brief Height of the arena's floor under the first patrol's racetrack (config/arena.json: 1400 m - 300 m). */
constexpr double FloorUnderTrack = 1100.0;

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
    // The limit falls on the second game step of the last decision: its penalty is discounted once.
    Check(Near(channels[timeout], -weights[timeout] * GameStepDiscount()) && Near(channels[outOfArena], 0.0),
        "the last step pays the timeout penalty, and nothing else ended the episode");
    using Clock = Layout::Observation::Clock;
    Check(Near(observations[Clock::Offset + static_cast<std::size_t>(Clock::Feature::TimeRemaining)], 0.0),
        "no time is left in the last observation");
}

/**
 * @brief The metrics of a patrol episode reach the reports under their own names: where the
 *        aircraft was lost, and how its leader flew relative to its racetrack.
 * @details The environment writes its metrics by index, in the order of task.json "metrics".
 * A leader that dives from the start is lost at the floor (not at the ceiling or a wall); its
 * flight is recorded under its racetrack, as far from it as the floor is, outside its
 * corridor at the end, and it validated no gate it did not also give back.
 */
void DiveIsReportedByThePatrolMetrics()
{
    auto const library = ppokit::environment::EnvironmentLibrary::Open(CLOUDBREAK_ENVIRONMENT_LIBRARY);
    ppokit::environment::Environment environment(library, RepositoryProject(), 1);
    PpokitEnvironmentInfo const& info = environment.Info();
    environment.ApplyCurriculumStage("minute-patrol", MinutePatrol);
    std::vector<float> observations(info.agentCapacity * info.observationSize);
    std::vector<float> world(info.agentCapacity * info.worldSize);
    std::vector<std::uint8_t> available(info.agentCapacity);
    std::vector<float> actions(info.agentCapacity * info.actionSize, 0.F);
    // The steepest dive a copilot can ask, on the heading and at the airspeed of the null action.
    actions[static_cast<std::size_t>(Layout::Action::Component::Climb)] = -1.F;
    std::vector<double> rewards(info.agentCapacity);
    std::vector<double> channels(info.agentCapacity * info.rewardChannels);

    environment.Reset(observations.data(), available.data(), world.data());
    StepEnd end = StepEnd::Running;
    std::size_t decisions = 0;
    while (end == StepEnd::Running && decisions < MinuteDecisionBound)
    {
        end = environment.Step(actions.data(), observations.data(), available.data(), world.data(), rewards.data(),
            channels.data());
        ++decisions;
        if (end == StepEnd::Running)
        {
            environment.BeginStep(observations.data(), available.data(), world.data());
        }
    }
    std::vector<double> metrics(info.metricCount);
    environment.EpisodeMetrics(metrics.data());
    auto const task = ppokit::schema::LoadTaskSchema(RepositoryProject() / "task.json");
    Check(task.metrics.size() == metrics.size(), "the environment reports the metrics task.json declares");
    auto const metric = [&](std::string const& name) {
        for (std::size_t index = 0; index < task.metrics.size() && index < metrics.size(); ++index)
        {
            if (task.metrics[index].name == name)
            {
                return metrics[index];
            }
        }
        return std::numeric_limits<double>::quiet_NaN();
    };
    Check(end == StepEnd::Terminated && Near(metric("defeat"), 1.0), "the dive loses the lone aircraft: a defeat");
    Check(Near(metric("losses_boundary"), 1.0) && Near(metric("losses_floor"), 1.0), "it is lost at the floor");
    Check(Near(metric("losses_ceiling"), 0.0) && Near(metric("losses_wall"), 0.0),
        "and neither at the ceiling nor at a wall");
    Check(metric("track_height_m") < 0.0, "its flight is recorded under its racetrack");
    Check(metric("track_distance_max_m") > FloorUnderTrack - 100.0
            && metric("track_distance_max_m") < FloorUnderTrack + 6000.0
            && metric("track_distance_m") > 0.0 && metric("track_distance_m") <= metric("track_distance_max_m"),
        "it ends as far from its racetrack as the floor is, and its mean distance is below its largest");
    Check(metric("in_corridor") >= 0.0 && metric("in_corridor") < 1.0,
        "the share of the time inside the corridor is a share, and the dive leaves the corridor");
    Check(Near(metric("gates_validated"), metric("gates_forfeited")) && Near(metric("laps"), 0.0),
        "no gate is kept by a lap that ends under the corridor");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakEnvironmentTests", [] {
        TimeLimitTerminatesTheEpisode();
        DiveIsReportedByThePatrolMetrics();
    });
}
