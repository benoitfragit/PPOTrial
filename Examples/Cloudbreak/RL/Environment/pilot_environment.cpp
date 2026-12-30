// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Environment/pilot_environment.cpp
 * @brief The environment DLL of the CloudbreakPilot project: single-agent PPO on the pilot's
 *        course (pilot_course.hpp). The policy it trains is the neural pilot a Cloudbreak
 *        match can fly its aircraft with (config/mission_control.json "pilot").
 * @details
 * - Action: the four control actions of the game (pitch, roll, yaw, power), in [-1, 1].
 * - Observation: pilot_observation.hpp.
 * - Episode ends: the loss of the aircraft terminates it, the stage's time limit truncates it.
 * - Rewards, paid per second with the shape of FlightControl3D's path term: Direction, Climb
 *   and Speed (nearness of the heading, of the climb angle and of the airspeed), Loss (event).
 * - Determinism: one generator per environment, seeded by ppokit-run, saved in the training
 *   state; an evaluation episode draws from a generator made of its seed and its place.
 * - Why the time limit truncates here: nothing is lost when a course ends on its clock, and the
 *   pilot does not observe the clock. The learner then values the flight as if it went on. The
 *   copilot's time limit is a termination, because it sees the clock and pays for reaching it
 *   (RL/Environment/environment.cpp, decision 142).
 *
 * This file only translates between PPOKit's interface and the course; the rules, the goals and
 * the rewards are in pilot_course.cpp.
 */
#include "cloudbreak_pilot_layout.hpp"
#include "combat_rules.hpp"
#include "config_reader.hpp"
#include "pilot_course.hpp"
#include "pilot_observation.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

using namespace ppo::examples::cloudbreak;
/** @brief Offsets, names and default weights generated from the pilot project's task.json. */
using Layout = pilot_task::TaskLayout;

/** @brief Episode metrics, in task.json order; a share is in [0, 1], a flag is 0 or 1. */
enum class Metric : std::size_t
{
    /** @brief The aircraft was kept and its tracking reached the stage's requirement. */
    Success,
    /** @brief The aircraft was not lost. */
    FlightHeld,
    /** @brief Share of the settled steps held on the three axes together; 0 for a lost aircraft. */
    Tracking,
    /** @brief Mean absolute heading error once settled, in degrees. */
    HeadingError,
    /** @brief Mean absolute climb-angle error once settled, in degrees. */
    ClimbError,
    /** @brief Mean absolute airspeed error once settled, in m/s. */
    AirspeedError,
    /** @brief Goals given. */
    Goals,
    /** @brief Share of the settled steps held in heading. */
    HeadingHeld,
    /** @brief Share of the settled steps held in climb angle. */
    ClimbHeld,
    /** @brief Share of the settled steps held in airspeed. */
    AirspeedHeld,
    /** @brief Mean time to hold a goal first, over the goals that were held, in seconds. */
    ReachSeconds,
    /** @brief Share of the steps whose climb goal the course's safety steered. */
    SafetyShare,
    /** @brief The aircraft was lost at the floor. */
    LostFloor,
    /** @brief The aircraft was lost at the ceiling. */
    LostCeiling,
    /** @brief The aircraft was lost elsewhere in an arena with walls: always 0 on this course. */
    LostWall,
    /** @brief Number of metrics, not a metric. */
    Count
};

/** @brief Number of reward channels in task.json. */
constexpr std::size_t Channels = Layout::Reward::Count;
/** @brief Schema of the saved state: a state of another schema is refused. */
constexpr char TrainingStateSchema[] = "cloudbreak.pilot_training_state/1";
/** @brief Stage of a run without curriculum: the three axes change together. */
constexpr char DefaultStage[] = R"({"axes": {"heading": true, "climb": true, "airspeed": true},
    "hold_s": [4, 10], "heading_change_deg": 120, "climb_deg": 12, "airspeed_mps": [75, 135],
    "max_seconds": 90, "tracking_required": 0.7})";

static_assert(static_cast<std::size_t>(PilotChannel::Count) == Channels, "pilot channels follow task.json");

/**
 * @brief One course behind PPOKit's environment interface (ppokit/environment/sdk.hpp).
 * @details PPOKit runs many of them side by side and learns from them together.
 */
class PilotEnvironment final
{
public:
    /** @brief Number of episode metrics. */
    static constexpr std::size_t MetricCount = static_cast<std::size_t>(Metric::Count);
    /** @brief Two environments share nothing that changes: they may be stepped by different threads. */
    static constexpr bool ParallelInstances = true;

    /**
     * @brief Loads the course and sets the default stage.
     * @param project Folder of the pilot project.
     * @param seed Seed of the training episodes of this environment.
     * @throws ConfigError or std::runtime_error, also when training.json discounts otherwise
     *         than config/pilot.json: the audits would report another return than the learned one.
     */
    PilotEnvironment(std::filesystem::path const& project, std::uint64_t seed)
        : course_(project, CLOUDBREAK_JSBSIM_DATA_ROOT),
          seed_(static_cast<std::uint32_t>(seed)),
          random_(seed_),
          weights_(Layout::Reward::DefaultWeights)
    {
        RequireLearnerDiscount(project, course_.Settings().gamma, "config/pilot.json gamma");
        course_.Configure(ParsePilotStage("default_stage", DefaultStage));
    }

    /** @brief Starts a training episode, drawn from the environment's own generator. */
    void Reset(float* observation, float* /*world*/)
    {
        course_.Reset(random_);
        Observe(observation);
    }

    /**
     * @brief Starts episode `episode` of an evaluation of seed `seed`.
     * @details It draws from its own generator: the same scenario whatever the environment that
     *          plays it, and an evaluation leaves the training episodes as they would have been.
     */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* observation,
        float* /*world*/)
    {
        evaluation_.seed(EvaluationSeed(seed, episode));
        course_.Reset(evaluation_);
        Observe(observation);
    }

    /**
     * @brief Flies one decision step and writes the observation of the next.
     * @param action The four control actions of the policy.
     * @param observation Receives the next observation; after the last step, the final one.
     * @param rewardChannels Receives each channel, weighted; their sum is the reward.
     * @return Terminated for a lost aircraft, Truncated at the time limit, Running otherwise.
     */
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* /*world*/, double* rewardChannels)
    {
        std::array<double, ControlActions> controls{};
        for (std::size_t axis = 0; axis < ControlActions; ++axis)
        {
            controls[axis] = action[Layout::Action::Controls::Offset + axis];
        }
        PilotChannelValues const raw = course_.Step(controls);
        for (std::size_t channel = 0; channel < Channels; ++channel)
        {
            rewardChannels[channel] = weights_[channel] * raw[channel];
        }
        Observe(observation);
        if (course_.Terminated())
        {
            return ppokit::runtime::StepEnd::Terminated;
        }
        return course_.Ended() ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
    }

    /** @brief Writes the metrics of the episode, in the order of Metric; NaN where nothing was measured. */
    void EpisodeMetrics(double* metrics) const
    {
        PilotEpisode const& episode = course_.Episode();
        std::fill(metrics, metrics + MetricCount, std::numeric_limits<double>::quiet_NaN());
        auto const set = [metrics](Metric metric, double value) { metrics[static_cast<std::size_t>(metric)] = value; };
        set(Metric::Success, course_.Succeeded() ? 1.0 : 0.0);
        set(Metric::FlightHeld, episode.lost ? 0.0 : 1.0);
        set(Metric::Goals, static_cast<double>(episode.goals));
        // A lost aircraft held nothing: its tracking counts 0 in the gate's mean.
        set(Metric::Tracking, episode.lost ? 0.0 : episode.Tracking());
        if (episode.settledSteps > 0)
        {
            double const steps = static_cast<double>(episode.settledSteps);
            set(Metric::HeadingError, episode.headingError / steps / ppo::shared::math3d::DegreesToRadians);
            set(Metric::ClimbError, episode.climbError / steps / ppo::shared::math3d::DegreesToRadians);
            set(Metric::AirspeedError, episode.airspeedError / steps);
            set(Metric::HeadingHeld, episode.Share(episode.headingHeldSteps));
            set(Metric::ClimbHeld, episode.Share(episode.climbHeldSteps));
            set(Metric::AirspeedHeld, episode.Share(episode.airspeedHeldSteps));
        }
        if (episode.goalsReached > 0)
        {
            set(Metric::ReachSeconds, episode.reachSeconds / episode.goalsReached);
        }
        if (episode.steps > 0)
        {
            set(Metric::SafetyShare, static_cast<double>(episode.safetySteps) / episode.steps);
        }
        set(Metric::LostFloor, episode.lostAtFloor ? 1.0 : 0.0);
        set(Metric::LostCeiling, episode.lostAtCeiling ? 1.0 : 0.0);
        set(Metric::LostWall, episode.lostAtWall ? 1.0 : 0.0);
    }

    /** @brief Changes the reward weights, one per channel. @throws std::invalid_argument for one that is not finite. */
    void SetWeights(double const* weights)
    {
        for (std::size_t channel = 0; channel < Channels; ++channel)
        {
            if (!std::isfinite(weights[channel]))
            {
                throw std::invalid_argument("reward weights must be finite numbers");
            }
        }
        std::copy(weights, weights + Channels, weights_.begin());
    }

    /** @brief Writes the reward weights in use, one per channel. */
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

    /** @brief Sets the stage of the next episodes and keeps its payload for the saved state. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        course_.Configure(ParsePilotStage(name, payload));
        payload_ = payload;
    }

    /**
     * @brief What a resumed run needs to draw the same episodes: the stage and the generator.
     * @details The episode in progress is not saved: a resumed run starts a new one.
     */
    std::string TrainingState() const
    {
        std::ostringstream random;
        random << random_;
        nlohmann::json const state{{"schema", TrainingStateSchema}, {"stage", course_.Stage().name},
            {"payload", payload_}, {"random", random.str()}};
        return state.dump();
    }

    /**
     * @brief Restores a saved state; an empty text is a run that starts from nothing.
     * @throws std::runtime_error for a state of another schema or without a valid generator.
     */
    void RestoreTrainingState(std::string const& text)
    {
        if (text.empty())
        {
            random_.seed(seed_);
            payload_ = DefaultStage;
            course_.Configure(ParsePilotStage("default_stage", DefaultStage));
            return;
        }
        nlohmann::json const state = nlohmann::json::parse(text);
        if (state.value("schema", std::string()) != TrainingStateSchema)
        {
            throw std::runtime_error("CloudbreakPilot: the training state is not a " + std::string(TrainingStateSchema));
        }
        std::istringstream random(state.at("random").get<std::string>());
        random >> random_;
        if (random.fail())
        {
            throw std::runtime_error("CloudbreakPilot: the training state holds no valid random generator");
        }
        payload_ = state.at("payload").get<std::string>();
        course_.Configure(ParsePilotStage(state.at("stage").get<std::string>(), payload_));
    }

private:
    /** @brief Writes what the pilot sees before its next action. */
    void Observe(float* observation) const
    {
        Unit const& unit = course_.Aircraft();
        WritePilotObservation(unit, course_.Goal(), LoadoutOf(course_.Game(), unit).aircraft.domains,
            course_.State().arena, course_.Settings(), observation);
    }

    /** @brief The course this environment flies. */
    PilotCourse course_;
    /** @brief Seed of the training episodes, kept to start again from nothing. */
    std::uint32_t seed_;
    /** @brief Generator of the training episodes. */
    std::mt19937 random_;
    /** @brief Generator of the evaluation episode in progress. */
    std::mt19937 evaluation_{};
    /** @brief Payload of the stage in progress, as given: it is saved with the training state. */
    std::string payload_ = DefaultStage;
    /** @brief Weight of each reward channel. */
    std::array<double, Channels> weights_;
};

} // namespace

PPOKIT_ENVIRONMENT(PilotEnvironment, "cloudbreak_pilot", Layout::Observation::Size, Layout::Action::Size, Channels, 0)
