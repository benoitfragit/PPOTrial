// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/pilot_environment.cpp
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
using Layout = pilot_task::TaskLayout;

/** @brief Episode metrics, in task.json order. */
enum class Metric : std::size_t
{
    Success,
    FlightHeld,
    Tracking,
    HeadingError,
    ClimbError,
    AirspeedError,
    Goals,
    HeadingHeld,
    ClimbHeld,
    AirspeedHeld,
    ReachSeconds,
    SafetyShare,
    LostFloor,
    LostCeiling,
    LostWall,
    Count
};

constexpr std::size_t Channels = Layout::Reward::Count;
constexpr char TrainingStateSchema[] = "cloudbreak.pilot_training_state/1";
/** @brief Stage of a run without curriculum: every axis, the hardest goals. */
constexpr char DefaultStage[] = R"({"axes": {"heading": true, "climb": true, "airspeed": true},
    "hold_s": [4, 10], "heading_change_deg": 120, "climb_deg": 12, "airspeed_mps": [75, 135],
    "max_seconds": 90, "tracking_required": 0.7})";

static_assert(static_cast<std::size_t>(PilotChannel::Count) == Channels, "pilot channels follow task.json");

class PilotEnvironment final
{
public:
    static constexpr std::size_t MetricCount = static_cast<std::size_t>(Metric::Count);
    static constexpr bool ParallelInstances = true;

    PilotEnvironment(std::filesystem::path const& project, std::uint64_t seed)
        : course_(project, CLOUDBREAK_JSBSIM_DATA_ROOT),
          seed_(static_cast<std::uint32_t>(seed)),
          random_(seed_),
          weights_(Layout::Reward::DefaultWeights)
    {
        RequireLearnerDiscount(project, course_.Settings().gamma, "config/pilot.json gamma");
        course_.Configure(ParsePilotStage("default_stage", DefaultStage));
    }

    void Reset(float* observation, float* /*world*/)
    {
        course_.Reset(random_);
        Observe(observation);
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* observation,
        float* /*world*/)
    {
        evaluation_.seed(EvaluationSeed(seed, episode));
        course_.Reset(evaluation_);
        Observe(observation);
    }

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

    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        course_.Configure(ParsePilotStage(name, payload));
        payload_ = payload;
    }

    std::string TrainingState() const
    {
        std::ostringstream random;
        random << random_;
        nlohmann::json const state{{"schema", TrainingStateSchema}, {"stage", course_.Stage().name},
            {"payload", payload_}, {"random", random.str()}};
        return state.dump();
    }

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
    void Observe(float* observation) const
    {
        Unit const& unit = course_.Aircraft();
        WritePilotObservation(unit, course_.Goal(), LoadoutOf(course_.Game(), unit).aircraft.domains,
            course_.State().arena, course_.Settings(), observation);
    }

    PilotCourse course_;
    std::uint32_t seed_;
    std::mt19937 random_;
    /** @brief Generator of the evaluation episode in progress. */
    std::mt19937 evaluation_{};
    std::string payload_ = DefaultStage;
    std::array<double, Channels> weights_;
};

} // namespace

PPOKIT_ENVIRONMENT(PilotEnvironment, "cloudbreak_pilot", Layout::Observation::Size, Layout::Action::Size, Channels, 0)
