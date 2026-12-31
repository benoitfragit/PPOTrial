// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/RL/Environment/flight_environment_library.cpp
 * @brief The FlightControl3D simulation as an environment DLL for ppokit-run.
 * @details Everything of the example: JSBSim, mission, rewards, observation and the training
 * stream of starts. ppokit-run decides and learns through the project's network DLL, and runs
 * the project's curriculum (curriculum.json).
 *
 * - Action: the task's six values (five Gaussian controls, then the gear Bernoulli draw),
 *   mapped to physical controls by ToControls. The brake acts only while rolling and the
 *   gear only until its extension is latched.
 * - Rewards: the weighted value of each channel of the step (StepResult::rewards).
 * - World (task.json "world", RL/Environment/flight_world.hpp): what the Visualiseur shows of the
 *   simulation: the aircraft, the runway and the deck, the guidance, the mission and the last
 *   episode, the landing, the latest crash (kept across episodes), the episode's reward sums
 *   and the convergence diagnostics over the last complete episode.
 * - Curriculum: a stage of curriculum.json is {"level": n}, a level of the scenario's start
 *   scale ("training.startScale"): training episodes then start up to that level. Without a
 *   stage (no curriculum, or one switched off) the level is the last one: the full task.
 *   Promotion belongs to ppokit-run, which reads the "airborne_stopped" metric: only airborne
 *   episodes measure a level.
 * - Training state (TrainingState / RestoreTrainingState): the level and the training stream
 *   (random engine, next approach side). ppokit-run saves it with each checkpoint of the run
 *   and gives it back when the run resumes, so the weights and the stream of starts resume
 *   together; a fresh run gets the empty state (the full task, until a stage is applied).
 * - Inference (ResetInference): the mix of a campaign at full difficulty, whatever the level. A packaged
 *   actor's state "flight.evaluation_level/1" is accepted when not learning and only sets the level.
 * - Evaluation (the suites of eval/): an episode of a campaign is seeded and its start is
 *   spread over the campaign, Reset(seed, EvaluationStart(episode, episodes, rolling share,
 *   difficulty of the level)). Its metrics (task.json "metrics", in this order): stopped,
 *   touched_down, crashed, timed_out (flags), stop_m and touchdown_m past the threshold (NaN
 *   when they did not happen), the difficulty of the level, and airborne_stopped (stopped,
 *   for an episode that started airborne; NaN for a rolling start).
 */
#include "flight_environment.hpp"
#include "flight_guidance.hpp"
#include "flight_policy.hpp"
#include "flight_world.hpp"

#include "ppokit/artifacts/random_state.hpp"
#include "ppokit/environment/sdk.hpp"
#include "ppokit/environment/run_profile.h"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

// The DLL protocol. ppokit-run loads this library and calls a C API: PPOKIT_ENVIRONMENT (end of file)
// generates its environment/1 entry points from FlightEnvironmentLibrary, and four optional symbols are
// written by hand below it (run profile, inference reset, scenario editor). The caller owns every buffer:
// observation ObservationSize floats, action PolicyOutputs floats, world world::Size floats (may be null),
// reward channels RewardCount doubles, weights RewardCount doubles. One episode is Reset (or
// ResetEvaluation / inference reset) then Step until it returns Terminated or Truncated. The SDK turns
// every C++ exception into an error text, so none crosses the C boundary.
namespace {

namespace flight = ppo::examples::flight;

namespace world = flight::world;
/** @brief Schema of the training state text. */
constexpr char const* TrainingStateSchema = "flight.training_state/1";
/** @brief A binary value, an observation flag or the gear draw, is set above this one. */
constexpr float FlagThreshold = 0.5F;

/** @brief Degrees to radians. */
double Radians(double degrees) noexcept
{
    return degrees * flight::Pi / 180.0;
}

/** @brief The scenario of a project (project.json "settings"). */
std::filesystem::path SettingsOf(std::filesystem::path const& project)
{
    std::optional<std::filesystem::path> const settings = ppokit::schema::LoadProject(project).SettingsFile();
    if (!settings)
    {
        throw std::runtime_error(project.string() + "/project.json names no \"settings\" (the scenario JSON)");
    }
    return *settings;
}

/** @brief A float of the world row from a double, a count or a flag. */
float Value(double value) noexcept
{
    return static_cast<float>(value);
}

/** @brief Aircraft type of a scenario's JSBSim model name (t6texan2 or pc7, as LoadConfig validates). */
world::AircraftKind KindOf(std::string const& aircraft) noexcept
{
    if (aircraft == "pc7")
    {
        return world::Pc7;
    }
    return world::T6Texan2;
}

/**
 * @brief The convergence diagnostics over one window of actions (here an episode): absolute sums,
 *        maxima and saturation counts of the observations and actions, and the reward sums.
 */
struct DiagnosticWindow final
{
    std::uint64_t samples{}; /**< Actions recorded. */
    /** @brief Sum of absolute values per observation slot. */
    std::array<double, flight::ObservationSize> observationAbsoluteSums{};
    std::array<double, flight::ObservationSize> observationMaximumAbsolute{}; /**< Largest absolute value per slot. */
    /** @brief Actions at or above the threshold per slot. */
    std::array<std::uint64_t, flight::ObservationSize> observationSaturations{};
    std::array<double, flight::ContinuousActions> rawAbsoluteSums{}; /**< Sum of absolute raw actions per axis. */
    /** @brief Sum of absolute applied controls per axis. */
    std::array<double, flight::ContinuousActions> appliedAbsoluteSums{};
    /** @brief Saturated raw actions per axis, active axes only. */
    std::array<std::uint64_t, flight::ContinuousActions> rawSaturations{};
    /** @brief Saturated applied controls per axis, active axes only. */
    std::array<std::uint64_t, flight::ContinuousActions> appliedSaturations{};
    std::array<double, flight::RewardCount> rewardSums{}; /**< Sum of each weighted reward channel. */

    /**
     * @brief Adds one action to the window.
     * @param observation Observation the action was chosen on.
     * @param action Raw action and its active axes.
     * @param applied Filtered physical controls after the action.
     * @param step Rewards of the action.
     * @param threshold Fraction of the bound counted as saturated.
     */
    void Record(flight::Observation const& observation, flight::PolicyAction const& action,
        flight::Controls const& applied, flight::StepResult const& step, double threshold) noexcept
    {
        ++samples;
        for (std::size_t slot = 0; slot < flight::ObservationSize; ++slot)
        {
            double const absolute = std::abs(static_cast<double>(observation[slot]));
            observationAbsoluteSums[slot] += absolute;
            observationMaximumAbsolute[slot] = std::max(observationMaximumAbsolute[slot], absolute);
            if (absolute >= threshold * flight::ObservationBound)
            {
                ++observationSaturations[slot];
            }
        }
        std::array<double, flight::ContinuousActions> const physical = flight::Applied(applied);
        for (std::size_t axis = 0; axis < flight::ContinuousActions; ++axis)
        {
            rawAbsoluteSums[axis] += std::abs(action.raw[axis]);
            appliedAbsoluteSums[axis] += std::abs(physical[axis]);
            bool const active = flight::ActiveAxis(axis, action.brakeActive);
            if (active && flight::RawSaturated(axis, action.raw[axis], threshold))
            {
                ++rawSaturations[axis];
            }
            if (active && flight::AppliedSaturated(axis, physical[axis], threshold))
            {
                ++appliedSaturations[axis];
            }
        }
        for (std::size_t channel = 0; channel < flight::RewardCount; ++channel)
        {
            rewardSums[channel] += step.rewards[channel];
        }
    }
};

/** @brief Episodes finished by one environment, and how they ended. */
struct EpisodeCounters final
{
    std::uint64_t episodes{}; /**< Episodes finished. */
    std::uint64_t touchdowns{}; /**< Episodes with a touchdown (rolling starts included). */
    std::uint64_t stops{}; /**< Episodes ended stopped. */
    std::uint64_t crashes{}; /**< Episodes ended in a crash. */
    std::uint64_t timeouts{}; /**< Episodes truncated: time, distance or altitude limit. */
};

/** @brief Indices of the episode metrics, in the order of task.json "metrics". */
enum Metric : std::size_t
{
    StoppedMetric,
    TouchedDownMetric,
    CrashedMetric,
    TimedOutMetric,
    StopMetersMetric,
    TouchdownMetersMetric,
    DifficultyMetric,
    AirborneStoppedMetric,
    MetricTotal,
};

/** @brief 1 for true, 0 for false. */
double Flag(bool value) noexcept
{
    return value ? 1.0 : 0.0;
}

/** @brief A value that applies only when its event happened, else NaN. */
double ValueIf(bool happened, double value) noexcept
{
    if (happened)
    {
        return value;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

/**
 * @brief The level a curriculum stage asks for.
 * @param name Stage name, for the messages.
 * @param payload Stage payload of curriculum.json: exactly {"level": n}.
 * @param levels Levels of the scenario's start scale.
 * @throws std::invalid_argument for another payload or a level outside the scale.
 */
std::size_t StageLevel(std::string const& name, std::string const& payload, std::size_t levels)
{
    std::string const stage = "FlightControl3D curriculum stage '" + name + "'";
    nlohmann::json const document = nlohmann::json::parse(payload, nullptr, false);
    if (!document.is_object() || document.size() != 1 || !document.contains("level")
        || !document.at("level").is_number_unsigned())
    {
        throw std::invalid_argument(stage + ": its payload must be {\"level\": n}");
    }
    std::uint64_t const level = document.at("level").get<std::uint64_t>();
    if (level >= levels)
    {
        throw std::invalid_argument(stage + ": level " + std::to_string(level) + " of a start scale of "
            + std::to_string(levels) + " levels");
    }
    return static_cast<std::size_t>(level);
}

/**
 * @brief Loads a scenario of a project and checks it against the project's other files.
 * @details task.json names the aircraft and contract its checkpoints are trained in, and the
 *          learner of training.json must discount as the rewards do.
 * @param project Project folder.
 * @param scenario Scenario file: the project's own one, or a candidate of the editor.
 * @throws std::exception naming the file at fault.
 */
flight::Config LoadProjectConfig(std::filesystem::path const& project, std::filesystem::path const& scenario)
{
    flight::Config config = flight::LoadConfig(scenario);
    flight::RequireLearnerDiscount(project, scenario, config);
    std::string const contract = flight::EnvironmentContract(config);
    ppokit::schema::TaskSchema const task = ppokit::schema::LoadTaskSchema(project / "task.json");
    if (task.contract != contract)
    {
        throw std::runtime_error(project.string() + ": task.json \"contract\" is '" + task.contract
            + "', the scenario's aircraft and contract are '" + contract + "'");
    }
    return config;
}

/** @brief The environment class behind the C API of the DLL (PPOKIT_ENVIRONMENT): one aircraft, one agent. */
class FlightEnvironmentLibrary final
{
public:
    /** @brief Number of episode metrics, as task.json "metrics". */
    static constexpr std::size_t MetricCount = MetricTotal;
    /**
     * @brief Several flights may step on different threads.
     * @details Holds for the models flown here, t6texan2 and pc7 (neither uses JSBSim's
     * magnetometer nor its MSIS atmosphere, whose tables are shared): each instance owns its
     * JSBSim model, and what JSBSim shares (debug level, unit table) is only written while an
     * instance is created, which ppokit-run does one at a time while no other is called.
     * Another aircraft model must be checked before it flies with this declaration.
     */
    static constexpr bool ParallelInstances = true;

    /** @brief Loads the scenario of the project and JSBSim; starts at the full task.
     * @param project Project folder (project.json, task.json).
     * @param seed Seed of the training stream.
     * @throws std::exception for a missing or invalid scenario, or one that disagrees with task.json or
     *         training.json. */
    FlightEnvironmentLibrary(std::filesystem::path const& project, std::uint64_t seed)
        : config_(LoadProjectConfig(project, SettingsOf(project))),
          environment_(config_, flight::DefaultDataRoot(), static_cast<std::uint32_t>(seed)),
          level_(LastLevel())
    {
        environment_.SetDifficulty(Difficulty());
    }

    /** @brief Starts the next training or play episode from the continuous stream.
     * @param observation Receives ObservationSize values.
     * @param world Receives world::Size values, or null. */
    void Reset(float* observation, float* world)
    {
        evaluating_ = false;
        current_ = environment_.Reset();
        StartEpisode();
        std::copy(current_.begin(), current_.end(), observation);
        WriteWorld(world);
    }

    /** @brief Whether ppokit-run trains (the world's run mode) or plays a packaged actor. */
    void SetLearning(bool learning) noexcept { learning_ = learning; }

    /**
     * @brief A stage of the project's curriculum.json: the level of the start scale the next
     *        episodes start up to.
     * @param name Stage name.
     * @param payload {"level": n}.
     * @throws std::invalid_argument for another payload or a level outside the scale.
     */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        SetLevel(StageLevel(name, payload, Levels()));
    }

    /** @brief The level and the training stream, as JSON. */
    std::string TrainingState() const
    {
        flight::FlightEnvironment::TrainingStream const stream = environment_.SavedTrainingStream();
        nlohmann::json state;
        state["schema"] = TrainingStateSchema;
        state["level"] = level_;
        state["next_side"] = SideName(stream.nextSide);
        state["random"] = ppokit::artifacts::StandardRandomText(stream.random);
        return state.dump();
    }

    /**
     * @brief Resumes a state of TrainingState; the empty state (a fresh run) is the full task,
     *        the training stream staying as the seed started it.
     * @throws std::runtime_error for a state of another schema or out of the start scale.
     */
    void RestoreTrainingState(std::string const& text)
    {
        if (text.empty())
        {
            SetLevel(LastLevel());
        }
        else
        {
            ResumeTrainingState(text);
        }
    }

    /** @brief A validation episode: seeded, its start spread over the campaign up to the level. */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        evaluating_ = true;
        ResetSeeded(seed, episode, episodes, Difficulty(), observation, world);
    }

    /** @brief An inference episode: the full-task mix, whatever level a checkpoint was trained up to. */
    void ResetInference(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        evaluating_ = false;
        ResetSeeded(seed, episode, episodes, flight::FullTaskDifficulty, observation, world);
    }

    /** @brief Metrics of the finished episode, MetricCount values in Metric order. */
    void EpisodeMetrics(double* metrics) const
    {
        flight::MissionState const& mission = environment_.Mission();
        bool const stopped = mission.outcome == flight::Outcome::Stopped;
        metrics[StoppedMetric] = Flag(stopped);
        metrics[TouchedDownMetric] = Flag(mission.touchedDown);
        metrics[CrashedMetric] = Flag(mission.outcome == flight::Outcome::Crash);
        metrics[TimedOutMetric] = Flag(mission.outcome == flight::Outcome::Timeout);
        metrics[StopMetersMetric] = ValueIf(stopped, mission.stopFromThreshold);
        metrics[TouchdownMetersMetric] = ValueIf(mission.touchedDown, mission.touchdownFromThreshold);
        metrics[DifficultyMetric] = Difficulty();
        // Only an airborne start measures a level: a rolling start practises braking alone.
        metrics[AirborneStoppedMetric] = ValueIf(environment_.StartedAirborne(), Flag(stopped));
    }

    /** @brief One policy action. Order: map the action with the flags of the observation it was chosen on,
     * simulate, record, write the new observation and rewards, close the episode, then write the world
     * row, so that the row of a last step already holds that episode's results.
     * @param action PolicyOutputs values.
     * @param observation Receives the new observation.
     * @param world Receives the world row, or null.
     * @param rewardChannels Receives the weighted value of each reward channel.
     * @return Terminated, Truncated or Running. */
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world, double* rewardChannels)
    {
        flight::PolicyAction const policy = ToPolicyAction(action);
        flight::StepResult const step = environment_.Step(flight::ToControls(policy, config_.initial));
        RecordStep(policy, step);
        current_ = environment_.ObservationNow();
        std::copy(current_.begin(), current_.end(), observation);
        std::copy(step.rewards.begin(), step.rewards.end(), rewardChannels);
        bool const ended = step.terminated || step.truncated;
        if (ended)
        {
            FinishEpisode();
        }
        WriteWorld(world);
        if (step.terminated)
        {
            return ppokit::runtime::StepEnd::Terminated;
        }
        return step.truncated ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
    }

    /** @brief Validates every weight first: applied whole or not at all. */
    void SetWeights(double const* weights)
    {
        flight::Config next = config_;
        std::copy(weights, weights + flight::RewardCount, next.reward.weights.begin());
        flight::Validate(next);
        config_ = next;
        environment_.SetRewardSettings(config_.reward);
    }

    /** @brief Copies the active weight of each reward channel. */
    void Weights(double* weights) const
    {
        std::copy(config_.reward.weights.begin(), config_.reward.weights.end(), weights);
    }

private:
    /** @brief Both campaign modes use the same native start geometry and JSBSim instance. */
    void ResetSeeded(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, double frontier,
        float* observation, float* world)
    {
        flight::EpisodeStart const start = flight::EvaluationStart(
            episode, episodes, config_.training.startScale.rolloutStartShare, frontier);
        environment_.Reset(seed, start);
        current_ = environment_.ObservationNow();
        StartEpisode();
        std::copy(current_.begin(), current_.end(), observation);
        WriteWorld(world);
    }

    /** @brief The task's action as the example's policy action, with the axes active in this state. */
    flight::PolicyAction ToPolicyAction(float const* action) const noexcept
    {
        flight::PolicyAction policy;
        for (std::size_t axis = 0; axis < flight::ContinuousActions; ++axis)
        {
            policy.raw[axis] = action[axis];
        }
        policy.brakeActive = current_[flight::RolloutObservation] > FlagThreshold;
        policy.gearActive = current_[flight::GearCommandObservation] <= FlagThreshold;
        policy.gearDown = action[flight::GearOutput] > FlagThreshold;
        return policy;
    }

    /** @brief Clears what belongs to one episode: its reward sums and its diagnostic window. */
    void StartEpisode() noexcept
    {
        episodeRewardSums_.fill(0.0);
        window_ = DiagnosticWindow{};
    }

    /** @brief Adds an action to the episode's reward sums and diagnostics; keeps it as the live one. */
    void RecordStep(flight::PolicyAction const& policy, flight::StepResult const& step) noexcept
    {
        for (std::size_t channel = 0; channel < flight::RewardCount; ++channel)
        {
            episodeRewardSums_[channel] += step.rewards[channel];
        }
        liveObservation_ = current_;
        liveRaw_ = policy.raw;
        window_.Record(current_, policy, environment_.Mission().filteredControls, step,
            config_.diagnostics.saturationThreshold);
    }

    /** @brief The episode ended: it becomes the last one, its window the one shown; a crash is kept. */
    void FinishEpisode() noexcept
    {
        lastEpisode_ = environment_.Mission();
        lastWindow_ = window_;
        CountEpisode(lastEpisode_);
        if (lastEpisode_.outcome != flight::Outcome::Crash)
        {
            return;
        }
        crash_ = environment_.CrashDetails();
        hasCrash_ = true;
        // A non-finite crash keeps its reasons but has no pose to show.
        if (!flight::IsFinite(environment_.Aircraft()))
        {
            return;
        }
        crashAircraft_ = environment_.Aircraft();
        crashRunway_ = environment_.Settings().runway;
        ++crashEvent_;
    }

    /** @brief Counts a finished episode and how it ended. */
    void CountEpisode(flight::MissionState const& episode) noexcept
    {
        ++counters_.episodes;
        counters_.touchdowns += episode.touchedDown ? 1U : 0U;
        counters_.stops += episode.outcome == flight::Outcome::Stopped ? 1U : 0U;
        counters_.crashes += episode.outcome == flight::Outcome::Crash ? 1U : 0U;
        counters_.timeouts += episode.outcome == flight::Outcome::Timeout ? 1U : 0U;
    }

    /** @brief How the run uses this episode (world::RunMode). */
    world::RunMode Mode() const noexcept
    {
        if (evaluating_)
        {
            return world::EvaluationMode;
        }
        return learning_ ? world::TrainMode : world::PlayMode;
    }

    /** @brief Fills the world row in the layout of RL/Environment/flight_world.hpp; does nothing for a null row. */
    void WriteWorld(float* row) const noexcept
    {
        if (row == nullptr)
        {
            return;
        }
        WriteAircraft(row + world::AircraftAt);
        WriteRunway(row);
        WriteGuidance(row + world::GuidanceAt);
        WriteMission(row + world::MissionAt);
        WriteLanding(row + world::LandingAt);
        WriteCrash(row + world::CrashAt);
        WriteRewards(row + world::EpisodeRewardsAt);
        WriteDiagnostics(row + world::DiagnosticsAt);
    }

    /** @brief Writes the "aircraft" group. */
    void WriteAircraft(float* values) const noexcept
    {
        flight::AircraftState const& aircraft = environment_.Aircraft();
        values[world::AircraftNorth] = Value(aircraft.position.north);
        values[world::AircraftEast] = Value(aircraft.position.east);
        values[world::AircraftUp] = Value(aircraft.position.up);
        values[world::AircraftRoll] = Value(aircraft.roll);
        values[world::AircraftPitch] = Value(aircraft.pitch);
        values[world::AircraftHeading] = Value(aircraft.heading);
        values[world::AircraftGear] = Value(aircraft.gearPosition);
        values[world::AircraftAirspeed] = Value(aircraft.airspeed);
    }

    /** @brief The "airfield" and "deck" groups: the runway of the episode, the sea and the deck motion. */
    void WriteRunway(float* row) const noexcept
    {
        flight::Config const& settings = environment_.Settings();
        flight::Runway const& runway = settings.runway;
        float* const airfield = row + world::AirfieldAt;
        airfield[world::RunwayNorth] = Value(runway.origin.north);
        airfield[world::RunwayEast] = Value(runway.origin.east);
        airfield[world::RunwayUp] = Value(runway.origin.up);
        airfield[world::RunwayHeading] = Value(Radians(runway.headingDegrees));
        airfield[world::RunwayLength] = Value(runway.lengthMeters);
        airfield[world::RunwayWidth] = Value(runway.widthMeters);
        flight::DeckState const deck = environment_.CurrentDeck();
        float* const values = row + world::DeckAt;
        values[world::ThresholdHeight] = Value(runway.thresholdHeightMeters);
        values[world::LandingMargin] = Value(runway.landingMarginMeters);
        values[world::Elevation] = Value(runway.elevationMeters);
        values[world::SeaHeight] = Value(settings.runwayRandomization.seaHeightMeters);
        values[world::DeckSpeed] = Value(deck.motion.speedMps);
        values[world::DeckVerticalSpeed] = Value(runway.velocity.up);
        values[world::SwellAmplitude] = Value(deck.motion.swellAmplitudeMeters);
        values[world::SwellPeriod] = Value(deck.motion.swellPeriodSeconds);
        values[world::Heave] = Value(deck.heaveMeters);
        values[world::SwellAngle] = Value(deck.swellAngle);
    }

    /** @brief Writes the "guidance" group, plus the aim point and glide slope. */
    void WriteGuidance(float* values) const noexcept
    {
        flight::Guidance const guidance = environment_.CurrentGuidance();
        values[world::GuidanceMode] = Value(static_cast<double>(guidance.mode));
        values[world::TargetValid] = Value(Flag(guidance.targetValid));
        values[world::TargetSpeed] = Value(guidance.targetSpeed);
        values[world::TargetSlope] = Value(guidance.targetSlope);
        values[world::TargetHeading] = Value(guidance.targetHeading);
        values[world::TargetNorth] = Value(guidance.target.north);
        values[world::TargetEast] = Value(guidance.target.east);
        values[world::TargetUp] = Value(guidance.target.up);
        values[world::DirectionNorth] = Value(guidance.targetDirection.north);
        values[world::DirectionEast] = Value(guidance.targetDirection.east);
        values[world::DirectionUp] = Value(guidance.targetDirection.up);
        values[world::VelocityDirectionNorth] = Value(guidance.velocityDirection.north);
        values[world::VelocityDirectionEast] = Value(guidance.velocityDirection.east);
        values[world::VelocityDirectionUp] = Value(guidance.velocityDirection.up);
        values[world::RelativeAlong] = Value(guidance.relativeVelocity.north);
        values[world::RelativeRight] = Value(guidance.relativeVelocity.east);
        values[world::RelativeUp] = Value(guidance.relativeVelocity.up);
        values[world::Along] = Value(guidance.along);
        values[world::Cross] = Value(guidance.cross);
        values[world::Distance] = Value(guidance.distance);
        values[world::Height] = Value(guidance.height);
        values[world::AimAlong] = Value(flight::AimPointAlongMeters(environment_.Settings()));
        values[world::GlideDegrees] = Value(config_.mission.glideDegrees);
    }

    /** @brief Writes the "mission" group: phase, clocks, applied controls, level and episode counters. */
    void WriteMission(float* values) const noexcept
    {
        flight::MissionState const& mission = environment_.Mission();
        flight::Config const& settings = environment_.Settings();
        values[world::Phase] = Value(static_cast<double>(mission.phase));
        values[world::Outcome] = Value(static_cast<double>(mission.outcome));
        values[world::ElapsedSeconds] = Value(static_cast<double>(mission.steps) * settings.mission.physicsDt);
        values[world::MaximumSeconds] = Value(settings.mission.maxSeconds);
        values[world::LastOutcome] = Value(static_cast<double>(lastEpisode_.outcome));
        values[world::LastSeconds] = Value(static_cast<double>(lastEpisode_.steps) * config_.mission.physicsDt);
        values[world::WeightOnWheels] = Value(Flag(environment_.Aircraft().weightOnWheels));
        values[world::AircraftType] = Value(static_cast<double>(KindOf(config_.aircraft)));
        values[world::Mode] = Value(static_cast<double>(Mode()));
        values[world::StartedAirborne] = Value(Flag(environment_.StartedAirborne()));
        values[world::CurriculumLevel] = Value(static_cast<double>(level_));
        values[world::CurriculumLevels] = Value(static_cast<double>(Levels()));
        values[world::Difficulty] = Value(Difficulty());
        flight::Controls const& applied = mission.filteredControls;
        values[world::AppliedElevator] = Value(applied.elevator);
        values[world::AppliedAileron] = Value(applied.aileron);
        values[world::AppliedRudder] = Value(applied.rudder);
        values[world::AppliedThrottle] = Value(applied.throttle);
        values[world::AppliedBrake] = Value(applied.brake);
        values[world::AppliedFlap] = Value(applied.flap);
        values[world::AppliedGear] = Value(applied.gear);
        values[world::Episodes] = Value(static_cast<double>(counters_.episodes));
        values[world::Touchdowns] = Value(static_cast<double>(counters_.touchdowns));
        values[world::Stops] = Value(static_cast<double>(counters_.stops));
        values[world::Crashes] = Value(static_cast<double>(counters_.crashes));
        values[world::Timeouts] = Value(static_cast<double>(counters_.timeouts));
    }

    /** @brief The touchdown of the current episode once it touched down, else of the last one. */
    void WriteLanding(float* values) const noexcept
    {
        flight::MissionState const& mission = environment_.Mission();
        bool const current = mission.touchedDown;
        flight::MissionState const& result = current ? mission : lastEpisode_;
        values[world::FromCurrentEpisode] = Value(Flag(current));
        values[world::TouchedDown] = Value(Flag(result.touchedDown));
        values[world::TouchdownFromThreshold] = Value(result.touchdownFromThreshold);
        values[world::GroundRoll] = Value(result.groundRoll);
        values[world::TouchdownSink] = Value(result.touchdownSinkMps);
        values[world::TouchdownSpeed] = Value(result.touchdownSpeedMps);
        values[world::TouchdownQuality] = Value(result.touchdownQuality);
        values[world::LandingAreaFactor] = Value(result.landingAreaFactor);
        values[world::ResultOutcome] = Value(static_cast<double>(result.outcome));
        values[world::StopFromThreshold] = Value(result.stopFromThreshold);
    }

    /** @brief Writes the latest crash: every condition with its value and limit, the pose and the runway. */
    void WriteCrash(float* values) const noexcept
    {
        values[world::HasCrash] = Value(Flag(hasCrash_));
        values[world::CrashEvent] = Value(static_cast<double>(crashEvent_));
        for (std::size_t reason = 0; reason < flight::CrashReasonCount; ++reason)
        {
            flight::CrashCondition const& condition = crash_.conditions[reason];
            float* const entry = values + world::CrashConditions + reason * world::CrashConditionValues;
            entry[0] = Value(Flag(condition.failed));
            entry[1] = Value(condition.value);
            entry[2] = Value(condition.limit);
        }
        values[world::CrashAircraftNorth] = Value(crashAircraft_.position.north);
        values[world::CrashAircraftEast] = Value(crashAircraft_.position.east);
        values[world::CrashAircraftUp] = Value(crashAircraft_.position.up);
        values[world::CrashAircraftRoll] = Value(crashAircraft_.roll);
        values[world::CrashAircraftPitch] = Value(crashAircraft_.pitch);
        values[world::CrashAircraftHeading] = Value(crashAircraft_.heading);
        values[world::CrashAircraftGear] = Value(crashAircraft_.gearPosition);
        values[world::CrashRunwayNorth] = Value(crashRunway_.origin.north);
        values[world::CrashRunwayEast] = Value(crashRunway_.origin.east);
        values[world::CrashRunwayUp] = Value(crashRunway_.origin.up);
        values[world::CrashRunwayHeading] = Value(Radians(crashRunway_.headingDegrees));
    }

    /** @brief Writes the reward sums of the episode and the active weights. */
    void WriteRewards(float* values) const noexcept
    {
        for (std::size_t channel = 0; channel < flight::RewardCount; ++channel)
        {
            values[world::EpisodeSums + channel] = Value(episodeRewardSums_[channel]);
            values[world::ActiveWeights + channel] = Value(config_.reward.weights[channel]);
        }
    }

    /** @brief The live values of the last action and the window of the last complete episode. */
    void WriteDiagnostics(float* values) const noexcept
    {
        values[world::DiagnosticsEnabled] = Value(Flag(config_.diagnostics.enabled));
        values[world::SaturationThreshold] = Value(config_.diagnostics.saturationThreshold);
        values[world::WindowSamples] = Value(static_cast<double>(lastWindow_.samples));
        double const samples = static_cast<double>(std::max<std::uint64_t>(lastWindow_.samples, 1));
        for (std::size_t slot = 0; slot < flight::ObservationSize; ++slot)
        {
            values[world::LiveObservation + slot] = liveObservation_[slot];
            values[world::ObservationMeanAbsolute + slot] = Value(lastWindow_.observationAbsoluteSums[slot] / samples);
            values[world::ObservationMaximumAbsolute + slot] = Value(lastWindow_.observationMaximumAbsolute[slot]);
            values[world::ObservationSaturations + slot] =
                Value(static_cast<double>(lastWindow_.observationSaturations[slot]));
        }
        for (std::size_t axis = 0; axis < flight::ContinuousActions; ++axis)
        {
            values[world::LiveRawAction + axis] = Value(liveRaw_[axis]);
            values[world::RawMeanAbsolute + axis] = Value(lastWindow_.rawAbsoluteSums[axis] / samples);
            values[world::AppliedMeanAbsolute + axis] = Value(lastWindow_.appliedAbsoluteSums[axis] / samples);
            values[world::RawSaturations + axis] = Value(static_cast<double>(lastWindow_.rawSaturations[axis]));
            values[world::AppliedSaturations + axis] = Value(static_cast<double>(lastWindow_.appliedSaturations[axis]));
        }
        for (std::size_t channel = 0; channel < flight::RewardCount; ++channel)
        {
            values[world::RewardMeans + channel] = Value(lastWindow_.rewardSums[channel] / samples);
        }
    }

    /** @brief Levels of the scenario's start scale: the approach levels, then one per stage. */
    std::size_t Levels() const noexcept { return flight::StartLevels(config_.training.startScale); }

    /** @brief The last level of the start scale: the full task. */
    std::size_t LastLevel() const noexcept { return Levels() - 1; }

    /** @brief Start difficulty of the level, in [0, 1]: 1 at the last level. */
    double Difficulty() const noexcept
    {
        if (Levels() <= 1)
        {
            return flight::FullTaskDifficulty;
        }
        return static_cast<double>(level_) / static_cast<double>(LastLevel());
    }

    /** @brief Training episodes start up to `level` from the next episode on. */
    void SetLevel(std::size_t level) noexcept
    {
        level_ = level;
        environment_.SetDifficulty(Difficulty());
    }

    /** @brief Name of an approach side in the training state. */
    static char const* SideName(flight::ApproachSide side) noexcept
    {
        if (side == flight::ApproachSide::Right)
        {
            return "right";
        }
        return "left";
    }

    /** @brief Approach side of its name.
     * @throws std::runtime_error for another name. */
    static flight::ApproachSide ParseSide(std::string const& name)
    {
        if (name == "left")
        {
            return flight::ApproachSide::Left;
        }
        if (name == "right")
        {
            return flight::ApproachSide::Right;
        }
        throw std::runtime_error("FlightControl3D training state: unknown approach side '" + name + "'");
    }

    /**
     * @brief A level of a saved state.
     * @throws std::runtime_error for a level outside the scenario's start scale.
     */
    std::size_t SavedLevel(nlohmann::json const& state) const
    {
        nlohmann::json const& level = state.at("level");
        if (!level.is_number_unsigned() || level.get<std::uint64_t>() >= Levels())
        {
            throw std::runtime_error("FlightControl3D training state: its level is outside the start scale of "
                + std::to_string(Levels()) + " levels");
        }
        return level.get<std::size_t>();
    }

    /** @brief Reads a TrainingState text: the stream and the level are validated, then applied. */
    void ResumeTrainingState(std::string const& text)
    {
        nlohmann::json state;
        try
        {
            state = nlohmann::json::parse(text);
        }
        catch (nlohmann::json::exception const& error)
        {
            throw std::runtime_error(std::string("FlightControl3D training state: ") + error.what());
        }
        auto const schema = state.value("schema", std::string());
        // A packaged actor has an evaluation level, but owns no training stream.
        if (!learning_ && schema == "flight.evaluation_level/1")
        {
            SetLevel(SavedLevel(state));
            return;
        }
        if (schema != TrainingStateSchema)
        {
            throw std::runtime_error("FlightControl3D training state: not a " + std::string(TrainingStateSchema));
        }
        flight::FlightEnvironment::TrainingStream stream;
        stream.nextSide = ParseSide(state.at("next_side").get<std::string>());
        stream.random = ppokit::artifacts::ParseRandomText(
            state.at("random").get<std::string>(), "FlightControl3D training state");
        std::size_t const level = SavedLevel(state);
        environment_.ResumeTrainingStream(stream);
        SetLevel(level);
    }

    flight::Config config_; /**< Scenario, with the current reward weights. */
    flight::FlightEnvironment environment_; /**< Simulation and training stream. */
    /** @brief Level of the start scale the episodes start up to: a curriculum stage, else the last one. */
    std::size_t level_;
    flight::Observation current_{}; /**< Observation the next action is chosen on. */
    /** @brief The episode belongs to an evaluation campaign (the world's run mode). */
    bool evaluating_ = false;
    /** @brief ppokit-run trains (set_learning 1, the default) or plays. */
    bool learning_ = true;
    /** @brief Weighted reward of each channel since the episode started. */
    std::array<double, flight::RewardCount> episodeRewardSums_{};
    /** @brief The last finished episode (Flying before the first ends). */
    flight::MissionState lastEpisode_{};
    /** @brief Diagnostics of the episode in progress, and of the last complete one (shown). */
    DiagnosticWindow window_{};
    DiagnosticWindow lastWindow_{}; /**< Window of the last complete episode, the one shown. */
    /** @brief Observation and raw action of the last action. */
    flight::Observation liveObservation_{};
    std::array<double, flight::ContinuousActions> liveRaw_{}; /**< Raw continuous action of the last step. */
    EpisodeCounters counters_{}; /**< Episodes finished so far. */
    /** @brief The latest crash: its conditions, and its pose when it was finite (counted by crashEvent_). */
    bool hasCrash_ = false;
    std::uint64_t crashEvent_ = 0; /**< Count of crashes with a finite pose. */
    flight::CrashDiagnostic crash_{}; /**< Conditions of the latest crash. */
    flight::AircraftState crashAircraft_{}; /**< Pose of the latest finite crash. */
    flight::Runway crashRunway_{}; /**< Runway of that pose. */
};

} // namespace

PPOKIT_ENVIRONMENT(FlightEnvironmentLibrary, "flight_control_3d", ppo::examples::flight::ObservationSize,
    ppo::examples::flight::PolicyOutputs, ppo::examples::flight::RewardCount, ppo::examples::flight::world::Size)

/**
 * @brief Resolve runner defaults from the same validated scenario used by the simulator.
 * @details Takes the project folder and the completed updates of the run (they change the training
 * seed, flight::TrainingSeed); fills `profile` with the training target, checkpoint period, seeds and
 * inference campaign. Returns 0, or 1 with the message in `error` (`errorSize` bytes).
 */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_run_profile_v1(char const* project, std::uint64_t update,
    PpokitRunProfileV1* profile, char* error, std::size_t errorSize)
{
    try
    {
        auto const config = LoadProjectConfig(project, SettingsOf(project));
        auto const& training = config.training;
        *profile = {training.maxUpdates, training.checkpointEvery, flight::TrainingSeed(training.seed, update),
            training.randomizeEnvironmentSeed, training.resume, config.evaluation.seed,
            static_cast<std::uint32_t>(config.evaluation.episodes)};
        return 0;
    }
    catch (std::exception const& failure)
    {
        ppokit::environment::sdk::CopyError(failure.what(), error, errorSize);
    }
    catch (...)
    {
        ppokit::environment::sdk::CopyError("unknown FlightControl3D run profile error", error, errorSize);
    }
    return 1;
}

/**
 * @brief Declare the existing flight scenario editor's allowed fields in the provider.
 * @param pointer JSON pointer of a value of the scenario.
 * @return 1 for the initial, mission, runway, runwayRandomization and start scale values, except the
 *         number of levels; 0 otherwise.
 */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_scenario_editable_v1(char const* pointer)
{
    std::string_view const key(pointer);
    for (std::string_view const prefix : {"/initial/", "/mission/", "/runway/", "/runwayRandomization/"})
        if (key.substr(0, prefix.size()) == prefix) return 1;
    constexpr std::string_view startScale = "/training/startScale/";
    return key.substr(0, startScale.size()) == startScale && key != "/training/startScale/levels" ? 1 : 0;
}

/** @brief Validate a candidate scenario with exactly the checks of the run that will load it. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_validate_scenario_v1(
    char const* project, char const* candidate, char* error, std::size_t errorSize)
{
    try
    {
        (void)LoadProjectConfig(project, candidate);
        return 0;
    }
    catch (std::exception const& failure)
    {
        ppokit::environment::sdk::CopyError(failure.what(), error, errorSize);
    }
    catch (...)
    {
        ppokit::environment::sdk::CopyError("unknown scenario validation error", error, errorSize);
    }
    return 1;
}

/** @brief Apply the inference start without counting it as a training or validation episode. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_reset_inference_v1(PpokitEnvironment* handle,
    std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
    std::uint8_t* available, float* world)
{
    return ppokit::environment::sdk::Guarded<FlightEnvironmentLibrary>(handle, [&](FlightEnvironmentLibrary& env) {
        env.ResetInference(seed, episode, episodes, observations, world);
        available[0] = 1;
    });
}
