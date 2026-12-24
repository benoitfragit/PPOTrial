// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_config.hpp
 * @brief Strict, versioned scenario configuration of FlightControl3D.
 *
 * Role in the chain: the scenario JSON (scenario.json of a project in Examples/FlightControl3D/projects)
 * is parsed once by LoadConfig into a Config value that every stage reads: the simulator
 * (time step, aircraft), the mission (limits), the rewards (weights), the spawns (start
 * envelope), the run profile of ppokit-run (budget, seeds) and the diagnostics.
 *
 * Not here: the loaded Config is changed only in two ways. The environment DLL replaces reward
 * weights on a request of the studio (see flight_reward_tuning.hpp), and FlightEnvironment
 * works on a per-episode copy whose runway pose is redrawn (and moved with a moving deck).
 *
 * The task-defining JSON sections form the checkpoint signature. A change of meaning of an input or
 * output needs a new contract version (flight_config.cpp, ContractVersion). Some structs are
 * filled by aggregate initialization, so their member order matters to the parser.
 *
 * The "training" section also holds PPO hyperparameters. This example validates them, but
 * only reads the seeds, the budget, "gamma" and the start scale (see TrainingSettings):
 * the learner's own settings are in the project's training.json and network.json.
 *
 * Units are encoded in the field names (Meters, Mps, Degrees, Seconds); fields without a
 * suffix are documented individually.
 *
 * Read next: flight_config.cpp (parsing and validation), flight_types.hpp.
 */
#pragma once

#include "flight_aircraft_performance.hpp"
#include "flight_types.hpp"
#include <filesystem>
#include <string>
#include <vector>

namespace ppo::examples::flight {

/**
 * @brief Static runway pose and dimensions; the origin is the threshold centre on the deck surface.
 *
 * Read from the "runway" JSON section; origin and headingDegrees are then redrawn for each
 * episode by SampleRunway.
 */
struct Runway final
{
    /** @brief Geodetic latitude of the local tangent frame origin, in degrees, |value| < 85. */
    double latitudeDegrees{};
    /** @brief Geodetic longitude of the local tangent frame origin, in degrees, in [-180, 180]. */
    double longitudeDegrees{};
    /** @brief Height of the local frame origin above the WGS84 ellipsoid, in metres. */
    double elevationMeters{};
    /** @brief Runway true heading, clockwise from north, in degrees, in [0, 360). */
    double headingDegrees{};
    /** @brief Runway length from the threshold to the far end, in metres. */
    double lengthMeters{};
    /** @brief Runway width, in metres; smaller than the length. */
    double widthMeters{};
    /** @brief Height at which the glide plane crosses the threshold, in metres. */
    double thresholdHeightMeters{};
    /** @brief Extra landable surface around each runway edge, in metres. */
    double landingMarginMeters{};
    /** @brief Threshold centre on the deck in the world frame, in metres (set per episode). */
    Vec3 origin{};
    /**
     * @brief World velocity of the deck, in metres per second.
     *
     * Zero for a static deck; a moving-deck stage updates it with the origin at every
     * physics substep, see MovedDeck.
     */
    Vec3 velocity{};
};

/** @brief Closed interval [minimum, maximum], read from a two-element JSON array. */
struct Range final
{
    /** @brief Lower bound, in the unit of the field that holds the range. */
    double minimum{};
    /** @brief Upper bound, not below minimum. */
    double maximum{};
};

/** @brief Per-episode runway pose randomization ("runwayRandomization" JSON section). */
struct RunwayRandomization final
{
    /** @brief Uniform north offset of the threshold, in metres. */
    Range northMeters{};
    /** @brief Uniform east offset of the threshold, in metres. */
    Range eastMeters{};
    /** @brief Uniform offset added to the runway heading, in degrees, within [-180, 180]. */
    Range headingOffsetDegrees{};
    /** @brief Uniform deck height above the local frame origin, in metres. */
    Range deckHeightMeters{};
    /** @brief Height of the sea surrounding the deck, in metres; below every deck height. */
    double seaHeightMeters{};
};

/** @brief Simulation, phase and landing-limit settings ("mission" JSON section). */
struct MissionSettings final
{
    /** @brief JSBSim integration step, in seconds, in [0.001, 0.02]. */
    double physicsDt{};
    /** @brief First-order continuous control filter time constant, in seconds, in (0, 10]. */
    double controlFilterTimeConstantSeconds{};
    /** @brief Fraction of the requested rudder command available while airborne, in [0, 1]. */
    double airborneRudderAuthority{1.0};
    /** @brief Episode time limit, in seconds; reaching it truncates the episode. */
    double maxSeconds{};
    /** @brief Horizontal distance from the threshold that truncates the episode, in metres. */
    double maxDistanceMeters{};
    /** @brief Height above the deck that truncates the episode, in metres. */
    double maxAltitudeMeters{};
    /** @brief Physics substeps per policy action (10 substeps of 0.01 s = one 0.1 s action). */
    std::size_t actionSubsteps{};
    /** @brief Glide-plane slope, in degrees, in (0, 10). */
    double glideDegrees{};
    /** @brief Calibrated approach speed far out, in metres per second. */
    double approachSpeed{};
    /** @brief Calibrated speed reached on short final and at the flare, in metres per second. */
    double flareSpeed{};
    /** @brief Height below which the commanded descent blends into the contact sink, in metres. */
    double flareHeightMeters{};
    /** @brief Maximum safe sink rate at touchdown, in metres per second. */
    double maxTouchdownSink{};
    /** @brief Maximum safe ground speed at touchdown, in metres per second. */
    double maxTouchdownSpeed{};
    /** @brief Maximum absolute deck-relative bank at touchdown, in degrees. */
    double maxTouchdownRollDegrees{};
    /** @brief Maximum deck-relative pitch at touchdown, in degrees. */
    double maxTouchdownPitchDegrees{};
    /** @brief Minimum deck-relative pitch at touchdown, in degrees. */
    double minTouchdownPitchDegrees{};
    /** @brief Maximum absolute heading error relative to the runway at touchdown, in degrees. */
    double maxTouchdownHeadingDegrees{};
    /** @brief Minimum normalized gear extension accepted at contact, in (0, 1]. */
    double gearDownMinimum{};
    /** @brief Contact height of the geometric fallback detector (no wheel data), in metres. */
    double contactHeightMeters{};
    /** @brief Ground speed below which the aircraft counts as stopped, in metres per second. */
    double stoppedSpeed{};
    /** @brief Time to remain stopped on all wheels before the Stop outcome, in seconds. */
    double stoppedHoldSeconds{};
};

/** @brief Already-landed start used to practise braking on the runway. */
struct RolloutStartSettings final
{
    /** @brief Initial ground speed, in metres per second. */
    Range speedMps{};
    /** @brief Initial distance past the threshold, in metres. */
    Range alongMeters{};
    /** @brief Initial lateral offset, in metres, within a quarter of the runway width. */
    Range crossMeters{};
};

/** @brief Airborne start envelope around the 3-degree approach plane, relative to the runway. */
struct InitialSettings final
{
    /** @brief Start distance from the threshold at difficulty 1, in metres. */
    Range distanceMeters{};
    /** @brief Bearing of the start from the extended centreline at difficulty 1, in degrees. */
    Range bearingDegrees{};
    /** @brief Heading offset from the runway heading at difficulty 1, in degrees. */
    Range headingOffsetDegrees{};
    /** @brief Uniform height offset from the approach plane, in metres. */
    double heightOffsetMeters{};
    /** @brief Uniform airspeed offset around the approach speed, in metres per second. */
    double speedToleranceMps{};
    /** @brief Uniform initial bank amplitude, in degrees. */
    double rollDegrees{};
    /** @brief Uniform flight-path angle offset around the glide slope, in degrees. */
    double slopeToleranceDegrees{};
    /** @brief Initial pitch attitude, in degrees. */
    Range pitchDegrees{};
    /** @brief Envelope of the already-landed starts. */
    RolloutStartSettings rolloutStart{};
    /**
     * @brief Trimmed 3-degree approach controls: the initial airborne commands
     * and the controls a zero actor output requests.
     */
    double throttle{};
    /** @brief Trim of the elevator command, in (-1, 1); a positive command pitches the nose down. */
    double elevatorTrim{};
    /** @brief Flap command in flight, in [0, 1]. */
    double approachFlap{};
    /** @brief Flap command on the ground, in [0, 1]. */
    double rolloutFlap{};
    /** @brief Propeller advance command, in [0, 1]. */
    double propeller{};
    /** @brief Mixture command, in [0, 1]. */
    double mixture{1.0};
};

/** @brief Reward weights and the Path shaping scale ("reward" JSON section). */
struct RewardSettings final
{
    /** @brief Weight of each channel, in Reward order; Crash is non-positive, the others non-negative. */
    std::array<double, RewardCount> weights{};
    /** @brief Distance at which the Path potential reaches half its weight, in metres. */
    double pathTolerance{};
};

/** @brief Kind of airborne start of a stage of the start scale. */
enum class StageKind : std::uint8_t
{
    /** @brief Direct approach from a wider, higher or farther envelope than the approach levels. */
    Approach,
    /** @brief Downwind abeam the runway, then base and final gates. */
    Pattern,
    /** @brief One racetrack lap around a holding fix on the extended centreline, then the approach. */
    Holding
};

/** @brief Pattern route: downwind end, past the threshold (negative), in metres. */
inline constexpr double PatternDownwindEndAlongMeters = -3000.0;
/** @brief Pattern route: base gate, past the threshold (negative), in metres. */
inline constexpr double PatternBaseAlongMeters = -6000.0;
/** @brief Pattern route: lateral offset of the base gate as a fraction of the downwind offset. */
inline constexpr double PatternBaseOffsetFraction = 0.6;
/**
 * @brief Pattern route: final gate on the extended centreline, past the threshold (negative), in metres.
 *
 * Far enough out for the approach to remove the residual lateral offset before the threshold.
 */
inline constexpr double PatternFinalAlongMeters = -7000.0;

/**
 * @brief Deck motion during the episodes of a stage (optional "deckMotion" object of a stage).
 *
 * The deck moves forward along the runway heading at a constant speed, like a ship under
 * way, and heaves vertically in a sinusoidal swell; it stays level. All zero is a static deck.
 */
struct DeckMotionSettings final
{
    /** @brief Forward speed of the deck along the runway heading, in metres per second. */
    double speedMps{};
    /** @brief Amplitude of the vertical swell heave, in metres. */
    double swellAmplitudeMeters{};
    /** @brief Period of the swell heave, in seconds; unused without a swell amplitude. */
    double swellPeriodSeconds{};

    /** @brief True when the deck translates or heaves. */
    bool Moving() const noexcept
    {
        return speedMps > 0 || swellAmplitudeMeters > 0;
    }
};

/** @brief Deck motion of an episode as shown by the Visualiseur. */
struct DeckState final
{
    /** @brief Forward speed and swell of the episode; all zero for a static deck. */
    DeckMotionSettings motion{};
    /** @brief Current deck height above its mean height, in metres. */
    double heaveMeters{};
    /** @brief Current swell angle 2 pi t / period + phase, in radians; the heave is amplitude * sin. */
    double swellAngle{};
};

/**
 * @brief One stage of starts beyond the approach levels ("startScale.stages" JSON array).
 *
 * Fields that a kind does not use are left at zero and absent from its JSON object.
 */
struct StageSettings final
{
    /** @brief Log and display name. */
    std::string name;
    /** @brief Shape of the start and of the route, which decides which fields below are used. */
    StageKind kind{StageKind::Approach};
    /** @brief Approach: start distance from the threshold, in metres. */
    Range distanceMeters{};
    /** @brief Approach: bearing of the start from the extended centreline, in degrees. */
    Range bearingDegrees{};
    /** @brief Pattern and holding: start distance past the threshold, in metres (negative before it). */
    Range startAlongMeters{};
    /** @brief Pattern: downwind offset from the centreline; holding: start offset; in metres. */
    Range lateralMeters{};
    /**
     * @brief Heading offset from the nominal heading of the start, in degrees. Approach: from
     *        the runway heading, positive toward the extended centreline; pattern and holding:
     *        clockwise from the leg heading.
     */
    Range headingOffsetDegrees{};
    /** @brief Approach: height above the glide plane; pattern and holding: height above the deck; in metres. */
    Range heightMeters{};
    /** @brief Holding: fix position on the extended centreline, past the threshold (negative), in metres. */
    double fixAlongMeters{};
    /** @brief Holding: length of the outbound leg, in metres. */
    double outboundMeters{};
    /** @brief Holding: distance between the inbound and outbound legs, in metres. */
    double holdingWidthMeters{};
    /** @brief Share of the stage starts with the gear retracted, in [0, 1]. */
    double gearUpShare{};
    /** @brief Deck motion of the stage episodes; a static deck when the stage omits "deckMotion". */
    DeckMotionSettings deckMotion{};
};

/**
 * @brief Difficulty scale of the episode starts ("training.startScale" JSON section).
 *
 * The scale runs over the approach levels, from a short aligned final to the full
 * configured start envelope, then over the stages. Difficulty 1 is the top of the scale, the
 * full task: training and evaluation draws then spread over every level below it. The
 * project's curriculum.json chooses the level training starts up to; validations evaluate the
 * mix up to that level.
 */
struct StartScaleSettings final
{
    /** @brief Start distance range at difficulty 0, in metres. */
    Range firstDistanceMeters{};
    /** @brief Number of approach levels, from the short aligned final to the full start envelope. */
    std::size_t levels{1};
    /** @brief Share of training episodes that start already landed, to practise braking. */
    double rolloutStartShare{};
    /** @brief Stages after the approach levels, in order of difficulty. */
    std::vector<StageSettings> stages;
};

/** @brief Levels of the start scale: the approach levels followed by one level per stage. */
inline std::size_t StartLevels(StartScaleSettings const& settings) noexcept
{
    return settings.levels + settings.stages.size();
}

/**
 * @brief PPO, checkpoint and start-scale settings ("training" JSON section).
 *
 * Read by this example: seed, randomizeEnvironmentSeed, maxUpdates, checkpointEvery and resume
 * (the run profile given to ppokit-run), gamma (shaping) and startScale. The other fields are
 * parsed and validated only; ppokit-run takes its PPO settings from training.json.
 */
struct TrainingSettings final
{
    /** @brief Base of the training environment seeds (TrainingSeed); default seed of FlightEnvironment. */
    std::uint32_t seed{};
    /** @brief Draw a fresh environment seed for each training session when enabled. */
    bool randomizeEnvironmentSeed{};
    /** @brief Transitions collected per PPO update. */
    std::size_t rolloutSteps{};
    /** @brief Transitions per minibatch; divides rolloutSteps. */
    std::size_t minibatch{};
    /** @brief Passes over the rollout per update. */
    std::size_t epochs{};
    /** @brief Total (or additional, see TrainingBudget) PPO update budget. */
    std::size_t maxUpdates{};
    /** @brief Updates between two saves of the latest checkpoint. */
    std::size_t checkpointEvery{};
    /** @brief Width of each of the two hidden layers: 32, 64, 128 or 256. */
    std::size_t hiddenWidth{};
    /** @brief Adam learning rate of the actor. */
    double actorRate{};
    /** @brief Adam learning rate of the critic. */
    double criticRate{};
    /**
     * @brief Discount factor per action (0.1 s in the T6 project), in (0, 1].
     *
     * The environment discounts the potential shaping with it, so it has to equal "ppo.gamma"
     * of training.json for the shaping to telescope; nothing here checks that.
     */
    double gamma{};
    /** @brief GAE lambda, in [0, 1]. */
    double lambda{};
    /** @brief PPO ratio clip epsilon, in (0, 1). */
    double clip{};
    /** @brief Entropy bonus coefficient. */
    double entropy{};
    /** @brief Target for the sampled old-to-new minibatch KL; skip above 1.5 times this value. */
    double targetKl{0.02};
    /** @brief Adam decay of the first moment, in [0, 1). */
    double adamBeta1{};
    /** @brief Adam decay of the second moment, in [0, 1). */
    double adamBeta2{};
    /** @brief Adam denominator offset, positive. */
    double adamEpsilon{};
    /** @brief Resume from the latest checkpoint when it exists. */
    bool resume{};
    /** @brief Relative checkpoint directory, without "..". */
    std::string checkpointDirectory;
    /** @brief Difficulty scale of the episode starts. */
    StartScaleSettings startScale{};
};

/** @brief Optional bounded telemetry used to diagnose failed convergence. */
struct DiagnosticsSettings final
{
    /** @brief Shows the convergence diagnostics in the viewer (a flag of the world row). */
    bool enabled{};
    /** @brief Updates between two diagnostic log lines; validated, not read by this example. */
    std::size_t logEveryUpdates{1};
    /** @brief Fraction of the bound above which a value counts as saturated, in [0.5, 1]. */
    double saturationThreshold{0.98};
};

/** @brief Project options outside the checkpoint signature ("runtime" JSON section). */
struct RuntimeSettings final
{
    /** @brief Unthrottled desktop execution; parsed, not read by this example's code. */
    bool maxSpeed{};
    /**
     * @brief Selects the archived 2 km centreline look-ahead instead of 1.2 km.
     *
     * Set for projects predating the 1.2 km profile. It changes the guidance, so the
     * environment contract string differs ("-centreline1200" marks the current profile).
     */
    bool legacyCentreline = false;
};

/**
 * @brief Independent validation campaigns ("evaluation" JSON section).
 *
 * seed and episodes go to ppokit-run in the run profile; the period and the pass criterion
 * of a campaign are set in the project's eval/validation.json.
 */
struct EvaluationSettings final
{
    /** @brief Seed of the first validation episode; episode i uses seed + i. */
    std::uint32_t seed{};
    /** @brief Episodes per validation campaign. */
    std::size_t episodes{};
    /** @brief Updates between two validation campaigns. */
    std::size_t everyUpdates{};
    /** @brief Stop rate required to qualify as BEST, in [0, 1]. */
    double minimumSuccessRate{};
};

/** @brief Complete validated scenario. */
struct Config final
{
    /** @brief Runway geometry ("runway"); in an episode copy, its pose and deck velocity. */
    Runway runway{};
    /** @brief Ranges of the episode runway pose. */
    RunwayRandomization runwayRandomization{};
    /** @brief Time step, speeds, limits. */
    MissionSettings mission{};
    /** @brief Start envelopes and trimmed controls. */
    InitialSettings initial{};
    /** @brief Reward weights and Path scale. */
    RewardSettings reward{};
    /** @brief PPO, run budget and start scale. */
    TrainingSettings training{};
    /** @brief Validation campaign. */
    EvaluationSettings evaluation{};
    /** @brief Convergence telemetry. */
    DiagnosticsSettings diagnostics{};
    /** @brief Options outside the signature. */
    RuntimeSettings runtime{};
    /** @brief JSBSim aircraft model name. */
    std::string aircraft;
    /** @brief Model-derived performance of the aircraft, resolved from its name when loading. */
    AircraftPerformance performance{};
    /** @brief Canonical JSON of every task-defining setting; only unit tests compare it. */
    std::string checkpointSignature;

    /** @brief Duration of one policy action, in seconds (physicsDt * actionSubsteps). */
    double StepSeconds() const noexcept
    {
        return mission.physicsDt * static_cast<double>(mission.actionSubsteps);
    }
};

/**
 * @brief Loads and validates a scenario.
 *
 * Strict versioned JSON: missing, unknown and non-finite fields are errors.
 * @param path Scenario JSON file.
 * @return Validated configuration with its checkpoint signature.
 * @throws std::invalid_argument for an invalid document, std::exception for unreadable JSON.
 */
Config LoadConfig(std::filesystem::path const& path);

/**
 * @brief The environment a policy of this configuration is trained in, as task.json
 *        "contract" names it: the aircraft and the version of the observation and guidance
 *        contract, e.g. "t6texan2@8-centreline1200". Checkpoints of another contract are refused.
 */
std::string EnvironmentContract(Config const& config);

/**
 * @brief Checks the cross-field invariants of a configuration.
 * @param config Configuration to validate.
 * @throws std::invalid_argument naming the first violated rule.
 */
void Validate(Config const& config);

/**
 * @brief Checks whether a stored learner can warm-start the current training contract.
 * @param stored Serialized checkpoint signature from the stored learner.
 * @param current Serialized checkpoint signature for the requested session.
 * @return True when only reward weights or start ranges differ; BEST still requires an exact contract.
 */
bool CompatibleTrainingSignature(std::string const& stored, std::string const& current);

} // namespace ppo::examples::flight
