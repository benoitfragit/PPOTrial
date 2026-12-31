// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_config.cpp
 * @brief Reads the scenario JSON section by section, then validates the cross-field rules.
 *
 * Role in the chain: first stage of every run; produces the Config every later stage reads and,
 * on request, its environment contract string ("aircraft@version"), which the environment DLL
 * compares with task.json "contract".
 *
 * Why it is strict: a missing, unknown, mistyped or out-of-bounds field is an error, so a
 * misspelt setting cannot be silently ignored. Every message names the file, the key and the
 * faulty value: "<file>: mission.glideDegrees: 12 must be below 10". The settings that never had
 * an effect here (the learner's are in training.json) are no longer written; an older file which
 * still holds them loads, and they are ignored. Two parts are optional:
 * "runtime.centrelineInterceptMeters" (absent means the archived 2 km guidance) and the
 * "deckMotion" object of a stage (absent means a static deck).
 *
 * Read next: flight_config.hpp (field meanings and units).
 */
#include "flight_config.hpp"
#include "flight_aircraft_performance.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ppo::examples::flight {
namespace {
/** @brief JSON document type of the scenario file. */
using Json = nlohmann::json;

/**
 * @brief Version of the observation, action, guidance, reward and spawn semantics stored in checkpoints.
 *
 * Bump it when the meaning of a network input or output changes without any JSON field
 * changing, so that older checkpoints are refused. Version 8 has the geometric holding
 * guidance.
 */
constexpr int ContractVersion = 8;
/** @brief Accepted value of the scenario "formatVersion" field. */
constexpr int ConfigurationFormatVersion = 2;

// Upper bounds of the integer fields. They only reject absurd values; the
// physical and numerical rules live in the Validate* functions below.
/** @brief Most physics substeps per policy action. */
constexpr std::size_t MaximumActionSubsteps = 100;
/** @brief Most approach levels of the start scale. */
constexpr std::size_t MaximumStartLevels = 100;
/** @brief Most stages after the approach levels. */
constexpr std::size_t MaximumStartStages = 16;
/** @brief Largest update count: budget and periods expressed in updates. */
constexpr std::size_t MaximumUpdateCount = 100000000;
/** @brief Most episodes per evaluation campaign. */
constexpr std::size_t MaximumEvaluationEpisodes = 1000000;

// Validation limits, with their origin.
/** @brief Latitude limit of the local tangent frame, in degrees (avoids the poles). */
constexpr double MaximumAbsoluteLatitudeDegrees = 85.0;
/** @brief Longitude limit, in degrees. */
constexpr double MaximumAbsoluteLongitudeDegrees = 180.0;
/** @brief One turn, in degrees; runway headings lie in [0, 360). */
constexpr double FullTurnDegrees = 360.0;
/** @brief Half a turn, in degrees; largest heading offset on either side. */
constexpr double HalfTurnDegrees = 180.0;
/** @brief A right angle, in degrees; bounds bearings, pitch and heading limits. */
constexpr double QuarterTurnDegrees = 90.0;
/** @brief Largest accepted landable margin around the runway, in metres. */
constexpr double MaximumLandingMarginMeters = 10000.0;
/** @brief Accepted JSBSim step range, in seconds (1 kHz to 50 Hz). */
constexpr double MinimumPhysicsDtSeconds = 0.001;
/** @brief Coarsest accepted JSBSim step, in seconds. */
constexpr double MaximumPhysicsDtSeconds = 0.02;
/** @brief Longest policy action, in seconds. */
constexpr double MaximumActionSeconds = 0.5;
/** @brief Slowest accepted control filter, in seconds. */
constexpr double MaximumFilterTimeConstantSeconds = 10.0;
/** @brief Longest episode, one simulated day, in seconds. */
constexpr double MaximumEpisodeSeconds = 86400.0;
/** @brief Steepest accepted glide slope (and slope plus tolerance), in degrees. */
constexpr double MaximumGlideDegrees = 10.0;
/** @brief Largest accepted initial bank amplitude, in degrees. */
constexpr double MaximumInitialRollDegrees = 30.0;
/** @brief Largest accepted absolute initial pitch, in degrees. */
constexpr double MaximumAbsoluteInitialPitchDegrees = 15.0;
/** @brief Rolling starts stay within width / RolloutCrossWidthDivisor of the centreline (a quarter width). */
constexpr double RolloutCrossWidthDivisor = 4.0;
/** @brief Highest stage start or gate above the deck, in metres (below the observed height range of 2 km). */
constexpr double MaximumStageHeightMeters = 1500.0;
/** @brief Largest stage lateral offset, in metres (below the observed cross range of 5 km). */
constexpr double MaximumStageCrossMeters = 4000.0;
/** @brief Smallest distance between route gates, in metres (more than three gate radii). */
constexpr double MinimumGateSpacingMeters = 1000.0;
/** @brief Fastest deck, in metres per second (about 30 knots, a carrier at full speed). */
constexpr double MaximumDeckSpeedMps = 15.0;
/** @brief Largest swell heave amplitude, in metres (a rough sea for a large deck). */
constexpr double MaximumSwellAmplitudeMeters = 3.0;
/** @brief Accepted swell periods, in seconds (wind sea to long ocean swell). */
constexpr double MinimumSwellPeriodSeconds = 4.0;
/** @brief Longest accepted swell period, in seconds. */
constexpr double MaximumSwellPeriodSeconds = 30.0;
/** @brief Shortest start distance of the first level of the start scale, in metres. */
constexpr double MinimumFirstStartDistanceMeters = 1000.0;
/** @brief Accepted saturation threshold range of the diagnostics. */
constexpr double MinimumSaturationThreshold = 0.5;
/** @brief Upper bound of the diagnostics saturation threshold. */
constexpr double MaximumSaturationThreshold = 1.0;

/** @brief Throws "<where>: <reason>": the key of a setting, or the file (LoadConfig puts it before the key). */
[[noreturn]] void Fail(std::string const& where, std::string const& reason)
{
    throw std::invalid_argument(where + ": " + reason);
}

/**
 * @brief Reads a JSON file.
 * @throws std::invalid_argument naming the file when it is missing or is not JSON.
 */
Json ReadDocument(std::filesystem::path const& file)
{
    std::ifstream stream(file);
    if (!stream)
    {
        Fail(file.string(), "cannot open the file");
    }
    try
    {
        Json document;
        stream >> document;
        return document;
    }
    catch (Json::exception const& failure)
    {
        Fail(file.string(), std::string("not valid JSON: ") + failure.what());
    }
}

/** @brief A number without trailing zeros, for the messages. */
std::string Text(double value)
{
    constexpr int SignificantDigits = 12;
    std::ostringstream stream;
    stream.precision(SignificantDigits);
    stream << value;
    return stream.str();
}

/** @brief One JSON object of the scenario, with its dotted path for the messages. */
struct Section final
{
    Json const& object; /**< Owned by the document LoadConfig reads. */
    std::string path;   /**< Empty for the root. */
};

/** @brief Dotted path of a key of a section. */
std::string PathOf(Section const& section, std::string const& key)
{
    return section.path.empty() ? key : section.path + "." + key;
}

/** @brief Refuses a key outside `names`: a misspelt setting is never silently ignored. */
void Keys(Section const& section, std::vector<std::string> const& names)
{
    for (auto const& item : section.object.items())
    {
        if (std::find(names.begin(), names.end(), item.key()) == names.end())
        {
            Fail(PathOf(section, item.key()), "unknown field");
        }
    }
}

/** @brief The value of a key, which must be there. */
Json const& Value(Section const& section, char const* key)
{
    auto const found = section.object.find(key);
    if (found == section.object.end())
    {
        Fail(PathOf(section, key), "missing field");
    }
    return *found;
}

/** @brief Throws "<path>: <value> is not <expected>". */
[[noreturn]] void Refuse(Section const& section, char const* key, std::string const& expected)
{
    Fail(PathOf(section, key), Value(section, key).dump() + " is not " + expected);
}

/** @brief Reads a JSON number; it is finite, the parser refuses the others. */
double Number(Section const& section, char const* key)
{
    auto const& value = Value(section, key);
    if (!value.is_number())
    {
        Refuse(section, key, "a number");
    }
    return value.get<double>();
}

/** @brief Reads a JSON integer in [0, limit]. */
std::size_t Integer(Section const& section, char const* key, std::size_t limit)
{
    auto const& value = Value(section, key);
    std::int64_t const result = value.is_number_integer() ? value.get<std::int64_t>() : -1;
    if (result < 0 || static_cast<std::uint64_t>(result) > limit)
    {
        Refuse(section, key, "an integer in [0, " + std::to_string(limit) + "]");
    }
    return static_cast<std::size_t>(result);
}

/** @brief Reads a JSON boolean. */
bool Boolean(Section const& section, char const* key)
{
    auto const& value = Value(section, key);
    if (!value.is_boolean())
    {
        Refuse(section, key, "true or false");
    }
    return value.get<bool>();
}

/** @brief Reads a JSON string. */
std::string String(Section const& section, char const* key)
{
    auto const& value = Value(section, key);
    if (!value.is_string())
    {
        Refuse(section, key, "a text");
    }
    return value.get<std::string>();
}

/** @brief Reads a two-number array with minimum <= maximum. */
Range Bounds(Section const& section, char const* key)
{
    auto const& value = Value(section, key);
    bool const numbers = value.is_array() && value.size() == 2 && value[0].is_number() && value[1].is_number();
    if (!numbers || value[0].get<double>() > value[1].get<double>())
    {
        Refuse(section, key, "a range [minimum, maximum]");
    }
    return {value[0].get<double>(), value[1].get<double>()};
}

/** @brief Reads a JSON object. */
Section Object(Section const& section, char const* key)
{
    auto const& value = Value(section, key);
    if (!value.is_object())
    {
        Refuse(section, key, "an object");
    }
    return {value, PathOf(section, key)};
}

// ---------------------------------------------------------------------------
// Reading, one function per JSON section. Fields are read in a fixed order so
// that the first reported error is stable.
// ---------------------------------------------------------------------------

/** @brief Reads "runway"; origin and velocity are not in the file, they are set per episode. */
Runway ReadRunway(Section const& section)
{
    Keys(section, {"latitudeDegrees", "longitudeDegrees", "elevationMeters", "headingDegrees", "lengthMeters",
        "widthMeters", "thresholdHeightMeters", "landingMarginMeters"});
    Runway runway{};
    runway.latitudeDegrees = Number(section, "latitudeDegrees");
    runway.longitudeDegrees = Number(section, "longitudeDegrees");
    runway.elevationMeters = Number(section, "elevationMeters");
    runway.headingDegrees = Number(section, "headingDegrees");
    runway.lengthMeters = Number(section, "lengthMeters");
    runway.widthMeters = Number(section, "widthMeters");
    runway.thresholdHeightMeters = Number(section, "thresholdHeightMeters");
    runway.landingMarginMeters = Number(section, "landingMarginMeters");
    return runway;
}

/** @brief Reads "runwayRandomization": the ranges of the episode runway pose and the sea height. */
RunwayRandomization ReadRunwayRandomization(Section const& section)
{
    Keys(section, {"northMeters", "eastMeters", "headingOffsetDegrees", "deckHeightMeters",
        "seaHeightMeters"});
    return {Bounds(section, "northMeters"), Bounds(section, "eastMeters"), Bounds(section,
        "headingOffsetDegrees"),
        Bounds(section, "deckHeightMeters"), Number(section, "seaHeightMeters")};
}

/** @brief Reads "mission": time step, speeds, flare and touchdown limits. */
MissionSettings ReadMission(Section const& section)
{
    Keys(section, {"physicsDt", "controlFilterTimeConstantSeconds", "airborneRudderAuthority",
        "actionSubsteps",
        "maxSeconds", "maxDistanceMeters", "maxAltitudeMeters", "glideDegrees", "approachSpeed", "flareSpeed",
        "flareHeightMeters", "maxTouchdownSink", "maxTouchdownSpeed", "maxTouchdownRollDegrees",
        "maxTouchdownPitchDegrees", "minTouchdownPitchDegrees", "maxTouchdownHeadingDegrees",
        "gearDownMinimum", "contactHeightMeters", "stoppedSpeed", "stoppedHoldSeconds"});
    MissionSettings mission{};
    mission.physicsDt = Number(section, "physicsDt");
    mission.controlFilterTimeConstantSeconds = Number(section, "controlFilterTimeConstantSeconds");
    mission.airborneRudderAuthority = Number(section, "airborneRudderAuthority");
    mission.maxSeconds = Number(section, "maxSeconds");
    mission.maxDistanceMeters = Number(section, "maxDistanceMeters");
    mission.maxAltitudeMeters = Number(section, "maxAltitudeMeters");
    mission.glideDegrees = Number(section, "glideDegrees");
    mission.approachSpeed = Number(section, "approachSpeed");
    mission.flareSpeed = Number(section, "flareSpeed");
    mission.flareHeightMeters = Number(section, "flareHeightMeters");
    mission.maxTouchdownSink = Number(section, "maxTouchdownSink");
    mission.maxTouchdownSpeed = Number(section, "maxTouchdownSpeed");
    mission.maxTouchdownRollDegrees = Number(section, "maxTouchdownRollDegrees");
    mission.maxTouchdownPitchDegrees = Number(section, "maxTouchdownPitchDegrees");
    mission.minTouchdownPitchDegrees = Number(section, "minTouchdownPitchDegrees");
    mission.maxTouchdownHeadingDegrees = Number(section, "maxTouchdownHeadingDegrees");
    mission.gearDownMinimum = Number(section, "gearDownMinimum");
    mission.contactHeightMeters = Number(section, "contactHeightMeters");
    mission.stoppedSpeed = Number(section, "stoppedSpeed");
    mission.stoppedHoldSeconds = Number(section, "stoppedHoldSeconds");
    mission.actionSubsteps = Integer(section, "actionSubsteps", MaximumActionSubsteps);
    return mission;
}

/** @brief Reads "initial": the airborne and rolling start envelopes and the trimmed controls. */
InitialSettings ReadInitial(Section const& section)
{
    Keys(section, {"distanceMeters", "bearingDegrees", "headingOffsetDegrees", "heightOffsetMeters",
        "speedToleranceMps", "rollDegrees", "pitchDegrees", "slopeToleranceDegrees", "rolloutStart",
        "throttle", "elevatorTrim", "approachFlap", "rolloutFlap", "propeller", "mixture"});
    InitialSettings initial{};
    initial.distanceMeters = Bounds(section, "distanceMeters");
    initial.bearingDegrees = Bounds(section, "bearingDegrees");
    initial.headingOffsetDegrees = Bounds(section, "headingOffsetDegrees");
    initial.heightOffsetMeters = Number(section, "heightOffsetMeters");
    initial.speedToleranceMps = Number(section, "speedToleranceMps");
    initial.rollDegrees = Number(section, "rollDegrees");
    initial.pitchDegrees = Bounds(section, "pitchDegrees");
    initial.slopeToleranceDegrees = Number(section, "slopeToleranceDegrees");
    auto const rollout = Object(section, "rolloutStart");
    Keys(rollout, {"speedMps", "alongMeters", "crossMeters"});
    initial.rolloutStart = {Bounds(rollout, "speedMps"), Bounds(rollout, "alongMeters"),
        Bounds(rollout, "crossMeters")};
    initial.throttle = Number(section, "throttle");
    initial.elevatorTrim = Number(section, "elevatorTrim");
    initial.approachFlap = Number(section, "approachFlap");
    initial.rolloutFlap = Number(section, "rolloutFlap");
    initial.propeller = Number(section, "propeller");
    initial.mixture = Number(section, "mixture");
    return initial;
}

/** @brief Reads "reward": one weight per channel of RewardNames, and the Path tolerance. */
RewardSettings ReadReward(Section const& section)
{
    Keys(section, {"weights", "pathTolerance"});
    auto const weights = Object(section, "weights");
    Keys(weights, {RewardNames.begin(), RewardNames.end()});
    RewardSettings reward{};
    for (std::size_t channel = 0; channel < RewardCount; ++channel)
    {
        reward.weights[channel] = Number(weights, RewardNames[channel]);
    }
    reward.pathTolerance = Number(section, "pathTolerance");
    return reward;
}

/** @brief Reads the kind name of a stage: "approach", "pattern" or "holding". */
StageKind ReadStageKind(Section const& stage)
{
    auto const kind = String(stage, "kind");
    if (kind == "approach")
    {
        return StageKind::Approach;
    }
    if (kind == "pattern")
    {
        return StageKind::Pattern;
    }
    if (kind != "holding")
    {
        Refuse(stage, "kind", "approach, pattern or holding");
    }
    return StageKind::Holding;
}

/** @brief Reads the "deckMotion" object of a stage: forward speed and swell heave. */
DeckMotionSettings ReadDeckMotion(Section const& section)
{
    Keys(section, {"speedMps", "swellAmplitudeMeters", "swellPeriodSeconds"});
    DeckMotionSettings motion{};
    motion.speedMps = Number(section, "speedMps");
    motion.swellAmplitudeMeters = Number(section, "swellAmplitudeMeters");
    motion.swellPeriodSeconds = Number(section, "swellPeriodSeconds");
    return motion;
}

/**
 * @brief Reads one stage of the start scale; each kind has its own exact set of fields.
 *
 * Every kind also accepts an optional "deckMotion" object; without it the deck is static.
 */
StageSettings ReadStage(Section const& section)
{
    StageSettings stage{};
    stage.name = String(section, "name");
    stage.kind = ReadStageKind(section);
    if (stage.kind == StageKind::Approach)
    {
        Keys(section, {"name", "kind", "distanceMeters", "bearingDegrees", "headingOffsetDegrees",
            "heightAboveGlideMeters", "gearUpShare", "deckMotion"});
        stage.distanceMeters = Bounds(section, "distanceMeters");
        stage.bearingDegrees = Bounds(section, "bearingDegrees");
        stage.heightMeters = Bounds(section, "heightAboveGlideMeters");
    }
    else if (stage.kind == StageKind::Pattern)
    {
        Keys(section, {"name", "kind", "startAlongMeters", "downwindOffsetMeters", "headingOffsetDegrees",
            "heightMeters", "gearUpShare", "deckMotion"});
        stage.startAlongMeters = Bounds(section, "startAlongMeters");
        stage.lateralMeters = Bounds(section, "downwindOffsetMeters");
        stage.heightMeters = Bounds(section, "heightMeters");
    }
    else
    {
        Keys(section, {"name", "kind", "startAlongMeters", "startCrossMeters", "headingOffsetDegrees",
            "heightMeters", "fixAlongMeters", "outboundMeters", "widthMeters", "gearUpShare", "deckMotion"});
        stage.startAlongMeters = Bounds(section, "startAlongMeters");
        stage.lateralMeters = Bounds(section, "startCrossMeters");
        stage.heightMeters = Bounds(section, "heightMeters");
        stage.fixAlongMeters = Number(section, "fixAlongMeters");
        stage.outboundMeters = Number(section, "outboundMeters");
        stage.holdingWidthMeters = Number(section, "widthMeters");
    }
    stage.headingOffsetDegrees = Bounds(section, "headingOffsetDegrees");
    stage.gearUpShare = Number(section, "gearUpShare");
    if (section.object.contains("deckMotion"))
    {
        stage.deckMotion = ReadDeckMotion(Object(section, "deckMotion"));
    }
    return stage;
}

/** @brief Dotted path of a stage of the start scale, for the messages. */
std::string StagePath(std::size_t stage)
{
    return "training.startScale.stages[" + std::to_string(stage) + "]";
}

/** @brief Reads "training.startScale": the approach levels and the ordered stages after them. */
StartScaleSettings ReadStartScale(Section const& section)
{
    Keys(section, {"firstDistanceMeters", "levels", "rolloutStartShare", "stages"});
    StartScaleSettings scale{Bounds(section, "firstDistanceMeters"),
        Integer(section, "levels", MaximumStartLevels), Number(section, "rolloutStartShare"), {}};
    auto const& stages = Value(section, "stages");
    if (!stages.is_array() || stages.size() > MaximumStartStages)
    {
        Refuse(section, "stages", "an array of at most " + std::to_string(MaximumStartStages) + " stages");
    }
    for (auto const& stage : stages)
    {
        std::string const path = StagePath(scale.stages.size());
        if (!stage.is_object())
        {
            Fail(path, stage.dump() + " is not an object");
        }
        scale.stages.push_back(ReadStage({stage, path}));
    }
    return scale;
}

/**
 * @brief Reads "training": run budget, seeds, discount and the start scale. The learner's
 *        settings are in training.json; those once repeated here are ignored.
 */
TrainingSettings ReadTraining(Section const& section)
{
    // From "rolloutSteps" on, retired settings: older files hold them, no program reads them.
    Keys(section, {"seed", "randomizeEnvironmentSeed", "maxUpdates", "checkpointEvery", "gamma", "resume", "startScale",
        "rolloutSteps", "minibatch", "epochs", "hiddenWidth", "actorRate", "criticRate", "lambda", "clip", "entropy",
        "targetKl", "adamBeta1", "adamBeta2", "adamEpsilon", "checkpointDirectory"});
    TrainingSettings training{};
    training.seed = static_cast<std::uint32_t>(Integer(section, "seed", UINT32_MAX));
    training.randomizeEnvironmentSeed = Boolean(section, "randomizeEnvironmentSeed");
    training.maxUpdates = Integer(section, "maxUpdates", MaximumUpdateCount);
    training.checkpointEvery = Integer(section, "checkpointEvery", MaximumUpdateCount);
    training.gamma = Number(section, "gamma");
    training.resume = Boolean(section, "resume");
    training.startScale = ReadStartScale(Object(section, "startScale"));
    return training;
}

/** @brief Reads "evaluation": first seed and episodes of the inference campaign. */
EvaluationSettings ReadEvaluation(Section const& section)
{
    Keys(section, {"seed", "episodes", "everyUpdates", "minimumSuccessRate"}); // The last two are retired.
    return {static_cast<std::uint32_t>(Integer(section, "seed", UINT32_MAX)),
        Integer(section, "episodes", MaximumEvaluationEpisodes)};
}

/** @brief Reads "diagnostics": switch and saturation threshold. */
DiagnosticsSettings ReadDiagnostics(Section const& section)
{
    Keys(section, {"enabled", "saturationThreshold", "logEveryUpdates"}); // The last one is retired.
    return {Boolean(section, "enabled"), Number(section, "saturationThreshold")};
}

/**
 * @brief Reads "runtime", in either of its two forms.
 *
 * With "centrelineInterceptMeters", only 1200 (current) or 2000 (archived) are accepted,
 * because the value selects a guidance profile that trained checkpoints depend on. Without
 * the key the project predates it and keeps the archived 2 km profile.
 */
RuntimeSettings ReadRuntime(Section const& section)
{
    Keys(section, {"centrelineInterceptMeters", "maxSpeed"});
    if (section.object.contains("maxSpeed") && !section.object.contains("centrelineInterceptMeters"))
    {
        return {true}; // The form of the archived projects.
    }
    auto const distance = Number(section, "centrelineInterceptMeters");
    if (distance != 1200.0 && distance != 2000.0)
    {
        Refuse(section, "centrelineInterceptMeters", "1200 or 2000");
    }
    return {distance == 2000.0};
}

/** @brief Reads every section; an unknown aircraft leaves "performance" empty, Validate reports it. */
Config ReadConfig(Section const& root)
{
    Keys(root, {"formatVersion", "aircraft", "runway", "runwayRandomization", "mission", "initial",
        "reward", "training", "evaluation", "diagnostics", "runtime"});
    if (Integer(root, "formatVersion", ConfigurationFormatVersion) != ConfigurationFormatVersion)
    {
        Refuse(root, "formatVersion", "the supported version " + std::to_string(ConfigurationFormatVersion));
    }
    Config config{};
    config.aircraft = String(root, "aircraft");
    if (auto const* const performance = FindAircraftPerformance(config.aircraft))
    {
        config.performance = *performance;
    }
    config.runway = ReadRunway(Object(root, "runway"));
    config.runwayRandomization = ReadRunwayRandomization(Object(root, "runwayRandomization"));
    config.mission = ReadMission(Object(root, "mission"));
    config.initial = ReadInitial(Object(root, "initial"));
    config.reward = ReadReward(Object(root, "reward"));
    config.training = ReadTraining(Object(root, "training"));
    config.evaluation = ReadEvaluation(Object(root, "evaluation"));
    config.diagnostics = ReadDiagnostics(Object(root, "diagnostics"));
    config.runtime = ReadRuntime(Object(root, "runtime"));
    return config;
}

// ---------------------------------------------------------------------------
// Validation, one function per concern. A message names the setting, its value and the bound.
// ---------------------------------------------------------------------------

/** @brief One bound of a setting. */
struct Bound final
{
    bool (*holds)(double value, double limit);
    char const* relation; /**< Text of the comparison: "must be <relation> <limit>". */
    double limit;
    char const* origin; /**< Setting the limit comes from, empty for a constant. */
};

Bound Above(double limit, char const* origin = "")
{
    return {[](double value, double bound) { return value > bound; }, "above", limit, origin};
}

Bound AtLeast(double limit, char const* origin = "")
{
    return {[](double value, double bound) { return value >= bound; }, "at least", limit, origin};
}

Bound Below(double limit, char const* origin = "")
{
    return {[](double value, double bound) { return value < bound; }, "below", limit, origin};
}

Bound AtMost(double limit, char const* origin = "")
{
    return {[](double value, double bound) { return value <= bound; }, "at most", limit, origin};
}

/**
 * @brief Checks a setting, or a value computed from several, against its bounds.
 * @param key Dotted path of the setting, or the expression of the computed value.
 * @throws std::invalid_argument "<key>: <value> must be <relation> <limit> (<origin>)".
 */
void Require(std::string const& key, double value, std::initializer_list<Bound> bounds)
{
    for (auto const& bound : bounds)
    {
        if (!bound.holds(value, bound.limit))
        {
            std::string const origin = *bound.origin ? " (" + std::string(bound.origin) + ")" : "";
            Fail(key, Text(value) + " must be " + bound.relation + " " + Text(bound.limit) + origin);
        }
    }
}

/** @brief Checks both ends of a range against the same bounds. */
void Require(std::string const& key, Range range, std::initializer_list<Bound> bounds)
{
    Require(key, range.minimum, bounds);
    Require(key, range.maximum, bounds);
}

/** @brief Height of the glide plane at a distance before the threshold, in metres. */
double GlideHeightAt(Config const& config, double distanceMeters) noexcept
{
    return config.runway.thresholdHeightMeters
        + distanceMeters * std::tan(config.mission.glideDegrees * DegreesToRadians);
}

/** @brief Geodetic origin, runway dimensions, landing margin and randomization ranges; the deck stays above the sea. */
void ValidateRunway(Config const& config)
{
    auto const& runway = config.runway;
    Require("runway.latitudeDegrees", runway.latitudeDegrees,
        {Above(-MaximumAbsoluteLatitudeDegrees), Below(MaximumAbsoluteLatitudeDegrees)});
    Require("runway.longitudeDegrees", runway.longitudeDegrees,
        {AtLeast(-MaximumAbsoluteLongitudeDegrees), AtMost(MaximumAbsoluteLongitudeDegrees)});
    Require("runway.headingDegrees", runway.headingDegrees, {AtLeast(0), Below(FullTurnDegrees)});
    Require("runway.lengthMeters", runway.lengthMeters, {Above(0)});
    Require("runway.widthMeters", runway.widthMeters, {Above(0), Below(runway.lengthMeters, "runway.lengthMeters")});
    Require("runway.thresholdHeightMeters", runway.thresholdHeightMeters, {Above(0)});
    Require("runway.landingMarginMeters", runway.landingMarginMeters,
        {AtLeast(0), AtMost(MaximumLandingMarginMeters)});
    auto const& randomization = config.runwayRandomization;
    Require("runwayRandomization.headingOffsetDegrees", randomization.headingOffsetDegrees,
        {AtLeast(-HalfTurnDegrees), AtMost(HalfTurnDegrees)});
    double const farthest = config.mission.maxDistanceMeters;
    auto const reachable = {AtLeast(-farthest, "mission.maxDistanceMeters"),
        AtMost(farthest, "mission.maxDistanceMeters")};
    Require("runwayRandomization.northMeters", randomization.northMeters, reachable);
    Require("runwayRandomization.eastMeters", randomization.eastMeters, reachable);
    Require("runwayRandomization.deckHeightMeters", randomization.deckHeightMeters,
        {Above(randomization.seaHeightMeters, "runwayRandomization.seaHeightMeters")});
}

/** @brief Largest vertical speed, ground speed, bank, pitch, heading error and gear position of a safe landing. */
void ValidateLandingLimits(MissionSettings const& mission)
{
    Require("mission.maxTouchdownSink", mission.maxTouchdownSink, {Above(0)});
    Require("mission.maxTouchdownSpeed", mission.maxTouchdownSpeed,
        {AtLeast(mission.flareSpeed, "mission.flareSpeed")});
    Require("mission.maxTouchdownRollDegrees", mission.maxTouchdownRollDegrees, {Above(0)});
    Require("mission.maxTouchdownPitchDegrees", mission.maxTouchdownPitchDegrees,
        {Above(mission.minTouchdownPitchDegrees, "mission.minTouchdownPitchDegrees"), Below(QuarterTurnDegrees)});
    Require("mission.maxTouchdownHeadingDegrees", mission.maxTouchdownHeadingDegrees,
        {Above(0), Below(QuarterTurnDegrees)});
    Require("mission.gearDownMinimum", mission.gearDownMinimum, {Above(0), AtMost(1)});
    Require("mission.contactHeightMeters", mission.contactHeightMeters, {Above(0)});
    Require("mission.stoppedHoldSeconds", mission.stoppedHoldSeconds, {Above(0)});
}

/** @brief Time step, filter, episode limits, glide geometry, reference speeds and touchdown limits. */
void ValidateMission(Config const& config)
{
    auto const& mission = config.mission;
    auto const& runway = config.runway;
    Require("mission.physicsDt", mission.physicsDt,
        {AtLeast(MinimumPhysicsDtSeconds), AtMost(MaximumPhysicsDtSeconds)});
    Require("mission.actionSubsteps", static_cast<double>(mission.actionSubsteps), {AtLeast(1)});
    Require("mission.physicsDt * mission.actionSubsteps", config.StepSeconds(), {AtMost(MaximumActionSeconds)});
    Require("mission.controlFilterTimeConstantSeconds", mission.controlFilterTimeConstantSeconds,
        {Above(0), AtMost(MaximumFilterTimeConstantSeconds)});
    Require("mission.airborneRudderAuthority", mission.airborneRudderAuthority, {AtLeast(0), AtMost(1)});
    Require("mission.maxSeconds", mission.maxSeconds,
        {Above(config.StepSeconds(), "one action"), AtMost(MaximumEpisodeSeconds)});
    Require("mission.maxDistanceMeters", mission.maxDistanceMeters,
        {Above(runway.lengthMeters, "runway.lengthMeters")});
    Require("mission.maxAltitudeMeters", mission.maxAltitudeMeters,
        {Above(mission.flareHeightMeters, "mission.flareHeightMeters")});
    Require("mission.glideDegrees", mission.glideDegrees, {Above(0), Below(MaximumGlideDegrees)});
    // The glide plane crosses the threshold at its crossing height and meets
    // the runway at the aim point, which must lie well inside the runway.
    Require("runway.thresholdHeightMeters / tan(mission.glideDegrees)",
        runway.thresholdHeightMeters / std::tan(mission.glideDegrees * DegreesToRadians),
        {AtMost(runway.lengthMeters / 2, "half of runway.lengthMeters")});
    Require("mission.flareHeightMeters", mission.flareHeightMeters,
        {Above(mission.contactHeightMeters, "mission.contactHeightMeters")});
    // Both reference speeds must keep the 1.3 Vs stall reserve of the aircraft model.
    Require("mission.stoppedSpeed", mission.stoppedSpeed, {AtLeast(0)});
    Require("mission.flareSpeed", mission.flareSpeed, {Above(mission.stoppedSpeed, "mission.stoppedSpeed"),
        AtLeast(MinimumCalibratedSpeed(config.performance, config.initial.approachFlap),
            "stall reserve, approach flaps")});
    Require("mission.approachSpeed", mission.approachSpeed, {Above(mission.flareSpeed, "mission.flareSpeed"),
        AtLeast(MinimumCalibratedSpeed(config.performance, 0), "stall reserve, flaps up")});
    ValidateLandingLimits(mission);
}

/** @brief Checks that every airborne start stays above the flare height and below the altitude limit. */
void ValidateApproachStartHeights(Config const& config)
{
    auto const& initial = config.initial;
    auto const& mission = config.mission;
    double const gradient = std::tan(mission.glideDegrees * DegreesToRadians);
    // Lowest start: shortest distance at the widest bearing, minus the height offset.
    Require("height of the lowest start (initial.distanceMeters, bearingDegrees, heightOffsetMeters)",
        config.runway.thresholdHeightMeters
            + initial.distanceMeters.minimum * std::cos(initial.bearingDegrees.maximum * DegreesToRadians) * gradient
            - initial.heightOffsetMeters,
        {Above(mission.flareHeightMeters, "mission.flareHeightMeters")});
    Require("height of the highest start (initial.distanceMeters, heightOffsetMeters)",
        GlideHeightAt(config, initial.distanceMeters.maximum) + initial.heightOffsetMeters,
        {Below(mission.maxAltitudeMeters, "mission.maxAltitudeMeters")});
}

/** @brief Airborne and rolling start envelopes and the fixed controls; every start must be inside the limits. */
void ValidateInitial(Config const& config)
{
    auto const& initial = config.initial;
    auto const& mission = config.mission;
    auto const& runway = config.runway;
    Require("initial.distanceMeters", initial.distanceMeters, {Above(runway.lengthMeters, "runway.lengthMeters"),
        AtMost(mission.maxDistanceMeters, "mission.maxDistanceMeters")});
    Require("initial.bearingDegrees", initial.bearingDegrees, {Above(0), Below(QuarterTurnDegrees)});
    Require("initial.headingOffsetDegrees", initial.headingOffsetDegrees,
        {AtLeast(-QuarterTurnDegrees), AtMost(QuarterTurnDegrees)});
    Require("initial.speedToleranceMps", initial.speedToleranceMps, {Above(0)});
    Require("mission.approachSpeed - initial.speedToleranceMps", mission.approachSpeed - initial.speedToleranceMps,
        {Above(mission.flareSpeed, "mission.flareSpeed")});
    Require("initial.rollDegrees", initial.rollDegrees, {AtLeast(0), AtMost(MaximumInitialRollDegrees)});
    Require("initial.pitchDegrees", initial.pitchDegrees,
        {AtLeast(-MaximumAbsoluteInitialPitchDegrees), AtMost(MaximumAbsoluteInitialPitchDegrees)});
    Require("initial.slopeToleranceDegrees", initial.slopeToleranceDegrees, {AtLeast(0)});
    Require("mission.glideDegrees + initial.slopeToleranceDegrees",
        mission.glideDegrees + initial.slopeToleranceDegrees, {AtMost(MaximumGlideDegrees)});
    Require("initial.heightOffsetMeters", initial.heightOffsetMeters, {AtLeast(0)});
    ValidateApproachStartHeights(config);
    auto const& rollout = initial.rolloutStart;
    Require("initial.rolloutStart.speedMps", rollout.speedMps, {Above(mission.stoppedSpeed, "mission.stoppedSpeed"),
        AtMost(mission.maxTouchdownSpeed, "mission.maxTouchdownSpeed")});
    Require("initial.rolloutStart.alongMeters", rollout.alongMeters,
        {AtLeast(0), Below(runway.lengthMeters, "runway.lengthMeters")});
    double const quarterWidth = runway.widthMeters / RolloutCrossWidthDivisor;
    Require("initial.rolloutStart.crossMeters", rollout.crossMeters,
        {AtLeast(-quarterWidth, "a quarter of runway.widthMeters"),
            AtMost(quarterWidth, "a quarter of runway.widthMeters")});
    Require("initial.throttle", initial.throttle, {AtLeast(0), AtMost(1)});
    Require("initial.elevatorTrim", initial.elevatorTrim, {Above(-1), Below(1)});
    Require("initial.approachFlap", initial.approachFlap, {AtLeast(0), AtMost(1)});
    Require("initial.rolloutFlap", initial.rolloutFlap, {AtLeast(0), AtMost(1)});
    Require("initial.propeller", initial.propeller, {AtLeast(0), AtMost(1)});
    Require("initial.mixture", initial.mixture, {AtLeast(0), AtMost(1)});
}

/** @brief Positive Path tolerance and the sign of each weight: only Crash is a penalty weight. */
void ValidateReward(RewardSettings const& reward)
{
    Require("reward.pathTolerance", reward.pathTolerance, {Above(0)});
    for (std::size_t channel = 0; channel < RewardCount; ++channel)
    {
        std::string const key = std::string("reward.weights.") + RewardNames[channel];
        double const weight = reward.weights[channel];
        // The weights of the studio do not come from a JSON file.
        if (!std::isfinite(weight))
        {
            Fail(key, Text(weight) + " is not a finite number");
        }
        Require(key, weight, {channel == static_cast<std::size_t>(Reward::Crash) ? AtMost(0) : AtLeast(0)});
    }
}

/** @brief Run budget and discount. */
void ValidateTraining(TrainingSettings const& training)
{
    Require("training.maxUpdates", static_cast<double>(training.maxUpdates), {AtLeast(1)});
    Require("training.checkpointEvery", static_cast<double>(training.checkpointEvery), {AtLeast(1)});
    Require("training.gamma", training.gamma, {Above(0), AtMost(1)});
}

/**
 * @brief Checks a stage deck motion: a bounded forward speed, and a swell whose troughs keep
 *        the lowest deck above the sea, with a physical period.
 */
void ValidateDeckMotion(Config const& config, DeckMotionSettings const& motion, std::string const& path)
{
    Require(path + ".speedMps", motion.speedMps, {AtLeast(0), AtMost(MaximumDeckSpeedMps)});
    Require(path + ".swellAmplitudeMeters", motion.swellAmplitudeMeters,
        {AtLeast(0), AtMost(MaximumSwellAmplitudeMeters)});
    auto const& randomization = config.runwayRandomization;
    Require("runwayRandomization.deckHeightMeters - " + path + ".swellAmplitudeMeters",
        randomization.deckHeightMeters.minimum - motion.swellAmplitudeMeters,
        {Above(randomization.seaHeightMeters, "runwayRandomization.seaHeightMeters")});
    if (motion.swellAmplitudeMeters > 0)
    {
        Require(path + ".swellPeriodSeconds", motion.swellPeriodSeconds,
            {AtLeast(MinimumSwellPeriodSeconds), AtMost(MaximumSwellPeriodSeconds)});
    }
}

/** @brief Checks the start envelope of an approach stage. */
void ValidateApproachStage(Config const& config, StageSettings const& stage, std::string const& path)
{
    Require(path + ".distanceMeters", stage.distanceMeters, {AtLeast(MinimumFirstStartDistanceMeters),
        Below(config.mission.maxDistanceMeters, "mission.maxDistanceMeters")});
    Require(path + ".bearingDegrees", stage.bearingDegrees, {Above(-QuarterTurnDegrees), Below(QuarterTurnDegrees)});
    double const largestBearing
        = std::max(std::abs(stage.bearingDegrees.minimum), std::abs(stage.bearingDegrees.maximum));
    Require(path + ".distanceMeters * sin(bearingDegrees)",
        stage.distanceMeters.maximum * std::sin(largestBearing * DegreesToRadians), {Below(MaximumStageCrossMeters)});
    Require("height of the lowest start of " + path,
        GlideHeightAt(config, stage.distanceMeters.minimum) + stage.heightMeters.minimum,
        {Above(config.mission.flareHeightMeters, "mission.flareHeightMeters")});
    Require("height of the highest start of " + path,
        GlideHeightAt(config, stage.distanceMeters.maximum) + stage.heightMeters.maximum,
        {Below(MaximumStageHeightMeters)});
}

/** @brief Checks a pattern stage: a start before the downwind end, a base gate away from the final one. */
void ValidatePatternStage(Config const& config, StageSettings const& stage, std::string const& path)
{
    Require(path + ".downwindOffsetMeters", stage.lateralMeters,
        {Above(-MaximumStageCrossMeters), Below(MaximumStageCrossMeters)});
    Require("lateral offset of the base gate of " + path, stage.lateralMeters.minimum * PatternBaseOffsetFraction,
        {AtLeast(MinimumGateSpacingMeters)});
    Require(path + ".startAlongMeters", stage.startAlongMeters,
        {AtLeast(PatternDownwindEndAlongMeters + MinimumGateSpacingMeters)});
    Require("mission.maxDistanceMeters", config.mission.maxDistanceMeters,
        {Above(-PatternFinalAlongMeters, "final gate of the pattern stages")});
}

/** @brief Checks the lap of a holding stage: a start inbound to the fix, semicircles beyond both leg ends. */
void ValidateHoldingStage(Config const& config, StageSettings const& stage, std::string const& path)
{
    double const radius = stage.holdingWidthMeters / 2.0;
    Require(path + ".startCrossMeters", stage.lateralMeters,
        {Above(-MaximumStageCrossMeters), Below(MaximumStageCrossMeters)});
    Require(path + ".fixAlongMeters", stage.fixAlongMeters, {AtMost(-MinimumGateSpacingMeters)});
    Require(path + ".startAlongMeters", stage.startAlongMeters,
        {AtMost(stage.fixAlongMeters - MinimumGateSpacingMeters, "one gate spacing before fixAlongMeters")});
    Require(path + ".outboundMeters", stage.outboundMeters, {AtLeast(MinimumGateSpacingMeters)});
    Require(path + ".widthMeters", stage.holdingWidthMeters,
        {AtLeast(MinimumGateSpacingMeters), Below(MaximumStageCrossMeters)});
    Require(path + ".fixAlongMeters + widthMeters / 2", stage.fixAlongMeters + radius, {Below(0)});
    Require("farthest point of the lap of " + path,
        std::hypot(stage.fixAlongMeters - stage.outboundMeters - radius, stage.holdingWidthMeters),
        {Below(config.mission.maxDistanceMeters, "mission.maxDistanceMeters")});
}

/**
 * @brief Checks one stage of the start scale: starts inside the envelope and the observation ranges,
 *        above the flare height, and route gates far enough apart to be passed one by one.
 */
void ValidateStage(Config const& config, StageSettings const& stage, std::string const& path)
{
    if (stage.name.empty())
    {
        Fail(path + ".name", "expected a non-empty text");
    }
    Require(path + ".gearUpShare", stage.gearUpShare, {AtLeast(0), AtMost(1)});
    Require(path + ".headingOffsetDegrees", stage.headingOffsetDegrees,
        {AtLeast(-HalfTurnDegrees), AtMost(HalfTurnDegrees)});
    ValidateDeckMotion(config, stage.deckMotion, path + ".deckMotion");
    if (stage.kind == StageKind::Approach)
    {
        ValidateApproachStage(config, stage, path);
        return;
    }
    auto const& mission = config.mission;
    Require(path + ".heightMeters", stage.heightMeters,
        {Above(mission.flareHeightMeters, "mission.flareHeightMeters"), Below(MaximumStageHeightMeters)});
    Require(path + ".startAlongMeters", stage.startAlongMeters,
        {Above(-mission.maxDistanceMeters, "mission.maxDistanceMeters"),
            Below(mission.maxDistanceMeters, "mission.maxDistanceMeters")});
    if (stage.kind == StageKind::Pattern)
    {
        ValidatePatternStage(config, stage, path);
        return;
    }
    ValidateHoldingStage(config, stage, path);
}

/**
 * @brief Checks the start scale: level 0 is closer than every full-envelope start and still
 *        airborne above the flare height, then each stage is checked.
 */
void ValidateStartScale(Config const& config)
{
    auto const& scale = config.training.startScale;
    Require("training.startScale.firstDistanceMeters", scale.firstDistanceMeters,
        {AtLeast(MinimumFirstStartDistanceMeters),
            AtMost(config.initial.distanceMeters.minimum, "initial.distanceMeters")});
    Require("height of the lowest start of training.startScale.firstDistanceMeters",
        GlideHeightAt(config, scale.firstDistanceMeters.minimum),
        {Above(config.mission.flareHeightMeters, "mission.flareHeightMeters")});
    Require("training.startScale.levels", static_cast<double>(scale.levels), {AtLeast(1)});
    Require("training.startScale.rolloutStartShare", scale.rolloutStartShare, {AtLeast(0), Below(1)});
    for (std::size_t stage = 0; stage < scale.stages.size(); ++stage)
    {
        ValidateStage(config, scale.stages[stage], StagePath(stage));
    }
}

/**
 * @brief Checks the episodes of the inference campaign and that their seeds never overlap the training seed.
 *
 * Episode i of the campaign uses seed evaluation.seed + i, so the whole seed range must fit
 * in 32 bits and must not contain training.seed.
 */
void ValidateEvaluation(Config const& config)
{
    auto const& evaluation = config.evaluation;
    Require("evaluation.episodes", static_cast<double>(evaluation.episodes), {AtLeast(1)});
    // Exact: a double holds every integer of this size.
    double const first = evaluation.seed;
    double const last = first + static_cast<double>(evaluation.episodes - 1U);
    Require("evaluation.seed + evaluation.episodes - 1", last, {AtMost(std::numeric_limits<std::uint32_t>::max())});
    double const training = config.training.seed;
    if (training >= first && training <= last)
    {
        Fail("training.seed", Text(training) + " is the seed of an inference episode (evaluation.seed "
            + Text(first) + " to " + Text(last) + ")");
    }
}
} // namespace

Config LoadConfig(std::filesystem::path const& path)
{
    Json const document = ReadDocument(path);
    try
    {
        if (!document.is_object())
        {
            throw std::invalid_argument("expected a JSON object");
        }
        Config config = ReadConfig({document, ""});
        Validate(config);
        return config;
    }
    catch (std::invalid_argument const& failure)
    {
        Fail(path.string(), failure.what());
    }
}

void Validate(Config const& config)
{
    auto const* const performance = FindAircraftPerformance(config.aircraft);
    if (performance == nullptr || performance->name != config.performance.name)
    {
        Fail("aircraft", "'" + config.aircraft + "' is not t6texan2 or pc7 with its performance data");
    }
    ValidateRunway(config);
    ValidateMission(config);
    ValidateInitial(config);
    ValidateReward(config.reward);
    ValidateTraining(config.training);
    ValidateStartScale(config);
    ValidateEvaluation(config);
    Require("diagnostics.saturationThreshold", config.diagnostics.saturationThreshold,
        {AtLeast(MinimumSaturationThreshold), AtMost(MaximumSaturationThreshold)});
}

void RequireLearnerDiscount(std::filesystem::path const& project, std::filesystem::path const& scenario,
    Config const& config)
{
    // Discounts are written with a few digits: an honest copy agrees far below this.
    constexpr double Tolerance = 1e-9;
    std::filesystem::path const file = project / "training.json";
    Json const document = ReadDocument(file);
    Json::json_pointer const key("/ppo/gamma");
    if (!document.contains(key) || !document.at(key).is_number())
    {
        Fail(file.string(), "ppo.gamma is missing");
    }
    double const learner = document.at(key).get<double>();
    double const shaping = config.training.gamma;
    if (std::abs(learner - shaping) > Tolerance)
    {
        Fail(file.string(), "ppo.gamma is " + Text(learner) + ", but " + scenario.string() + ": training.gamma is "
            + Text(shaping) + "; the reward potentials telescope only when both are the same");
    }
}

std::string EnvironmentContract(Config const& config)
{
    return config.aircraft + "@" + std::to_string(ContractVersion)
        + (config.runtime.legacyCentreline ? "" : "-centreline1200");
}
} // namespace ppo::examples::flight
