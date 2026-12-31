// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/RL/Agent/patrol_config.hpp
 * @brief Reads the settings of the blue team: config/patrol.json of its project and the shared world files.
 * @details config/patrol.json holds exactly the keys read here: a missing or an unknown key is an error.
 * The retired settings of an older project are accepted: a personal copy goes on working (docs/ancien-rangement.md).
 */
#pragma once

#include "patrol_core.hpp"
#include "patrol_training_settings.hpp"

#include "settings_object.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace ppo::examples::bluedefense::defenders {

using ppo::serialization::SettingsObject;

/** @brief The settings of the blue team and of its world. */
struct PatrolSettings final
{
    /** @brief World limits, time step, blue vehicle, defense and reward shaping, with one feasible geometry. */
    Parameters parameters{};
    /** @brief The racetracks and wedges an episode draws from. */
    PatrolGeometrySettings geometry{};
    /** @brief Episode seed, evaluation length and rewards. */
    PatrolTrainingSettings training{};
};

namespace patrol_config_detail {

/** @brief A range of metres of config/patrol.json. */
inline PatrolRange Meters(SettingsObject const& object, char const* const key)
{
    auto const [minimum, maximum] = object.Range(key, "min", "max");
    return {minimum, maximum};
}

/** @brief A range of degrees of config/patrol.json, in radians. */
inline PatrolRange Degrees(SettingsObject const& object, char const* const key)
{
    constexpr float degreesToRadians = kPatrolPi / 180.F;
    auto const [minimum, maximum] = object.Range(key, "min", "max");
    return {minimum * degreesToRadians, maximum * degreesToRadians};
}

/** @brief "patrol.racetrack" and "patrol.formation". */
inline PatrolGeometrySettings ReadGeometry(SettingsObject const& patrol)
{
    PatrolGeometrySettings result{};
    SettingsObject const racetrack = patrol.Object("racetrack");
    result.lengthMeters = Meters(racetrack, "lengthMeters");
    result.widthMeters = Meters(racetrack, "widthMeters");
    result.headingRadians = Degrees(racetrack, "headingDegrees");
    result.anchorNorthMeters = Meters(racetrack, "anchorNorthMeters");
    result.anchorEastMeters = Meters(racetrack, "anchorEastMeters");
    result.boundaryMarginMeters = racetrack.Number("boundaryMarginMeters");
    result.maximumSamplingAttempts = racetrack.Integer(
        "maximumSamplingAttempts", 1U, std::numeric_limits<std::size_t>::max());
    result.clockwise = racetrack.Flag("clockwise");
    racetrack.Finish();

    SettingsObject const formation = patrol.Object("formation");
    result.separationDistanceMeters = Meters(formation, "separationDistanceMeters");
    result.separationAngleRadians = Degrees(formation, "separationAngleDegrees");
    formation.Finish();
    if (char const* const key = InvalidField(result))
        patrol.Fail(key, "is out of range");
    return result;
}

/** @brief "patrol.defense". */
inline DefenseSettings ReadDefense(SettingsObject const& patrol)
{
    DefenseSettings result{};
    SettingsObject const defense = patrol.Object("defense");
    result.activationRisk = defense.Number("activationRisk");
    result.deactivationRisk = defense.Number("deactivationRisk");
    result.activationDistanceMeters = defense.Number("activationDistanceMeters");
    result.deactivationDistanceMeters = defense.Number("deactivationDistanceMeters");
    result.protectedRadiusMeters = defense.Number("protectedRadiusMeters");
    result.timeToIntrusionSeconds = defense.Number("timeToIntrusionSeconds");
    result.teammateThreatDistanceMeters = defense.Number("teammateThreatDistanceMeters");
    defense.Retired({"teammateVulnerabilityWeight"});
    defense.Finish();
    if (char const* const key = InvalidField(result))
        defense.Fail(key, "is out of range");
    return result;
}

/** @brief "rewards.noThreatPatrol". */
inline PatrolNoThreatSettings ReadNoThreatPatrol(SettingsObject const& rewards)
{
    PatrolNoThreatSettings result{};
    SettingsObject const patrol = rewards.Object("noThreatPatrol");
    result.enabled = patrol.Flag("enabled");
    result.positionToleranceMeters = patrol.Number("positionToleranceMeters");
    result.speedToleranceFraction = patrol.Number("speedToleranceFraction");
    result.headingToleranceRadians = patrol.Number("headingToleranceRadians");
    result.stepRewardScale = patrol.Number("stepRewardScale");
    result.minimumSeparationMeters = patrol.Number("minimumSeparationMeters");
    result.lookaheadSeconds = patrol.Number("lookaheadSeconds");
    result.minimumQualifiedFraction = patrol.Number("minimumQualifiedFraction");
    result.rallyEnterDistanceMeters = patrol.Number("rallyEnterDistanceMeters");
    result.rallyExitDistanceMeters = patrol.Number("rallyExitDistanceMeters");
    result.maxEpisodeSeconds = patrol.Number("maxEpisodeSeconds");
    patrol.Finish();
    if (char const* const key = InvalidField(result))
        patrol.Fail(key, "is out of range");
    return result;
}

/** @brief "rewards": the clamp, the weights, the shaping of `parameters` and the patrol without red. */
inline void ReadRewards(SettingsObject const& document, Parameters& parameters, PatrolTrainingSettings& training)
{
    SettingsObject const rewards = document.Object("rewards");
    training.rewardClamp = rewards.Above("clamp", 0.F);

    SettingsObject const weights = rewards.Object("weights");
    for (std::size_t channel = 0U; channel < kRewardChannelNames.size(); ++channel)
        training.rewardWeights[channel] = weights.NotNegative(kRewardChannelNames[channel]);
    weights.Finish();

    SettingsObject const generalized = rewards.Object("generalized");
    training.ownLossWeight = generalized.NotNegative("ownLossWeight");
    training.lowSpeedRiskWeight = generalized.NotNegative("lowSpeedRiskWeight");
    generalized.Finish();

    SettingsObject const shaping = rewards.Object("shaping");
    parameters.formationErrorWeight = shaping.NotNegative("formationErrorWeight");
    parameters.formationTolerance = shaping.NotNegative("formationToleranceFraction");
    parameters.controlEffortWeight = shaping.NotNegative("controlEffortWeight");
    shaping.Retired({"patrolProgressWeight", "patrolCrossTrackWeight", "patrolCrossTrackScaleMeters"});
    shaping.Finish();

    training.noThreatPatrol = ReadNoThreatPatrol(rewards);
    rewards.Finish();
}

} // namespace patrol_config_detail

/**
 * @brief Reads config/patrol.json.
 * @param settings The whole document.
 * @return Its settings; the world and the vehicle of the parameters keep their defaults.
 * @throws std::runtime_error naming a missing, unknown or invalid key.
 */
inline PatrolSettings ParsePatrolSettings(SettingsObject const& settings)
{
    PatrolSettings result{};
    SettingsObject const patrol = settings.Object("patrol");
    result.geometry = patrol_config_detail::ReadGeometry(patrol);
    result.parameters.defense = patrol_config_detail::ReadDefense(patrol);
    patrol.Finish();

    SettingsObject const training = settings.Object("training");
    result.training.seed = static_cast<std::uint32_t>(
        training.Integer("seed", 0U, std::numeric_limits<std::uint32_t>::max()));
    training.Retired({"rolloutSteps", "maxUpdates", "checkpointEvery", "saveEveryUpdates"});
    training.Finish();

    SettingsObject const evaluation = settings.Object("evaluation");
    result.training.evaluationMaxSteps = evaluation.Integer("maxSteps", 1U, MaximumEvaluationSteps);
    evaluation.Retired({"episodes", "seed", "minimumTrackingFraction"});
    evaluation.Finish();

    patrol_config_detail::ReadRewards(settings, result.parameters, result.training);
    settings.Finish();
    return result;
}

/**
 * @brief Files the BluePatrol settings come from: shared world files and the MAPPO training file.
 * @details A PPOKit project keeps its own training file; the world files stay shared.
 */
struct PatrolSettingsFiles final
{
    /** @brief Environment.json: world size and time step. */
    std::filesystem::path environment;
    /** @brief Platforms/Mobile/defender_car.json: flight model of the blue defenders. */
    std::filesystem::path defenderPlatform;
    /** @brief The project's config/patrol.json: rewards and geometry ranges. */
    std::filesystem::path training;
};

/**
 * @brief The BluePatrol settings files.
 * @param shared Folder of the shared world settings (Environment.json, Platforms/).
 * @param training The patrol settings file (a project's config/patrol.json).
 * @return Environment.json and the defender platform of @p shared, and @p training.
 */
inline PatrolSettingsFiles PatrolSettingsIn(std::filesystem::path const& shared,
                                            std::filesystem::path const& training)
{
    return {shared / "Environment.json", shared / "Platforms/Mobile/defender_car.json", training};
}

/**
 * @brief Reads all the settings of the blue team and checks that an episode can draw a racetrack.
 * @param files Settings files: world, defender platform and training.
 * @return Valid settings.
 * @throws std::exception whose text names the file, the key and its value.
 */
inline PatrolSettings LoadPatrolSettings(PatrolSettingsFiles const& files)
{
    PatrolSettings result = ParsePatrolSettings(SettingsObject::Open(files.training));
    Parameters& parameters = result.parameters;
    // The two shared files hold other keys, read by the world itself.
    SettingsObject const world = SettingsObject::Open(files.environment).Object("environment");
    parameters.halfNorth = 0.5F * world.Above("maxNorth", 2000.F);
    parameters.halfEast = 0.5F * world.Above("maxEast", 2000.F);
    parameters.dt = world.Above("timeStep", 0.F);
    if (parameters.dt > 1.F)
        world.Fail("timeStep", "is above 1 second");

    SettingsObject const flight =
        SettingsObject::Open(files.defenderPlatform).Object("parameters").Object("FlightModel");
    parameters.cruiseSpeed = flight.Above("CruiseSpeed", 0.F);
    parameters.maxSpeed = flight.Number("MaxSpeed");
    if (parameters.maxSpeed < parameters.cruiseSpeed)
        flight.Fail("MaxSpeed", "is below CruiseSpeed");
    parameters.maxAcceleration = flight.Above("MaxAcceleration", 0.F);
    parameters.maxRotationRate = flight.Above("MaxRotAcceleration", 0.F);

    PatrolSamplingConstraints const constraints{
        parameters.halfNorth, parameters.halfEast, parameters.cruiseSpeed,
        parameters.maxRotationRate, parameters.collisionDistance};
    std::mt19937 validationRng{0U};
    auto const geometry = SamplePatrolGeometry(result.geometry, constraints, validationRng);
    if (!geometry)
        throw std::invalid_argument(files.training.string()
            + ": patrol.racetrack and patrol.formation: no circuit fits the world within the "
            + std::to_string(result.geometry.maximumSamplingAttempts) + " attempts of maximumSamplingAttempts");
    parameters.geometry = *geometry;
    return result;
}

} // namespace ppo::examples::bluedefense::defenders
