// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/initializer.cpp
 * @brief Places the entities at the start of an episode: patrol, roles, objective, reds and zones.
 */
#include "initializer.hpp"
#include "spawn.hpp"
#include "components.hpp"
#include "sharedworldcomponents.hpp"
#include "restrictedzonelidar.hpp"
#include "patrol_core.hpp"
#include "blue_team_roles.hpp"
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace ppo::examples::bluedefense {

namespace {

/**
 * @brief Samples the leader patrol solely for the Visualiseur.
 * @param config Episode context containing a valid immutable geometry.
 */
void BuildPatrolTrackOverlay(InitializerContext& config) noexcept
{
    auto& overlay = config.patrolTrackOverlay;
    overlay = ppo::model::sPatrolTrackOverlay{};
    overlay.m_sampleCount = overlay.SampleCapacity;
    float const length = defenders::CircuitLength(config.patrolGeometry);
    for (std::size_t sample = 0U; sample < overlay.m_sampleCount; ++sample)
    {
        float const arclength = length * static_cast<float>(sample)
            / static_cast<float>(overlay.m_sampleCount - 1U);
        auto const pose = defenders::EvaluatePatrolCurve(
            config.patrolGeometry, arclength);
        overlay.m_north[sample] = pose.north;
        overlay.m_east[sample] = pose.east;
    }
}

/** @brief Reuse the exact patrol/formation spawn for objective clearance. */
Spawn InitialBluePose(InitializerContext const& config,
                      WorldBounds const& bounds,
                      std::size_t physicalIndex)
{
    defenders::Parameters parameters{};
    parameters.halfNorth = bounds.halfNorth;
    parameters.halfEast = bounds.halfEast;
    parameters.cruiseSpeed = config.patrolCruiseSpeed;
    parameters.maxRotationRate = config.patrolMaximumRotationRate;
    parameters.collisionDistance = config.patrolCollisionDistance;
    parameters.geometry = config.patrolGeometry;
    // The roles cover every active blue.
    auto const assignment = config.blueTeamRoles->Assignment(physicalIndex);
    auto const leader = defenders::PatrolReference(
        parameters, config.arclength);
    defenders::Reference reference = leader;
    float speed{};
    if (assignment->role == defenders::BlueRole::Teammate)
    {
        auto const leaderPose = defenders::EvaluatePatrolCurve(
            parameters.geometry, config.arclength);
        auto const target = defenders::EvaluateFormationReference(
            parameters.geometry, leaderPose, assignment->formationSlot,
            parameters.cruiseSpeed);
        reference.north = target.pose.north;
        reference.east = target.pose.east;
        reference.heading = target.pose.heading;
        speed = target.speed;
    }
    auto const mobile = defenders::OnReference(parameters, reference);
    if (assignment->role == defenders::BlueRole::Leader)
        speed = mobile.speed;
    return {mobile.north, mobile.east, mobile.heading, speed, false};
}

} // namespace

void InitializeEntity(ppo::model::Entity& entity)
{
    auto* registry = entity.registry();
    if (!registry || !registry->ctx().contains<InitializerContext>()
        || !entity.has<ppo::model::sEntityState, ppo::model::sEntityMetadata>())
        return;

    auto& config = registry->ctx().get<InitializerContext>();
    if (config.count == 0 || !config.initializationError.empty())
        return;
    if (config.next == 0)
    {
        config.elapsedSteps = 0U;
        config.patrolReferenceOverlay =
            ppo::model::sPatrolReferenceOverlay{};
        auto const& world = registry->ctx().get<ppo::model::sEnvironmentState>();
        auto const bounds = WorldBounds{
            0.5F * world.m_maxNorth, 0.5F * world.m_maxEast};
        defenders::Parameters p{};
        p.halfNorth = bounds.halfNorth;
        p.halfEast = bounds.halfEast;
        p.cruiseSpeed = config.patrolCruiseSpeed;
        p.maxRotationRate = config.patrolMaximumRotationRate;
        p.collisionDistance = config.patrolCollisionDistance;
        defenders::PatrolSamplingConstraints const constraints{
            p.halfNorth, p.halfEast, p.cruiseSpeed, p.maxRotationRate,
            p.collisionDistance, config.patrolMinimumSeparationMeters,
            config.patrolMaximumSpeed};
        std::size_t const activeBlueCount =
            config.spawnSettings.blueTeam.activeCount;
        std::optional<float> const evaluationPhase = config.evaluationOverride
            ? std::optional<float>{config.evaluationPhaseFraction}
            : std::nullopt;
        auto const start = defenders::SampleGeneralizedPatrolStart(
            config.patrolGeometrySettings, constraints, activeBlueCount,
            config.rng, evaluationPhase);
        if (!start)
        {
            config.patrolGeometryReady = false;
            config.patrolTrackOverlay = ppo::model::sPatrolTrackOverlay{};
            config.episodeLayout.reset();
            config.blueTeamRoles.reset();
            config.initializationError = "config/patrol.json: patrol.racetrack and patrol.formation: no circuit and "
                "wedge without collision for " + std::to_string(activeBlueCount) + " blues within the "
                + std::to_string(config.patrolGeometrySettings.maximumSamplingAttempts)
                + " attempts of maximumSamplingAttempts";
            return;
        }
        config.patrolGeometry = start->geometry;
        config.patrolGeometryReady = true;
        config.arclength = start->arclength;
        BuildPatrolTrackOverlay(config);
        config.blueTeamRoles = defenders::BlueTeamRoles::Sample(
            activeBlueCount, config.rng);
        config.side = config.evaluationOverride
            ? (config.evaluationSide < 0 ? -1 : 1)
            : (std::bernoulli_distribution{0.5}(config.rng) ? 1 : -1);
        ++config.episodeIndex;
        auto const& geometry = start->geometry;
        std::clog << "[BLUE PATROL] Episode " << config.episodeIndex
                  << " racetrack length=" << geometry.length
                  << "m width=" << geometry.width
                  << "m heading=" << geometry.heading
                  << "rad anchor=(" << geometry.anchorNorth << ','
                  << geometry.anchorEast << ")m wedge="
                  << geometry.separationDistance << "m/"
                  << geometry.separationAngle << "rad direction="
                  << (geometry.direction > 0 ? "counter-clockwise" : "clockwise")
                  << " leader=blue_" << config.blueTeamRoles->LeaderPhysicalIndex() + 1U
                  << '\n';
        std::vector<Spawn> initialBlues;
        initialBlues.reserve(activeBlueCount);
        for (std::size_t index = 0U; index < activeBlueCount; ++index)
            initialBlues.push_back(InitialBluePose(config, bounds, index));
        std::string spawnDiagnostic;
        config.episodeLayout = GenerateEpisodeSpawnLayout(
            config.side, config.spawnSettings, bounds, config.rng,
            &spawnDiagnostic, &initialBlues);
        if (!config.episodeLayout)
            config.initializationError = "config/scenario.json: blueDefense: " + spawnDiagnostic;
    }

    if (!config.episodeLayout)
        return;

    auto const& [metadata] = entity.get<ppo::model::sEntityMetadata>();
    auto const& world = registry->ctx().get<ppo::model::sEnvironmentState>();
    auto const bounds = WorldBounds{0.5F * world.m_maxNorth, 0.5F * world.m_maxEast};
    auto pose = MakeSpawn(metadata.m_name, *config.episodeLayout);
    auto const blue = TeamIndex(metadata.m_name, "blue_");
    if (blue && *blue < config.spawnSettings.blueTeam.activeCount)
        pose = InitialBluePose(config, bounds, *blue);
    if (pose)
    {
        auto [state] = entity.get<ppo::model::sEntityState>();
        state.m_x = pose->north;
        state.m_y = pose->east;
        state.m_rotation = pose->heading;
        state.m_speed = pose->speed;
        state.m_destroyed = pose->destroyed;
        state.m_prevDestroyed = pose->destroyed;
        if (entity.has<ppo::model::sFlightModelState>())
        {
            auto [flight] = entity.get<ppo::model::sFlightModelState>();
            flight.m_acc = 0.F;
            flight.m_accpsi = 0.F;
        }
        if (entity.has<ppo::model::sSNAControlState>())
        {
            auto [control] = entity.get<ppo::model::sSNAControlState>();
            control.m_accCmd = 0.F;
            control.m_rotSpeedCmd = 0.F;
        }
    }
    config.next = (config.next + 1U) % config.count;
    if (config.next == 0U)
        ppo::model::UpdateRestrictedZonePseudoLidars(
            *registry, ppo::model::eEntitySide::Friend,
            defenders::Parameters{}.cautionDistance);
}
} // namespace ppo::examples::bluedefense
