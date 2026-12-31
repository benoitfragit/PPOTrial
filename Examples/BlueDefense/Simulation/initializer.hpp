// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/initializer.hpp
 * @brief Places the entities at the start of an episode: patrol, roles, objective, reds and zones.
 */
#pragma once
#include "entity.hpp"
#include "blue_team_roles.hpp"
#include "patrol_geometry.hpp"
#include "sharedworldcomponents.hpp"
#include "spawn.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>

namespace ppo::examples::bluedefense {
/**
 * @brief Mutable episode-initialization state shared by the scenario loader.
 */
struct InitializerContext {
    std::mt19937 rng{std::random_device{}()};
    std::size_t count{};
    std::size_t next{};
    /** @brief Number of ECS team steps already resolved in this episode. */
    std::size_t elapsedSteps{};
    int side{1};
    SpawnSettings spawnSettings{};
    std::optional<EpisodeSpawnLayout> episodeLayout{};
    /** @brief Configured initial/reference speed of P blue mobiles. */
    float patrolCruiseSpeed{300.F};
    /** @brief Maximum blue yaw rate used to reject infeasible turns. */
    float patrolMaximumRotationRate{0.8F};
    /** @brief Blue collision radius used to validate the sampled wedge. */
    float patrolCollisionDistance{1000.F};
    float patrolMinimumSeparationMeters{2500.F};
    float patrolMaximumSpeed{750.F};
    /** @brief Configured family sampled exactly once per episode. */
    defenders::PatrolGeometrySettings patrolGeometrySettings{};
    /** @brief Immutable continuous racetrack used by the current episode. */
    defenders::PatrolGeometry patrolGeometry{};
    /** @brief Snapshot-only rendering samples generated once per episode. */
    ppo::model::sPatrolTrackOverlay patrolTrackOverlay{};
    /** @brief Exact role-ordered patrol references last supplied to MAPPO. */
    ppo::model::sPatrolReferenceOverlay patrolReferenceOverlay{};
    /** @brief True after a feasible geometry has been sampled for the reset. */
    bool patrolGeometryReady{false};
    /**
     * @brief Why the current episode could not be placed, empty when it was.
     * @details Entity::Init is noexcept: InitializeEntity writes its error here, and leaves the world as it is
     *          until the error is cleared. The scenario's loader and the blue controller throw it.
     */
    std::string initializationError{};
    /** @brief Monotonic episode number used by diagnostics. */
    std::uint64_t episodeIndex{};
    /** @brief Current roles; combat leader loss rebuilds the physical assignment. */
    std::optional<defenders::BlueTeamRoles> blueTeamRoles{};
    float arclength{0.F};
    bool evaluationOverride{false};
    int evaluationSide{1};
    /** @brief Preferred fractional phase of the newly generated racetrack. */
    float evaluationPhaseFraction{0.F};
};

/**
 * @brief Initializes one scenario entity for a random training episode or a
 * deterministic evaluation case.
 * @param entity Entity whose ECS state is reset.
 * @details An episode that cannot be placed is reported by InitializerContext::initializationError.
 */
void InitializeEntity(ppo::model::Entity& entity);
}
