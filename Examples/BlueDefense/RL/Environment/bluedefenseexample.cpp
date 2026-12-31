// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/RL/Environment/bluedefenseexample.cpp
 * @brief Creates the world of a BlueDefense scenario: its entities, red agents and blue controller.
 */
#include "bluedefenseexample.hpp"
#include "initializer.hpp"
#include "spawn_config.hpp"
#include "bluedefenserules.hpp"
#include "generalized_patrol_team_agent.hpp"
#include "patrol_config.hpp"

#include "airspacemeta.hpp"
#include "components.hpp"
#include "environment.hpp"
#include "scenarioconfig.hpp"
#include "settings_object.hpp"
#include "shared_settings.hpp"
#include "sharedworldcomponents.hpp"
#include "targetselector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppo::examples::bluedefense {
namespace {

/**
 * @brief Settings files of a scenario.
 * @details A BlueDefense scenario lives in the config/ of a project
 * (Examples/BlueDefense/projects/<name>), beside its patrol.json. The world files
 * (Environment.json, platforms) are shared in Examples/Shared/settings.
 */
defenders::PatrolSettingsFiles SettingsFor(std::filesystem::path const& scenarioPath)
{
    return defenders::PatrolSettingsIn(ppo::model::SharedSettings(), PatrolFileOf(scenarioPath));
}

/**
 * @brief Refuses to start without the model of the reds, which would then have no pilot.
 * @details Even for a stage without a red: the training would stop at the first one that has some.
 */
void RequireRedModel()
{
    std::filesystem::path const model = rl::BestMissionModel();
    if (!std::filesystem::exists(model))
        throw std::runtime_error(model.string() + " is missing: the reds play this model of RLMission. Train RLMission "
            "until it has a BEST, or copy back the one of its checkpoints/archive/");
}

using EntityDefinition = ppo::config::ScenarioEntityDefinition;
using Entities = std::map<std::string, std::shared_ptr<ppo::model::Entity>>;

/** @brief What the scenario declares: the model of the mobiles of each team, and the entities that do not move. */
struct DeclaredEntities final
{
    EntityDefinition const* blue{};
    EntityDefinition const* red{};
    std::vector<EntityDefinition const*> fixed{};
};

/** @brief Refuses an entity whose field `key` has another value than the only one supported. */
void Require(EntityDefinition const& entity, char const* const key, std::string const& value,
             std::string const& supported)
{
    if (value != supported)
        throw std::invalid_argument("entities." + entity.m_name + "." + key + ": \"" + value
            + "\" is not supported, only \"" + supported + "\" is");
}

/** @brief The agents of an entity: their classes, which their profile and mode choose. */
std::string AgentsOf(EntityDefinition const& entity)
{
    std::string result;
    for (std::string const& agent : entity.m_agents)
        result += (result.empty() ? "" : ", ") + agent;
    return result;
}

/** @brief Checks a mobile and keeps it as the model of its team: the mobiles of a team are all alike. */
void AddMobile(EntityDefinition const& mobile, DeclaredEntities& declared)
{
    if (mobile.m_side == ppo::model::eEntitySide::Unknown)
        throw std::invalid_argument("entities." + mobile.m_name + ".side: neither \"Friend\" nor \"Hostile\"");
    bool const blue = mobile.m_side == ppo::model::eEntitySide::Friend;
    EntityDefinition const*& model = blue ? declared.blue : declared.red;
    if (mobile.m_platform.empty())
        throw std::invalid_argument("entities." + mobile.m_name + ".platform: a mobile needs a platform");
    if (model != nullptr)
        Require(mobile, "platform", mobile.m_platform, model->m_platform);
    // The blue controller drives every blue; each red has its own RLMission, in production.
    Require(mobile, "target", mobile.m_target, blue ? "" : "blue_objective");
    Require(mobile, "agents", AgentsOf(mobile), blue ? "" : "RLMission/production");
    model = &mobile;
}

/** @brief Checks an entity that does not move: the objective or the friendly zone. */
void AddFixedEntity(EntityDefinition const& entity, DeclaredEntities& declared)
{
    if (entity.m_name != "blue_objective" && entity.m_name != "blue_restricted_zone")
        throw std::invalid_argument("entities." + entity.m_name + ": a \"" + entity.m_type
            + "\" can only be blue_objective or blue_restricted_zone; hostile zones are in "
              "blueDefense.restrictedZones");
    Require(entity, "type", entity.m_type, entity.m_name == "blue_objective" ? "Objective" : "RestrictedZone");
    if (entity.m_side != ppo::model::eEntitySide::Friend)
        throw std::invalid_argument("entities." + entity.m_name + ".side: only \"Friend\" is supported");
    Require(entity, "target", entity.m_target, "");
    Require(entity, "agents", AgentsOf(entity), "");
    declared.fixed.push_back(&entity);
}

/**
 * @brief Checks the entities of a scenario.
 * @param reds Number of reds of an episode.
 * @throws std::invalid_argument naming the entity and its key.
 */
DeclaredEntities CheckEntities(ppo::config::ScenarioDefinition const& scenario, std::size_t const reds)
{
    DeclaredEntities result{};
    for (EntityDefinition const& entity : scenario.m_entities)
        if (entity.m_type == "Mobile")
            AddMobile(entity, result);
        else
            AddFixedEntity(entity, result);
    if (result.blue == nullptr)
        throw std::invalid_argument("entities: no \"Mobile\" on the side \"Friend\"");
    if (reds > 0U && result.red == nullptr)
        throw std::invalid_argument("entities: no \"Mobile\" on the side \"Hostile\" for the "
            + std::to_string(reds) + " reds of blueDefense.redTeam.activeCount");
    for (char const* const name : {"blue_objective", "blue_restricted_zone"})
        if (std::none_of(result.fixed.begin(), result.fixed.end(),
                [name](EntityDefinition const* entity) { return entity->m_name == name; }))
            throw std::invalid_argument(std::string{"entities."} + name + ": missing key");
    return result;
}

/** @brief Creates one named entity of the world. */
ppo::model::Entity& CreateEntity(Entities& entities, ppo::model::Environment& environment, std::string const& name,
                                 std::string const& type, std::string const& platform,
                                 ppo::model::eEntitySide const side)
{
    // Only the id of a zone is free.
    if (entities.count(name) != 0U)
        throw std::invalid_argument("blueDefense.restrictedZones: \"" + name + "\" is the id of another entity");
    auto entity = ppo::examples::airspace::CreateEntity(type, environment, platform, side);
    if (!entity)
        throw std::invalid_argument(name + ": no " + type + " can be created on the platform \"" + platform + '"');
    entity->add<ppo::model::sEntityMetadata>(ppo::model::sEntityMetadata{name, platform});
    return *entities.emplace(name, std::move(entity)).first->second;
}

/** @brief Creates one mobile from the model of its team. */
ppo::model::Entity& CreateMobile(Entities& entities, ppo::model::Environment& environment, std::string const& name,
                                 EntityDefinition const& model)
{
    ppo::model::Entity& mobile = CreateEntity(
        entities, environment, name, model.m_type, model.m_platform, model.m_side);
    auto& sensor = mobile.add<ppo::model::sPseudoLidarState>();
    sensor.m_nearestCollisionRanges.fill(1.F);
    return mobile;
}

/** @brief The missile state of a red or of a zone, which its platform gives. */
ppo::model::sSNAState& MissilesOf(ppo::model::Entity& entity, std::string const& name)
{
    if (!entity.has<ppo::model::sSNAState>())
        throw std::invalid_argument(name + ": its platform has no missile");
    auto [missiles] = entity.get<ppo::model::sSNAState>();
    return missiles;
}

std::string BlueName(std::size_t const index) { return "blue_" + std::to_string(index + 1U); }
std::string RedName(std::size_t const index) { return "red_" + std::to_string(index + 1U); }

/**
 * @brief Creates the entities of the world, then the agent of each red.
 * @details Their order of creation is part of the result of a step: keep it.
 */
Entities CreateEntities(DeclaredEntities const& declared, SpawnSettings const& spawn,
                        ppo::model::Environment& environment,
                        std::vector<std::shared_ptr<ppo::model::IAgent>>& agents)
{
    Entities entities;
    for (EntityDefinition const* const fixed : declared.fixed)
        CreateEntity(entities, environment, fixed->m_name, fixed->m_type, fixed->m_platform, fixed->m_side);
    for (std::size_t index = 0U; index < spawn.blueTeam.activeCount; ++index)
        CreateMobile(entities, environment, BlueName(index), *declared.blue);
    for (std::size_t index = 0U; index < spawn.redTeam.activeCount; ++index)
    {
        std::string const name = RedName(index);
        ppo::model::Entity& red = CreateMobile(entities, environment, name, *declared.red);
        auto agent = ppo::examples::airspace::CreateAgent(declared.red->m_agents.front(), environment, red);
        if (!agent)
            throw std::invalid_argument(name + ": its agent " + declared.red->m_agents.front() + " cannot be created");
        agents.push_back(std::move(agent));
    }
    for (RestrictedZoneSpawnSettings const& zone : spawn.restrictedZones.items)
        CreateEntity(entities, environment, zone.id, "RestrictedZone", zone.platform,
            ppo::model::eEntitySide::Hostile);

    auto const objective = entities.at("blue_objective")->uniqid();
    for (std::size_t index = 0U; index < spawn.redTeam.activeCount; ++index)
        MissilesOf(*entities.at(RedName(index)), RedName(index)).m_target = objective;
    return entities;
}

/** @brief Gives each hostile zone the lethal radius of its platform: a random objective keeps away from it. */
void SetLethalRadii(Entities const& entities, RestrictedZonesSpawnSettings& zones)
{
    for (RestrictedZoneSpawnSettings& zone : zones.items)
    {
        zone.lethalRadiusMeters = MissilesOf(*entities.at(zone.id), zone.id).m_maxNoescapeZone;
        if (zones.enabled && zone.enabled && zone.enabledProbability > 0.F
            && (!std::isfinite(zone.lethalRadiusMeters) || zone.lethalRadiusMeters <= 0.F))
            throw std::invalid_argument(zone.id + ": the lethal radius of its platform \"" + zone.platform
                + "\" is not above 0");
    }
}

/** @brief Creates the controller of the blue team, the last agent of the world. */
std::shared_ptr<defenders::GeneralizedPatrolMappoAgent> CreateBlueController(
    Entities const& entities, SpawnSettings const& spawn, defenders::PatrolSettings const& patrol,
    ppo::model::Environment& environment)
{
    std::array<ppo::model::BaseEntity*, defenders::TeamCapacity::MaximumBlueMobiles> blues{};
    std::array<ppo::model::BaseEntity*, defenders::TeamCapacity::MaximumRedMobiles> reds{};
    for (std::size_t index = 0U; index < spawn.blueTeam.activeCount; ++index)
        blues[index] = entities.at(BlueName(index)).get();
    for (std::size_t index = 0U; index < spawn.redTeam.activeCount; ++index)
        reds[index] = entities.at(RedName(index)).get();
    return environment.CreateAgent<defenders::GeneralizedPatrolMappoAgent>(
        blues, spawn.blueTeam.activeCount, reds, spawn.redTeam.activeCount,
        *entities.at("blue_objective"), patrol.parameters, patrol.training);
}

/** @brief The settings InitializeEntity draws the episodes from. */
void FillInitializerContext(InitializerContext& context, SpawnSettings spawn,
                            defenders::PatrolSettings const& patrol)
{
    context.rng.seed(patrol.training.seed);
    context.spawnSettings = std::move(spawn);
    context.patrolCruiseSpeed = patrol.parameters.cruiseSpeed;
    context.patrolMaximumRotationRate = patrol.parameters.maxRotationRate;
    context.patrolCollisionDistance = patrol.parameters.collisionDistance;
    context.patrolMinimumSeparationMeters = patrol.training.noThreatPatrol.minimumSeparationMeters;
    context.patrolMaximumSpeed = patrol.parameters.maxSpeed;
    context.patrolGeometrySettings = patrol.geometry;
}

/** @brief Checks that an episode with a fixed objective can place its reds. */
void CheckLayout(SpawnSettings const& spawn, WorldBounds const& bounds)
{
    std::mt19937 validationRng{0U};
    std::string diagnostic;
    if (spawn.objective.mode == ObjectiveSpawnMode::Fixed
        && !GenerateEpisodeSpawnLayout(1, spawn, bounds, validationRng, &diagnostic))
        throw std::invalid_argument("blueDefense: " + diagnostic);
}

} // namespace

std::filesystem::path PatrolFileOf(std::filesystem::path const& scenario)
{
    std::filesystem::path const folder = std::filesystem::absolute(scenario).parent_path();
    std::filesystem::path const former = folder / "blue_patrol_training.json";
    std::filesystem::path const file = folder / "patrol.json";
    return !std::filesystem::exists(file) && std::filesystem::exists(former) ? former : file;
}

nlohmann::json ReadBlueDefense(std::filesystem::path const& scenario)
{
    return ppo::serialization::SettingsObject::Open(scenario).Value("blueDefense");
}

std::shared_ptr<defenders::GeneralizedPatrolMappoAgent> LoadExternalScenario(
    std::filesystem::path const& path, nlohmann::json const& blueDefense, ppo::model::Environment& environment)
{
    RequireRedModel();
    environment.SetEntityInitializer(&InitializeEntity);
    environment.SetWorldRules(std::make_unique<BlueDefenseWorldRules>());

    auto const scenario = ppo::config::LoadScenarioDefinition(path);
    defenders::PatrolSettingsFiles const files = SettingsFor(path);
    defenders::PatrolSettings patrol = defenders::LoadPatrolSettings(files);
    WorldBounds const bounds{patrol.parameters.halfNorth, patrol.parameters.halfEast};

    std::vector<std::shared_ptr<ppo::model::IAgent>> agents;
    SpawnSettings spawn{};
    Entities const entities = ppo::serialization::NamingFile(path, [&] {
        spawn = ParseSpawnSettings(blueDefense);
        CheckLayout(spawn, bounds);
        Entities created = CreateEntities(
            CheckEntities(scenario, spawn.redTeam.activeCount), spawn, environment, agents);
        if (spawn.objective.mode == ObjectiveSpawnMode::Randomized)
            SetLethalRadii(created, spawn.restrictedZones);
        return created;
    });

    auto* const registry = entities.begin()->second->registry();
    auto& context = registry->ctx().emplace<InitializerContext>();
    FillInitializerContext(context, spawn, patrol);
    context.count = entities.size();
    // The first episode already has the limits of Environment.json.
    auto& world = registry->ctx().get<ppo::model::sEnvironmentState>();
    world.m_maxNorth = 2.F * bounds.halfNorth;
    world.m_maxEast = 2.F * bounds.halfEast;

    // The world starts in its INIT state, which does not re-initialize: initialize the
    // first episode here; later resets use the registered initializer.
    for (auto const& [name, entity] : entities)
    {
        (void)name;
        entity->Init();
    }
    if (!context.initializationError.empty())
        throw std::runtime_error(path.string() + ": the first episode cannot start: " + context.initializationError);
    patrol.parameters.geometry = context.patrolGeometry;
    auto const blueController = CreateBlueController(entities, spawn, patrol, environment);
    agents.push_back(blueController);
    for (auto const& agent : agents)
        agent->Init();

    // The time step of the world, and its limits again.
    environment.LoadSettings(files.environment);
    return blueController;
}

} // namespace ppo::examples::bluedefense
