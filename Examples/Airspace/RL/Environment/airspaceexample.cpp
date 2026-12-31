// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Environment/airspaceexample.cpp
 * @brief Loads the training scenario of RLMission or RLSNA into a world.
 */
#include "airspaceexample.hpp"
#include "airspacemeta.hpp"
#include "airspaceworldrules.hpp"
#include "randominitializersystem.hpp"

#include "components.hpp"
#include "entity.hpp"
#include "environment.hpp"
#include "scenarioconfig.hpp"
#include "settings_object.hpp"
#include "shared_settings.hpp"
#include "sharedworldcomponents.hpp"

#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppo::examples::airspace {
namespace {


/**
* @brief Tells whether one scenario entity type requires a platform file.
* @param entityType Scenario type string.
* @return True when the type needs a platform JSON file.
*/
bool
RequiresPlatform(std::string const& entityType) noexcept
{
    // Preserve the historical platform-loading behavior.
    return entityType == "Mobile" || entityType == "RestrictedZone"
        || entityType == "Aircraft" || entityType == "SAM";
}

/** @brief An agent of the scenario and the entity it controls. */
struct ScenarioAgent final
{
    std::shared_ptr<ppo::model::IAgent> agent;
    entt::entity entity{ entt::null };
};

/**
* @brief Creates the entities and the agents of a scenario.
*
* Each entity is created with the agents that the scenario gives it; the names of
* the targets are resolved once all the entities exist.
*
* @param scenario The scenario.
* @param environment Environment that receives them.
* @return The agents, in the order of the scenario.
* @throws std::runtime_error naming the key and the value it refuses.
*/
std::vector<ScenarioAgent>
CreateScenario(ppo::config::ScenarioDefinition const& scenario, ppo::model::Environment& environment)
{
    std::vector<ScenarioAgent> agents{};
    std::map<std::string, std::shared_ptr<ppo::model::Entity>> entities{};

    for (auto const& entityDef : scenario.m_entities)
    {
        std::string const key = "entities." + entityDef.m_name;
        if (RequiresPlatform(entityDef.m_type) && entityDef.m_platform.empty())
            throw std::runtime_error(key + ".platform: the type \"" + entityDef.m_type + "\" needs a platform");

        auto entity = CreateEntity(
            entityDef.m_type,
            environment,
            entityDef.m_platform,
            entityDef.m_side);

        if (entity == nullptr)
            throw std::runtime_error(key + ".type: \"" + entityDef.m_type
                + "\" is not \"Mobile\", \"RestrictedZone\" or \"Objective\"");

        for (auto const& agentName : entityDef.m_agents)
        {
            std::shared_ptr<ppo::model::IAgent> agent = CreateAgent(agentName, environment, *entity);
            if (agent == nullptr)
                throw std::runtime_error(key + ".agents: \"" + agentName
                    + "\" is neither an agent of RLMission nor the training agent of RLSNA");
            agents.push_back({ std::move(agent), entity->uniqid() });
        }

        entities[entityDef.m_name] = entity;
    }

    for (auto const& entityDef : scenario.m_entities)
    {
        auto const& entity = entities.at(entityDef.m_name);
        if (entityDef.m_target.empty() || !entity->has<ppo::model::sSNAState>())
            continue;

        auto const target = entities.find(entityDef.m_target);
        if (target == entities.end())
            throw std::runtime_error("entities." + entityDef.m_name + ".target: \"" + entityDef.m_target
                + "\" is not an entity of the scenario");

        auto [snaState] = entity->get<ppo::model::sSNAState>();
        snaState.m_target = target->second->uniqid();
    }

    return agents;
}

/** @brief The agent in training mode, the only one of the scenario. */
ExternalScenario
FindTrainedAgent(std::vector<ScenarioAgent> const& agents)
{
    ExternalScenario trained{};
    for (ScenarioAgent const& candidate : agents)
    {
        auto external = std::dynamic_pointer_cast<ppo::model::IExternalTrainingAgent>(candidate.agent);
        if (external == nullptr)
            continue;
        if (trained.agent != nullptr)
            throw std::runtime_error("entities: more than one agent in training mode");
        trained = { std::move(external), candidate.entity };
    }
    if (trained.agent == nullptr)
        throw std::runtime_error("entities: no agent in training mode");
    return trained;
}

} // namespace

ExternalScenario LoadExternalScenario(
    std::filesystem::path const& scenarioPath, ppo::model::Environment& environment)
{
    environment.SetEntityInitializer(&ppo::model::RandomInitiliazerSystem::Init);
    environment.SetWorldRules(std::make_unique<AirspaceWorldRules>());

    auto const scenario = ppo::config::LoadScenarioDefinition(scenarioPath);
    ExternalScenario const trained = ppo::serialization::NamingFile(
        scenarioPath, [&] { return FindTrainedAgent(CreateScenario(scenario, environment)); });
    trained.agent->LoadSettings(scenarioPath.parent_path() / "rewards.json");
    environment.LoadSettings(ppo::model::SharedSettings() / "Environment.json");
    return trained;
}

} // namespace ppo::examples::airspace
