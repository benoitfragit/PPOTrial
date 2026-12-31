// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Env/src/environment.cpp
* @brief The ECS world of the 2D examples, stepped by its caller.
*/
#include "environment.hpp"
#include "settings_object.hpp"
#include "utils.hpp"

namespace ppo::model {

Environment::Environment(void)
{
    m_world.ctx().emplace<sEnvironmentState>();
}

bool Environment::SetWorldRules(std::unique_ptr<IWorldRules> rules)
{
    if (rules == nullptr)
        return false;

    m_worldRules = std::move(rules);
    return true;
}

entt::registry&
Environment::World(void) noexcept
{
    return m_world;
}

bool
Environment::SetEntityInitializer(Entity::InitializerSystem initializer) noexcept
{
    m_entityInitializer = initializer;
    return true;
}

void
Environment::AddEntity(std::shared_ptr<Entity> entity)
{
    entity->SetInitializerSystem(m_entityInitializer);
    m_entities.push_back(std::move(entity));
}

void
Environment::AddAgent(std::shared_ptr<IAgent> agent)
{
    m_agents.push_back(std::move(agent));
}

/**
* @brief First half of a step: rules before the step, re-initialization after an ended episode.
*/
void
Environment::BeginStep(void)
{
    if (m_worldRules != nullptr)
        m_worldRules->BeforeStep(m_entities);

    if (!m_reinitRequest)
        return;

    // Agents read their first observation: every entity must have its new state before.
    for (auto const& entity : m_entities)
        entity->Init();
    for (auto const& agent : m_agents)
        agent->Init();
    m_reinitRequest = false;
}

/**
* @brief Second half of a step: agents, entities, rules, agent feedback.
*/
bool
Environment::EndStep(void)
{
    // Every agent acts before any entity moves, and observes once the rules have resolved the step,
    // even when an agent before it has ended the episode.
    for (auto const& agent : m_agents)
        agent->ChooseAction();
    for (auto const& entity : m_entities)
        entity->Advance();
    if (m_worldRules != nullptr)
        m_worldRules->Resolve(m_entities);
    for (auto const& agent : m_agents)
    {
        bool const ended = agent->SetNewState();
        m_reinitRequest = m_reinitRequest || ended;
    }

    if (m_worldRules != nullptr)
        m_worldRules->AfterStep();
    return m_reinitRequest;
}

entt::registry const&
Environment::SteppedWorld(void) const noexcept
{
    return m_world;
}

void
Environment::LoadSettings(std::filesystem::path const& file)
{
    auto const settings = ppo::serialization::SettingsObject::Open(file).Object("environment");
    auto& state = m_world.ctx().get<sEnvironmentState>();
    state.m_maxNorth = settings.Number("maxNorth");
    state.m_maxEast  = settings.Number("maxEast");
    state.m_dt       = settings.Number("timeStep");
}

void
Environment::SeedInitialization(std::uint64_t seed)
{
    InitializationEngine(m_world).seed(seed);
}

void
Environment::RequestReinitialization(void) noexcept
{
    m_reinitRequest = true;
}

}
