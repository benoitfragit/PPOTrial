// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Evaluation/evaluation_campaign.cpp
 * @brief The cases of an Airspace evaluation, one step at a time (see the header).
 */
#include "evaluation_campaign.hpp"

#include "airspacemeta.hpp"
#include "external_training.hpp"
#include "settings_object.hpp"
#include "sharedworldcomponents.hpp"
#include "snasystem.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppo::evaluation {

namespace {

/**
* @brief Returns true when a test state defines planar coordinates.
*/
bool
RequiresNorthEast(ppo::config::EvaluationEntityState const& state)
{
    return state.m_north.has_value() && state.m_east.has_value();
}

/**
* @brief Returns true when a test state defines the minimum aircraft kinematics.
*/
bool
RequiresMobileState(ppo::config::EvaluationEntityState const& state)
{
    return RequiresNorthEast(state)
        && state.m_heading.has_value()
        && state.m_speed.has_value();
}

/**
* @brief Applies one parsed evaluation state to one runtime entity.
*/
void
ApplyInitialState(std::shared_ptr<ppo::model::Entity> const& entity,
                  ppo::config::EvaluationEntityState const& initialState)
{
    if (entity->has<ppo::model::sEntityState>())
    {
        auto [entityState] = entity->get<ppo::model::sEntityState>();

        if (initialState.m_north.has_value())
            entityState.m_x = *initialState.m_north;

        if (initialState.m_east.has_value())
            entityState.m_y = *initialState.m_east;

        if (initialState.m_heading.has_value())
            entityState.m_rotation = *initialState.m_heading;

        if (initialState.m_speed.has_value())
            entityState.m_speed = *initialState.m_speed;

        entityState.m_dx = entityState.m_speed * std::cos(entityState.m_rotation);
        entityState.m_dy = entityState.m_speed * std::sin(entityState.m_rotation);
        entityState.m_destroyed = false;
        entityState.m_prevDestroyed = false;
        entityState.m_destroyedById = entt::null;
    }
}

} // namespace

void
CaseResult::Add(CaseStep const& step) noexcept
{
    if (step.playerDestroyed)
        playerDestroyed += 1.F;
    if (step.targetDestroyed)
        targetDestroyed += 1.F;
    primaryPk = std::max(primaryPk, step.primaryPk);
    secondaryDestroyed += step.secondaryDestroyed;
}

void
CaseResult::Finish(int lastStep, int stepLimit) noexcept
{
    duration = static_cast<float>(stepLimit + 1) / static_cast<float>(lastStep + 1);
    timeout = lastStep >= stepLimit;
}

float
CaseResult::Score() const noexcept
{
    return 100.F * (targetDestroyed + primaryPk - playerDestroyed + duration + SecondaryBonus * secondaryDestroyed);
}

void
EvaluationCampaign::Load(std::filesystem::path const& scenario, EvaluatedAgentFactory const& evaluatedAgent)
{
    using ppo::serialization::NamingFile;
    m_scenario = ppo::config::LoadScenarioDefinition(scenario);
    NamingFile(scenario, [this] { ValidateScenario(); });

    m_cases = ppo::config::LoadEvaluationBufferDefinition(m_scenario.m_evaluation.m_casesFile);
    NamingFile(m_cases.m_sourcePath, [this] { ValidateCases(); });

    m_agents.clear();
    m_entities.clear();
    p_evaluated.reset();

    m_world = entt::registry{};
    auto& environment = m_world.ctx().emplace<ppo::model::sEnvironmentState>();
    environment.m_dt = m_scenario.m_evaluation.m_timeStep;
    environment.m_maxNorth = m_scenario.m_evaluation.m_maxNorth;
    environment.m_maxEast = m_scenario.m_evaluation.m_maxEast;
    m_caseCount = m_scenario.m_evaluation.m_nbTests > 0
        ? std::min<int>(m_scenario.m_evaluation.m_nbTests, static_cast<int>(m_cases.m_tests.size()))
        : static_cast<int>(m_cases.m_tests.size());
    m_stepLimit = std::max(m_scenario.m_evaluation.m_nbSteps, 1);
    m_evaluatedName = m_scenario.m_evaluation.m_evaluatedEntity;

    NamingFile(scenario, [this, &evaluatedAgent] {
        CreateEntities();
        ResolveTargets();
        CreateAgents(evaluatedAgent);
    });
}

/** @brief The scenario names its evaluated entity, with an agent and a primary target, and a cases file. */
void
EvaluationCampaign::ValidateScenario(void) const
{
    if (!m_scenario.m_evaluation.m_enabled)
        throw std::runtime_error("evaluation: missing key");

    std::string const& evaluated = m_scenario.m_evaluation.m_evaluatedEntity;
    for (auto const& entity : m_scenario.m_entities)
    {
        if (entity.m_name != evaluated)
            continue;

        if (entity.m_agents.empty())
            throw std::runtime_error("entities." + evaluated + ".agents: the evaluated entity needs an agent");

        if (entity.m_target.empty())
            throw std::runtime_error("entities." + evaluated + ".target: the evaluated entity needs a target");

        return;
    }

    throw std::runtime_error("evaluation.evaluatedEntity: \"" + evaluated + "\" is not an entity of the scenario");
}

/** @brief Every case gives every entity of the scenario its mandatory state. */
void
EvaluationCampaign::ValidateCases(void) const
{
    for (std::size_t index = 0; index < m_cases.m_tests.size(); ++index)
    {
        auto const& test = m_cases.m_tests[index];
        for (auto const& entity : m_scenario.m_entities)
        {
            auto const iter = test.m_entities.find(entity.m_name);
            bool const isMobile = entity.m_type == "Aircraft" || entity.m_type == "Mobile";
            if (iter != test.m_entities.end()
                && (isMobile ? RequiresMobileState(iter->second) : RequiresNorthEast(iter->second)))
                continue;

            throw std::runtime_error("tests[" + std::to_string(index) + "].entities." + entity.m_name
                + (isMobile ? ": a mobile needs its north, east, heading and speed"
                            : ": this entity needs its north and east"));
        }
    }
}

/** @brief The entities of the scenario, in its order. */
void
EvaluationCampaign::CreateEntities(void)
{
    for (auto const& definition : m_scenario.m_entities)
    {
        auto entity = ppo::examples::airspace::CreateEntity(
            definition.m_type, m_world, definition.m_platform, definition.m_side);
        if (entity == nullptr)
            throw std::runtime_error("entities." + definition.m_name + ".type: \"" + definition.m_type
                + "\" is not \"Mobile\", \"RestrictedZone\" or \"Objective\"");

        m_entities.emplace(definition.m_name, entity);
        if (definition.m_name == m_evaluatedName)
            p_evaluated = entity;
    }
}

/** @brief Gives every SNA its target; the evaluated entity's is the primary target. */
void
EvaluationCampaign::ResolveTargets(void)
{
    m_primaryTargetId = entt::null;

    for (auto const& definition : m_scenario.m_entities)
    {
        auto const& entity = m_entities.at(definition.m_name);
        if (definition.m_target.empty() || !entity->has<ppo::model::sSNAState>())
            continue;

        auto const target = m_entities.find(definition.m_target);
        if (target == m_entities.end())
            throw std::runtime_error("entities." + definition.m_name + ".target: \"" + definition.m_target
                + "\" is not an entity of the scenario");

        auto [snaState] = entity->get<ppo::model::sSNAState>();
        snaState.m_target = target->second->uniqid();

        if (definition.m_name == m_evaluatedName)
            m_primaryTargetId = snaState.m_target;
    }

    if (m_primaryTargetId == entt::null)
        throw std::runtime_error("evaluation.evaluatedEntity: \"" + m_evaluatedName
            + "\" has no missile for its target");
}

/** @brief The scenario's agents: `evaluatedAgent` for the evaluated entity, production agents for the others. */
void
EvaluationCampaign::CreateAgents(EvaluatedAgentFactory const& evaluatedAgent)
{
    for (auto const& definition : m_scenario.m_entities)
    {
        auto const& entity = m_entities.at(definition.m_name);
        bool const evaluated = definition.m_name == m_evaluatedName;
        for (auto const& agentName : definition.m_agents)
        {
            auto agent = evaluated
                ? evaluatedAgent(*entity)
                : ppo::examples::airspace::CreateAgent(agentName, *entity);
            // Nobody drives the training agent of an opponent.
            if (agent == nullptr || dynamic_cast<ppo::model::IExternalTrainingAgent*>(agent.get()) != nullptr)
                throw std::runtime_error("entities." + definition.m_name + ".agents: \"" + agentName
                    + "\" is not the production agent of RLMission");

            m_agents.push_back(std::move(agent));
        }
    }
}

void
EvaluationCampaign::ResetCase(std::size_t index)
{
    auto const& test = m_cases.m_tests.at(index);
    for (auto const& [name, entity] : m_entities)
    {
        entity->Init();
        ApplyInitialState(entity, test.m_entities.at(name));
    }

    // Agents read their first observation: every entity must have its state before.
    for (auto const& agent : m_agents)
        agent->Init();
}

/** @brief An SNA whose Pk on another entity exceeds 0.95 destroys it. */
void
EvaluationCampaign::ResolveDestructions(void)
{
    for (auto& [_, entity] : m_entities)
    {
        if (!entity->has<ppo::model::sEntityState, ppo::model::sSNAState>())
            continue;

        auto const [entityState, __] = entity->get<ppo::model::sEntityState, ppo::model::sSNAState>();
        if (entityState.m_destroyed)
            continue;

        for (auto& [__, otherEntity] : m_entities)
        {
            if (otherEntity == entity
            || !otherEntity->has<ppo::model::sEntityState>())
                continue;

            auto [otherEntityState] = otherEntity->get<ppo::model::sEntityState>();

            if (otherEntityState.m_destroyed)
            {
                otherEntityState.m_prevDestroyed = true;
                continue;
            }

            if (float const pk = ppo::model::SNASystem::EvaluateDestruction(*entity.get(), *otherEntity.get());
                0.95F < pk)
            {
                otherEntityState.m_destroyed = true;
                otherEntityState.m_destroyedById = entity->uniqid();
            }
        }
    }
}

CaseStep
EvaluationCampaign::Step()
{
    // Every agent acts before any entity moves, and observes once the destructions are resolved.
    for (auto const& agent : m_agents)
        agent->ChooseAction();
    for (auto const& [name, entity] : m_entities)
        entity->Advance();
    ResolveDestructions();
    for (auto const& agent : m_agents)
        (void)agent->SetNewState();

    CaseStep step{};
    if (p_evaluated->has<ppo::model::sSNAState>())
    {
        auto [snaState] = p_evaluated->get<ppo::model::sSNAState>();
        step.primaryPk = snaState.m_pk;
    }

    if (p_evaluated->has<ppo::model::sEntityState>())
    {
        auto [entityState] = p_evaluated->get<ppo::model::sEntityState>();
        step.playerDestroyed = entityState.m_destroyed;
    }

    if (m_world.any_of<ppo::model::sEntityState>(m_primaryTargetId))
    {
        auto [targetState] = m_world.view<ppo::model::sEntityState>().get(m_primaryTargetId);
        step.targetDestroyed = targetState.m_destroyed
            && targetState.m_destroyedById == p_evaluated->uniqid();
    }

    auto view = m_world.view<ppo::model::sEntityState>();
    for (auto entityId : view)
    {
        auto [entityState] = view.get(entityId);
        if (!entityState.m_destroyed
        ||  entityState.m_prevDestroyed
        ||  entityState.m_destroyedById != p_evaluated->uniqid()
        ||  entityState.m_side != ppo::model::eEntitySide::Hostile
        ||  entityId == m_primaryTargetId)
            continue;

        step.secondaryDestroyed += 1.F;
    }
    return step;
}

} // namespace ppo::evaluation
