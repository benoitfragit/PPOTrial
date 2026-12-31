// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Env/src/scenarioconfig.cpp
* @brief What a scenario file holds: entities, agents and evaluation.
*/
#include "scenarioconfig.hpp"

#include "settings_object.hpp"

#include <utility>

namespace ppo::config {

namespace {

using ppo::serialization::SettingsObject;

/**
* @brief Resolves a path of a scenario file, relative to the folder of that file.
*/
std::filesystem::path
ResolveRelativePath(std::filesystem::path const& sourcePath, std::filesystem::path const& candidate)
{
    if (candidate.is_absolute())
        return candidate;

    return (sourcePath.parent_path() / candidate).lexically_normal();
}

/**
* @brief Reads the side of an entity; an entity without a side is neutral (Unknown).
*/
ppo::model::eEntitySide
ReadSide(SettingsObject const& entity)
{
    std::string const name = entity.OptionalText("side");
    if (name == "Hostile")
        return ppo::model::eEntitySide::Hostile;

    if (name == "Friend")
        return ppo::model::eEntitySide::Friend;

    if (!name.empty() && name != "Unknown")
        entity.Fail("side", "is not \"Friend\", \"Hostile\" or \"Unknown\"");

    return ppo::model::eEntitySide::Unknown;
}

/**
* @brief Opens the agent profiles a scenario refers to, when it names their file.
*/
std::optional<SettingsObject>
OpenAgentProfiles(std::filesystem::path const& scenarioPath, SettingsObject const& scenario)
{
    std::string const name = scenario.OptionalText("agentProfiles");
    if (name.empty())
        return std::nullopt;

    return SettingsObject::Open(ResolveRelativePath(scenarioPath, name)).Object("profiles");
}

/**
* @brief Reads the agents of an entity: the agent type each profile and mode stand for.
*/
std::vector<std::string>
ReadAgents(SettingsObject const& entity, std::optional<SettingsObject> const& profiles)
{
    std::vector<std::string> agents;
    if (!entity.Has("agents"))
        return agents;

    for (SettingsObject const& agent : entity.Objects("agents"))
    {
        std::string const profile = agent.Text("profile");
        std::string const mode = agent.Text("mode");
        if (!profiles || !profiles->Has(profile))
            agent.Fail("profile", "is not a profile of the scenario's agentProfiles file");

        SettingsObject const modes = profiles->Object(profile);
        if (!modes.Has(mode))
            agent.Fail("mode", "is not a mode of the profile \"" + profile + "\"");

        agents.push_back(modes.Text(mode));
    }
    return agents;
}

/**
* @brief Reads one entity of a scenario.
*/
ScenarioEntityDefinition
ReadEntity(std::string const& name, SettingsObject const& section, std::optional<SettingsObject> const& profiles)
{
    ScenarioEntityDefinition entity{};
    entity.m_name = name;
    entity.m_type = section.Text("type");
    entity.m_platform = section.OptionalText("platform");
    entity.m_side = ReadSide(section);
    entity.m_target = section.OptionalText("target");
    entity.m_agents = ReadAgents(section, profiles);
    return entity;
}

/**
* @brief Reads a number that may be left out.
*/
std::optional<float>
ReadOptionalNumber(SettingsObject const& section, char const* key)
{
    return section.Has(key) ? std::optional<float>{ section.Number(key) } : std::nullopt;
}

/**
* @brief Reads the evaluation settings of a scenario.
*/
EvaluationDefinition
ReadEvaluation(std::filesystem::path const& scenarioPath, SettingsObject const& section)
{
    EvaluationDefinition evaluation{};
    evaluation.m_enabled = true;
    evaluation.m_evaluatedEntity = section.OptionalText("evaluatedEntity");
    evaluation.m_casesFile = ResolveRelativePath(scenarioPath, section.Text("casesFile"));
    if (section.Has("nbTests"))
        evaluation.m_nbTests = static_cast<int>(section.Integer("nbTests"));
    if (section.Has("nbSteps"))
        evaluation.m_nbSteps = static_cast<int>(section.Integer("nbSteps"));
    evaluation.m_timeStep = ReadOptionalNumber(section, "timeStep").value_or(evaluation.m_timeStep);
    evaluation.m_maxNorth = ReadOptionalNumber(section, "maxNorth").value_or(evaluation.m_maxNorth);
    evaluation.m_maxEast = ReadOptionalNumber(section, "maxEast").value_or(evaluation.m_maxEast);
    return evaluation;
}

/**
* @brief Reads the state an evaluation case gives to an entity.
*/
EvaluationEntityState
ReadState(SettingsObject const& section)
{
    EvaluationEntityState state{};
    state.m_north = ReadOptionalNumber(section, "north");
    state.m_east = ReadOptionalNumber(section, "east");
    state.m_heading = ReadOptionalNumber(section, "heading");
    state.m_speed = ReadOptionalNumber(section, "speed");
    return state;
}

} // namespace

ScenarioDefinition
LoadScenarioDefinition(std::filesystem::path const& scenarioPath)
{
    ScenarioDefinition definition{};
    definition.m_sourcePath = scenarioPath;

    SettingsObject const scenario = SettingsObject::Open(definition.m_sourcePath);
    std::optional<SettingsObject> const profiles = OpenAgentProfiles(definition.m_sourcePath, scenario);

    SettingsObject const entities = scenario.Object("entities");
    for (std::string const& name : entities.Keys())
        definition.m_entities.push_back(ReadEntity(name, entities.Object(name), profiles));
    if (definition.m_entities.empty())
        scenario.Fail("entities", "has no entity");

    if (scenario.Has("evaluation"))
        definition.m_evaluation = ReadEvaluation(definition.m_sourcePath, scenario.Object("evaluation"));

    return definition;
}

EvaluationBufferDefinition
LoadEvaluationBufferDefinition(std::filesystem::path const& bufferPath)
{
    EvaluationBufferDefinition definition{};
    definition.m_sourcePath = bufferPath;

    SettingsObject const content = SettingsObject::Open(definition.m_sourcePath);
    for (SettingsObject const& section : content.Objects("tests"))
    {
        EvaluationTestDefinition test{};
        test.m_name = section.OptionalText("name");

        SettingsObject const entities = section.Object("entities");
        for (std::string const& name : entities.Keys())
            test.m_entities.emplace(name, ReadState(entities.Object(name)));

        definition.m_tests.push_back(std::move(test));
    }
    if (definition.m_tests.empty())
        content.Fail("tests", "has no evaluation case");

    return definition;
}

} /* ppo::config */
