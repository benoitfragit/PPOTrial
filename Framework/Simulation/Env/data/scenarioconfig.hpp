// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Framework/Simulation/Env/data/scenarioconfig.hpp
* @brief What a scenario file holds: entities, agents and evaluation.
*/
#pragma once

#include "entitytypes.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ppo::config {

/**
* @brief Declarative description of one entity in a scenario file.
*/
struct ScenarioEntityDefinition
{
    /**
    * @brief Unique entity name used inside the scenario.
    */
    std::string m_name{};
    /**
    * @brief Logical entity type name.
    */
    std::string m_type{};
    /**
    * @brief Platform file name used for instantiation.
    */
    std::string m_platform{};
    /**
    * @brief Team side assigned to the entity.
    */
    ppo::model::eEntitySide m_side{ ppo::model::eEntitySide::Unknown };
    /**
    * @brief Name of the primary target entity.
    */
    std::string m_target{};
    /**
    * @brief The agents of the entity, each as "<profile>/<mode>": "RLMission/training", "RLMission/production"...
    */
    std::vector<std::string> m_agents{};
};

/**
* @brief Optional evaluation settings embedded in a scenario file.
*/
struct EvaluationDefinition
{
    /**
    * @brief True when the scenario contains evaluation settings.
    */
    bool m_enabled{ false };
    /**
    * @brief Name of the entity whose policy must be evaluated.
    */
    std::string m_evaluatedEntity{};
    /**
    * @brief Path to the evaluation cases file.
    */
    std::filesystem::path m_casesFile{};
    /**
    * @brief Number of evaluation tests to execute.
    */
    int m_nbTests{ 0 };
    /**
    * @brief Number of steps executed per evaluation test.
    */
    int m_nbSteps{ 0 };
    /**
    * @brief Evaluation time step in seconds.
    */
    float m_timeStep{ 0.2F };
    /**
    * @brief North-axis evaluation boundary.
    */
    float m_maxNorth{ 30000.F };
    /**
    * @brief East-axis evaluation boundary.
    */
    float m_maxEast{ 40000.F };
};

/**
* @brief Fully parsed scenario definition.
*/
struct ScenarioDefinition
{
    /**
    * @brief Source file path used to build the definition.
    */
    std::filesystem::path m_sourcePath{};
    /**
    * @brief Declared entity list.
    */
    std::vector<ScenarioEntityDefinition> m_entities{};
    /**
    * @brief Optional embedded evaluation configuration.
    */
    EvaluationDefinition m_evaluation{};
};

/**
* @brief Initial state override for one entity inside one evaluation test.
* @details The case files also hold accelerations (accpsi, acc), which are not read: the controls of the
*          entity set them at the first step.
*/
struct EvaluationEntityState
{
    /**
    * @brief Optional north position in meters.
    */
    std::optional<float> m_north{};
    /**
    * @brief Optional east position in meters.
    */
    std::optional<float> m_east{};
    /**
    * @brief Optional heading in radians.
    */
    std::optional<float> m_heading{};
    /**
    * @brief Optional scalar speed in meters per second.
    */
    std::optional<float> m_speed{};
};

/**
* @brief One named evaluation test containing states for multiple entities.
*/
struct EvaluationTestDefinition
{
    /**
    * @brief Human-readable test name.
    */
    std::string m_name{};
    /**
    * @brief Per-entity initial states keyed by entity name.
    */
    std::unordered_map<std::string, EvaluationEntityState> m_entities{};
};

/**
* @brief Parsed evaluation buffer file.
*/
struct EvaluationBufferDefinition
{
    /**
    * @brief Source file path used to build the definition.
    */
    std::filesystem::path m_sourcePath{};
    /**
    * @brief Ordered evaluation test list.
    */
    std::vector<EvaluationTestDefinition> m_tests{};
};

/**
* @brief Reads a scenario file.
* @param scenarioPath Scenario JSON path.
* @return The scenario: at least one entity, in the alphabetical order of their names.
* @throws std::runtime_error naming the file, the key and the value it refuses.
*/
ScenarioDefinition LoadScenarioDefinition(std::filesystem::path const& scenarioPath);

/**
* @brief Reads a file of evaluation cases.
* @param bufferPath Evaluation buffer JSON path.
* @return The cases: at least one, in the order of the file.
* @throws std::runtime_error naming the file, the key and the value it refuses.
*/
EvaluationBufferDefinition LoadEvaluationBufferDefinition(std::filesystem::path const& bufferPath);

} /* ppo::config */
