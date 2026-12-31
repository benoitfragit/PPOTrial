// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Evaluation/evaluation_campaign.hpp
 * @brief The cases of an Airspace evaluation, one step at a time: what the evaluator plays
 *        on its thread and what the environment DLLs play for ppokit-run's suites.
 * @details A campaign loads config/evaluation.json of the project and its cases file into its
 * own EnTT world (not the Airspace world's rules: its own resolution of destructions). A case
 * resets every entity to its state in the cases file and re-initializes the agents; a step
 * lets every agent choose, advances the living entities, resolves the destructions and lets
 * every agent observe. A case ends when the evaluated entity is destroyed, when it destroys
 * its primary target, or after the step limit. Its result scores as in the evaluator:
 * 100 x (target destroyed + primary Pk - player destroyed + duration term
 * + 0.25 x secondary targets destroyed), the duration term being
 * (step limit + 1) / (last step index + 1).
 */
#pragma once

#include "entity.hpp"
#include "ppo/runtime/iagent.hpp"
#include "scenarioconfig.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "entt/entt.hpp"

namespace ppo::evaluation {

/** @brief What one step of a case changed for the evaluated entity. */
struct CaseStep final
{
    /** @brief The evaluated entity is destroyed. */
    bool playerDestroyed = false;
    /** @brief The evaluated entity destroyed its primary target. */
    bool targetDestroyed = false;
    /** @brief Probability of kill of the evaluated SNA after the step (0 without one). */
    float primaryPk = 0.F;
    /** @brief Hostile secondary targets the evaluated entity destroyed at this step. */
    float secondaryDestroyed = 0.F;

    /** @brief The case ends at this step. */
    bool Ends() const noexcept { return playerDestroyed || targetDestroyed; }
};

/** @brief The result of one case, accumulated step by step. */
struct CaseResult final
{
    float playerDestroyed = 0.F;
    float targetDestroyed = 0.F;
    /** @brief Largest primary Pk of the case. */
    float primaryPk = 0.F;
    float secondaryDestroyed = 0.F;
    /** @brief (step limit + 1) / (last step index + 1): 1 for a case that reached its limit. */
    float duration = 0.F;
    /** @brief The case reached its step limit. */
    bool timeout = false;

    /** @brief Adds one step. */
    void Add(CaseStep const& step) noexcept;
    /**
     * @brief Closes the case.
     * @param lastStep Index of the step that ended it, or the step limit when none did.
     * @param stepLimit Steps of a case.
     */
    void Finish(int lastStep, int stepLimit) noexcept;
    /** @brief The case's score, the evaluator's campaign score for a single case. */
    float Score() const noexcept;
};

/** @brief Weight of a destroyed secondary target in the score. */
constexpr float SecondaryBonus = 0.25F;

/** @brief Loads an evaluation's scenario and cases, and plays its cases step by step. */
class EvaluationCampaign final
{
public:
    /** @brief Creates the agent of the evaluated entity, instead of the scenario's. */
    using EvaluatedAgentFactory = std::function<std::shared_ptr<ppo::model::IAgent>(ppo::model::BaseEntity&)>;

    /**
     * @brief Loads an evaluation scenario, its cases, its entities and agents.
     * @param scenario The scenario file (config/evaluation.json of a project).
     * @param evaluatedAgent Creates the agent of the evaluated entity (the other entities play their
     *        project's best model).
     * @throws std::runtime_error naming the file, the key and the value it refuses.
     */
    void Load(std::filesystem::path const& scenario, EvaluatedAgentFactory const& evaluatedAgent);

    /** @brief The campaign's world (its context holds sEnvironmentState). */
    entt::registry const& World() const noexcept { return m_world; }
    /** @brief Cases played by a campaign: the scenario's nbTests, at most the cases of the file. */
    int CaseCount() const noexcept { return m_caseCount; }
    /** @brief Steps of a case (nbSteps, at least 1). */
    int StepLimit() const noexcept { return m_stepLimit; }
    /** @brief The evaluated entity, after Load. */
    std::shared_ptr<ppo::model::Entity> const& Evaluated() const noexcept { return p_evaluated; }

    /**
     * @brief Starts a case: entities to their state in the cases file, agents re-initialized.
     * @param index The case, less than CaseCount().
     */
    void ResetCase(std::size_t index);
    /** @brief One step of every agent and entity; what it changed for the evaluated entity. */
    CaseStep Step();

private:
    void ValidateScenario() const;
    void ValidateCases() const;
    void CreateEntities();
    void ResolveTargets();
    void CreateAgents(EvaluatedAgentFactory const& evaluatedAgent);
    void ResolveDestructions();

    entt::registry m_world{};
    std::map<std::string, std::shared_ptr<ppo::model::Entity>> m_entities{};
    std::vector<std::shared_ptr<ppo::model::IAgent>> m_agents{};
    std::shared_ptr<ppo::model::Entity> p_evaluated{nullptr};
    ppo::config::ScenarioDefinition m_scenario{};
    ppo::config::EvaluationBufferDefinition m_cases{};
    std::string m_evaluatedName{};
    entt::entity m_primaryTargetId{entt::null};
    int m_caseCount = 0;
    int m_stepLimit = 1;
};

} // namespace ppo::evaluation
