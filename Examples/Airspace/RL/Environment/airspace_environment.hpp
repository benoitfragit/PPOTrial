// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Environment/airspace_environment.hpp
 * @brief The Airspace world as an environment for ppokit-run: what RLMission and RLSNA share.
 * @details Training episodes are those of the project's scenario (project.json "settings":
 * config/scenario.json), whose one agent in training mode is driven from outside
 * (training_scenario.hpp: reward, step limit, random initializer drawn from the seed); its
 * learner is in the network DLL.
 *
 * Evaluation episodes (ppokit-run's suites, reset_evaluation) are the evaluator's cases
 * (evaluation_episodes.hpp, config/evaluation.json): the seed of an episode is its case number.
 *
 * The world row (tactical_world.hpp) is the scene of the world the agent plays in, for the
 * Airspace Visualiseur.
 */
#pragma once

#include "evaluation_episodes.hpp"
#include "tactical_world.hpp"
#include "training_scenario.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace ppo::examples::airspace {

/** @brief The episodes ppokit-run plays when it does not train (play). */
enum class PlayedEpisodes
{
    /** @brief Those of the training scenario, which the project must have. */
    Training,
    /** @brief The evaluation cases, in turn; a project without a training scenario only plays and evaluates. */
    EvaluationCases
};

/**
 * @brief The environment of one Airspace agent.
 * @tparam Model The agent's STATES, ACTIONS and REWARDS, the sizes of the project's task.json.
 * @tparam Agent The production agent that plays the evaluation cases.
 * @tparam Played What `play` shows.
 */
template<typename Model, typename Agent, PlayedEpisodes Played>
class AirspaceEnvironment final
{
public:
    static constexpr std::size_t ObservationSize = std::tuple_size<typename Model::STATES>::value;
    static constexpr std::size_t ActionSize = std::tuple_size<typename Model::ACTIONS>::value;
    /** @brief task.json "rewards": the REWARDS of the model. */
    static constexpr std::size_t Channels = Model::REWARDS.size();
    /** @brief One agent, through the team ABI: the reward is the agent's clamped one. */
    static constexpr std::size_t Agents = 1;
    /** @brief task.json "metrics": the results of an evaluation case. */
    static constexpr std::size_t MetricCount = EvaluationMetricCount;

    /**
     * @param project Project folder (project.json names the training scenario).
     * @param seed Seed of the training episodes: the draws of the world's random initializer.
     */
    AirspaceEnvironment(std::filesystem::path const& project, std::uint64_t seed)
        : project_(project), evaluation_(project, ActionSize)
    {
        if (std::optional<std::filesystem::path> const scenario = TrainingScenarioOf(project))
        {
            training_.emplace(*scenario, seed, ObservationSize, ActionSize, Channels);
        }
        else if (Played == PlayedEpisodes::Training)
        {
            RefuseWithoutScenario();
        }
    }

    /** @brief An episode of the training scenario or, played, the next evaluation case. */
    void Reset(float* observations, std::uint8_t* available, float* world)
    {
        if (Played == PlayedEpisodes::EvaluationCases && !(learning_ && training_))
        {
            std::size_t const count = evaluation_.CaseCount();
            StartCase(nextCase_ % count, observations, available, world);
            nextCase_ = (nextCase_ + 1) % count;
            return;
        }
        evaluating_ = false;
        training_->Reset(observations, available, world);
    }

    /** @brief Evaluation case `seed` (the suite's seeds are case numbers). */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t /*episode*/, std::uint32_t /*episodes*/,
        float* observations, std::uint8_t* available, float* world)
    {
        StartCase(seed, observations, available, world);
    }

    void BeginStep(float* observations, std::uint8_t* available, float* world)
    {
        if (evaluating_)
        {
            return; // An evaluation case has no step to begin.
        }
        training_->BeginStep(observations, available, world);
    }

    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available,
        float* world, double* rewards, double* rewardChannels)
    {
        if (evaluating_)
        {
            return EvaluationStep(actions, observations, available, world, rewards, rewardChannels);
        }
        return training_->Step(actions, observations, available, world, rewards, rewardChannels);
    }

    /**
     * @brief Whether ppokit-run trains or plays the next episodes.
     * @throws std::runtime_error when training is asked of a project without a scenario.
     */
    void SetLearning(bool learning)
    {
        if (learning && !training_)
        {
            RefuseWithoutScenario();
        }
        learning_ = learning;
    }

    /** @brief The last evaluation case's metrics, in task.json order. */
    void EpisodeMetrics(double* metrics) const { evaluation_.Metrics(metrics); }

    void SetWeights(double const* weights)
    {
        if (training_)
        {
            training_->SetWeights(weights);
        }
    }

    void Weights(double* weights) const
    {
        if (training_)
        {
            training_->Weights(weights);
            return;
        }
        std::fill(weights, weights + Channels, 0.0);
    }

private:
    [[noreturn]] void RefuseWithoutScenario() const
    {
        throw std::runtime_error(project_.string() + ": project.json names no training scenario (\"settings\")");
    }

    void StartCase(std::size_t index, float* observations, std::uint8_t* available, float* world)
    {
        evaluating_ = true;
        evaluation_.Start(index, observations);
        evaluation_.WriteWorld(world);
        available[0] = 1;
    }

    /** @brief A step of an evaluation case: no reward, the case's end. */
    ppokit::runtime::StepEnd EvaluationStep(float const* actions, float* observations, std::uint8_t* available,
        float* world, double* rewards, double* rewardChannels)
    {
        rewards[0] = 0.0;
        std::fill(rewardChannels, rewardChannels + Channels, 0.0);
        available[0] = 1;
        ppokit::runtime::StepEnd const end = evaluation_.Step(actions, observations);
        evaluation_.WriteWorld(world);
        return end;
    }

    std::filesystem::path project_;
    std::optional<TrainingScenario> training_;
    EvaluationEpisodes<Agent> evaluation_;
    /** @brief The evaluation case the next played episode shows. */
    std::size_t nextCase_ = 0;
    /** @brief ppokit-run trains (set_learning 1, the ABI's default) or plays. */
    bool learning_ = true;
    /** @brief The current episode is an evaluation case. */
    bool evaluating_ = false;
};

} // namespace ppo::examples::airspace
