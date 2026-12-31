// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
* @file Examples/Airspace/RL/Agents/Interception/interception.hpp
* @brief RLSNA: an aircraft that intercepts its assigned target.
*/
#pragma once
#include "baseentity.hpp"
#include "prodagent.hpp"
#include "trainingagent.hpp"

#include <array>
#include <memory>
#include <string_view>
#include <utility>

namespace rl {

/**
* @brief State and action adapter used by interception agents.
*/
struct StatesAndActions
{
    /**
    * @brief Builds the adapter for one ECS entity.
    * @param entity Controlled entity wrapper.
    */
    explicit StatesAndActions(ppo::model::BaseEntity& entity)
    {
        m_entity = entity;
    }

    /**
    * @brief Flattened interception state vector type.
    * @details The trained policies of RLSNA read these values in this order: another layout needs a new training.
    */
    using STATES = std::array<float, 6>;
    /**
    * @brief Interception action vector type, in the order the trained policies write it.
    */
    using ACTIONS = std::array<float, 2>;

    /**
    * @brief Reward channels used by the interception agent.
    */
    enum RewardType
    {
        TargetDestruction = 0,
        TargetInEZ = 1,
        OwnshipDestruction = 2,
        Closing = 3,
        NavPN = 4,
        NavAPN = 5,
        Fuel = 6,
        MissionFailure = 7
    };

    /**
    * @brief Human-readable reward channel names.
    */
    constexpr std::array<std::string_view, 8> const static REWARDS
    {
        "Target destruction",
        "Target in EZ",
        "Ownship destruction",
        "Closing",
        "NavPN",
        "NavAPN",
        "Fuel",
        "MissionFailure"
    };

    /**
    * @brief Applies the chosen action to the controlled entity.
    * @param action Action chosen by the policy.
    */
    void SetNextAction(ACTIONS const& action) noexcept;
    /**
    * @brief Builds the latest observation vector from the world state.
    * @param state Output state buffer.
    */
    void SetNewState(STATES& state) noexcept;

    /**
    * @brief Controlled entity wrapper.
    */
    ppo::model::BaseEntity m_entity{ nullptr };
};

/**
* @brief Training agent used for the interception task.
*/
class SNATrainingAgent :
    public ppo::model::TrainingAgent<StatesAndActions>
{
public:
    /**
    * @brief Base training-agent alias.
    */
    using Base = ppo::model::TrainingAgent<StatesAndActions>;

    /**
    * @brief Creates the interception training agent for one entity.
    * @param entity Controlled entity wrapper.
    */
    explicit SNATrainingAgent(ppo::model::BaseEntity& entity) :
        Base(&(entity.add<StatesAndActions>(entity)))
    {
        m_entity = entity;
    }

private:
    /**
    * @brief Computes the interception reward decomposition for one step.
    * @return True when the episode should stop.
    */
    bool RewardFunction(void) noexcept final;

    /**
    * @brief Controlled entity wrapper.
    */
    ppo::model::BaseEntity m_entity{ nullptr };
};

/**
* @brief The interceptor played by a given policy: ppokit-run's, in the evaluation episodes.
*/
class SNAProdAgent :
    public ppo::model::ProdAgent<StatesAndActions>
{
public:
    /**
    * @brief Base production-agent alias.
    */
    using Base = ppo::model::ProdAgent<StatesAndActions>;

    /**
    * @brief Creates the interception production agent for one entity.
    * @param entity Controlled entity wrapper.
    * @param policy Policy to play.
    */
    SNAProdAgent(ppo::model::BaseEntity& entity, std::unique_ptr<ppo::core::IPolicy> policy) :
        Base(&(entity.add<StatesAndActions>(entity)), std::move(policy))
    {
    }
};

} /* rl */
