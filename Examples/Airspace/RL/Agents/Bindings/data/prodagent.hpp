// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Agents/Bindings/data/prodagent.hpp
 * @brief Production agent: a fixed policy drives a domain model.
 */
#pragma once

#include "ppo/core/policy.hpp"
#include "ppo/runtime/iagent.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>

namespace ppo::model {

/**
 * @brief Runs a production policy on a domain model (states in, actions out), without training.
 * @tparam Model Domain model with STATES, ACTIONS, SetNewState and SetNextAction.
 * @details The policy comes from the derived agent (a converted legacy policy or a PPOKit
 *          graph); without one, the agent stays idle, as when its model file is missing.
 */
template<typename Model>
class ProdAgent : public IAgent
{
public:
    using StateVector = typename Model::STATES;
    using ActionVector = typename Model::ACTIONS;

    /**
     * @param model Domain model, owned by its entity.
     * @param policy Production policy, or null to stay idle.
     */
    ProdAgent(Model* const model, std::unique_ptr<ppo::core::IPolicy> policy)
        : p_model{model}, p_policy{std::move(policy)}
    {
    }

    void Init(void) override
    {
        if (p_model != nullptr)
            p_model->SetNewState(m_stateVector);
    }

    void ChooseAction(void) override
    {
        if (p_model == nullptr || p_policy == nullptr)
            return;

        ppo::core::Observation const observation(m_stateVector.begin(), m_stateVector.end());
        ppo::core::Action const action = p_policy->ChooseAction(observation);
        if (action.size() != m_actionVector.size())
            throw std::invalid_argument("the policy's action does not have the size of the agent's");
        std::copy(action.begin(), action.end(), m_actionVector.begin());
        p_model->SetNextAction(m_actionVector);
    }

    /** @brief The observation the next action is chosen on (after Init or SetNewState). */
    StateVector const& State(void) const noexcept { return m_stateVector; }

    bool SetNewState(void) override
    {
        if (p_model != nullptr)
            p_model->SetNewState(m_stateVector);
        return false;
    }

private:
    Model* p_model{nullptr};
    StateVector m_stateVector{};
    ActionVector m_actionVector{};
    std::unique_ptr<ppo::core::IPolicy> p_policy{nullptr};
};

} // namespace ppo::model
