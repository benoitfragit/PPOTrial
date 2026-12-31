// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/RL/include/ppo/core/policy.hpp
 * @brief What chooses the actions of an agent of the ECS world.
 */
#pragma once

#include <vector>

namespace ppo::core {

using Observation = std::vector<float>;
using Action = std::vector<float>;

/**
 * @brief A policy: the action for an observation.
 */
class IPolicy {
public:
    virtual ~IPolicy() = default;
    /**
     * @brief The action for `observation`.
     * @param observation The agent's observation.
     * @return The action.
     */
    virtual Action ChooseAction(Observation const& observation) = 0;
};

} // namespace ppo::core
