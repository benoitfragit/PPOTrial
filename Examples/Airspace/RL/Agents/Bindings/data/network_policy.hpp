// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Agents/Bindings/data/network_policy.hpp
 * @brief A trained policy of a PPOKit project, played by an agent of the ECS world.
 */
#pragma once

#include "ppo/core/environment.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>

namespace ppokit::network {
class Policy;
}

namespace ppo::model {

/**
 * @brief Deterministic production policy: Gaussian means, Bernoulli logit > 0.
 * @details A client of the project's network library (ppokit_graph_network), the one ppokit-run
 *          trains and plays the project with. The project folder must hold its installed DLLs
 *          (cmake --install <build> --component projects): the library, and the Visualiseur that
 *          network.json names, which PPOStudio opens with the networks.
 *          The networks of RLMission and RLSNA have no memory: nothing to reset between episodes.
 */
class NetworkPolicy final : public ppo::core::IPolicy
{
public:
    /**
     * @param project Folder of the PPOKit project (project.json, task.json, network.json).
     * @param checkpoint policy.ppokit (or a training checkpoint) of this project.
     * @param observationSize Observation values the agent writes.
     * @param actionSize Action values the agent reads.
     * @throw std::runtime_error when the network library is not found, when the project does
     *        not have these sizes, or when the checkpoint belongs to another task or network.
     */
    NetworkPolicy(std::filesystem::path const& project, std::filesystem::path const& checkpoint,
        std::size_t observationSize, std::size_t actionSize);
    ~NetworkPolicy() override;
    NetworkPolicy(NetworkPolicy const&) = delete;
    NetworkPolicy& operator=(NetworkPolicy const&) = delete;

    /** @throw std::invalid_argument when the observation does not have the size of the project. */
    ppo::core::Action ChooseAction(ppo::core::Observation const& observation) override;

private:
    std::unique_ptr<ppokit::network::Policy> policy_;
    std::size_t observationSize_;
    std::size_t actionSize_;
};

} // namespace ppo::model
