// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/RL/Agents/Bindings/data/network_policy.cpp
 * @brief Opens a policy of a project with the network library of that project.
 */
#include "network_policy.hpp"

#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <stdexcept>
#include <string>

namespace ppo::model {

NetworkPolicy::NetworkPolicy(std::filesystem::path const& project, std::filesystem::path const& checkpoint,
    std::size_t const observationSize, std::size_t const actionSize)
    : observationSize_(observationSize), actionSize_(actionSize)
{
    ppokit::schema::Project const files = ppokit::schema::LoadProject(project);
    ppokit::schema::TaskSchema const task = ppokit::schema::LoadTaskSchema(files.Task());
    std::filesystem::path const library = ppokit::schema::FindLibrary(files, files.networkLibrary,
        ppokit::schema::ReadProgramRegistry(PPO_PROGRAM_REGISTRY));
    if (library.empty())
    {
        throw std::runtime_error("NetworkPolicy: the network library '" + files.networkLibrary + "' of "
            + files.root.string() + " is not there: build it, then cmake --install <build> --component projects");
    }
    auto const opened = ppokit::network::NetworkLibrary::Open(library.string(), {}, &task);
    if (opened->Info().observationSize != observationSize || opened->Info().actionSize != actionSize)
    {
        throw std::runtime_error(files.Task().string() + " declares "
            + std::to_string(opened->Info().observationSize) + " observation and "
            + std::to_string(opened->Info().actionSize) + " action values, the agent "
            + std::to_string(observationSize) + " and " + std::to_string(actionSize));
    }
    policy_ = std::make_unique<ppokit::network::Policy>(opened, files.root, checkpoint);
}

NetworkPolicy::~NetworkPolicy() = default;

ppo::core::Action NetworkPolicy::ChooseAction(ppo::core::Observation const& observation)
{
    if (observation.size() != observationSize_)
    {
        throw std::invalid_argument("NetworkPolicy: observation dimension mismatch");
    }
    ppo::core::Action action(actionSize_);
    policy_->Act(observation.data(), action.data(), true);
    return action;
}

} // namespace ppo::model
