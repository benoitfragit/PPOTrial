// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Airspace/Agents/Bindings/data/network_policy.cpp
 * @brief Finds the network library of a project and opens one of its policies.
 */
#include "network_policy.hpp"

#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ppo::model {
namespace {

/** @brief Folder of the program or DLL this code is linked into; empty when unknown. */
std::filesystem::path ModuleFolder()
{
#ifdef _WIN32
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&ModuleFolder), &module))
    {
        return {};
    }
    std::wstring name(32768, L'\0');
    name.resize(GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size())));
    return std::filesystem::path(name).parent_path();
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&ModuleFolder), &info) == 0 || info.dli_fname == nullptr)
    {
        return {};
    }
    return std::filesystem::path(info.dli_fname).parent_path();
#endif
}

/**
 * @brief The network library of a project; empty when it is not built.
 * @details An installed environment DLL has its network library beside it. It comes first: a
 *          BlueDefense runtime carries that folder only, not the DLLs of the RLMission project.
 */
std::filesystem::path FindNetworkLibrary(ppokit::schema::Project const& project)
{
    std::filesystem::path const folder = ModuleFolder();
    for (char const* extension : {".dll", ".so", ".dylib"})
    {
        std::filesystem::path const beside = folder / (project.networkLibrary + extension);
        std::error_code error;
        if (!folder.empty() && std::filesystem::is_regular_file(beside, error))
        {
            return std::filesystem::absolute(beside);
        }
    }
    return ppokit::schema::FindLibrary(project, project.networkLibrary,
        ppokit::schema::ReadProgramRegistry(PPO_PROGRAM_REGISTRY));
}

} // namespace

NetworkPolicy::NetworkPolicy(std::filesystem::path const& project, std::filesystem::path const& checkpoint,
    std::size_t const observationSize, std::size_t const actionSize)
    : observationSize_(observationSize), actionSize_(actionSize)
{
    ppokit::schema::Project const files = ppokit::schema::LoadProject(project);
    ppokit::schema::TaskSchema const task = ppokit::schema::LoadTaskSchema(files.Task());
    std::filesystem::path const library = FindNetworkLibrary(files);
    if (library.empty())
    {
        throw std::runtime_error("NetworkPolicy: the network library '" + files.networkLibrary + "' of "
            + files.root.string() + " is not built");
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
