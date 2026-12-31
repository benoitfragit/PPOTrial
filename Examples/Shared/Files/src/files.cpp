// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Files/src/files.cpp
 * @brief Asks the system which file this code was loaded from, and searches from there upwards.
 */
#include "files.hpp"

#include <stdexcept>
#include <string>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ppo::shared::files {
namespace {

/**
 * @brief The library or the program this code was loaded from.
 * @details Each library links its own copy of this file: the address of this function belongs to it.
 */
std::filesystem::path LoadedFile()
{
#if defined(_WIN32)
    HMODULE module = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&LoadedFile), &module);
    // A path may be longer than MAX_PATH: a full buffer means that it was cut.
    std::wstring name(MAX_PATH, L'\0');
    DWORD length = GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size()));
    while (length == name.size())
    {
        name.resize(2 * name.size());
        length = GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size()));
    }
    name.resize(length);
    return name;
#else
    Dl_info loaded{};
    dladdr(reinterpret_cast<void const*>(&LoadedFile), &loaded);
    std::filesystem::path const file = loaded.dli_fname;
    // A program started by its bare name (found in PATH) is known by that name only.
    return file.has_parent_path() ? file : std::filesystem::read_symlink("/proc/self/exe");
#endif
}

} // namespace

std::filesystem::path FindAbove(std::filesystem::path const& relative)
{
    std::filesystem::path const start = std::filesystem::absolute(LoadedFile()).lexically_normal().parent_path();
    for (std::filesystem::path folder = start;; folder = folder.parent_path())
    {
        if (std::filesystem::exists(folder / relative))
        {
            return folder / relative;
        }
        if (folder == folder.parent_path())
        {
            throw std::runtime_error("\"" + relative.generic_string() + "\" is neither in " + start.string()
                + " nor above it: a project works in the folder where cmake --install put it");
        }
    }
}

} // namespace ppo::shared::files
