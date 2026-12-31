// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World2D/src/platform_file.hpp
 * @brief Reads the description of a platform: Examples/Shared/settings/Platforms/<kind>/<name>.json.
 */
#pragma once

#include "settings_object.hpp"

#include <filesystem>
#include <string>

namespace ppo::model {

/**
 * @brief The "parameters" of a platform file.
 * @param kind Folder of the platform: "Mobile" or "RestrictedZone".
 * @param name Platform name of the scenario, the file name without extension.
 * @throws std::runtime_error naming the file, when it is missing or not a platform of format version 2.
 */
inline ppo::serialization::SettingsObject ReadPlatform(std::string const& kind, std::string const& name)
{
    auto const file = std::filesystem::path{ PPO_SHARED_SETTINGS } / "Platforms" / kind / (name + ".json");
    return ppo::serialization::SettingsObject::Open(file).Object("parameters");
}

} // namespace ppo::model
