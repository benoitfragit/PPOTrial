// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/World2D/data/shared_settings.hpp
 * @brief Where the settings that RLMission, RLSNA and BluePatrol share are.
 */
#pragma once

#include "files.hpp"

#include <filesystem>

namespace ppo::model {

/** @brief The folder of Environment.json and Platforms/, in the repository or in the installation of the project. */
inline std::filesystem::path SharedSettings()
{
    return ppo::shared::files::FindAbove("Examples/Shared/settings");
}

} // namespace ppo::model
