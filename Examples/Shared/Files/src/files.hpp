// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Files/src/files.hpp
 * @brief Where the examples find the files that are not in the folder of their project.
 * @details The shared settings of the 2D worlds, the project of their red aircraft and the data of
 * JSBSim are looked for around the library itself: a project of install/release reads the files of
 * install/release, wherever that folder is, and a program of build/release those of the repository.
 * No path is fixed when the library is compiled.
 */
#pragma once

#include <filesystem>

namespace ppo::shared::files {

/**
 * @brief The nearest file or folder `relative`, looked for beside the library (or the program) that
 *        holds this code, then in each folder above it.
 * @param relative Path from one of those folders, e.g. "Examples/Shared/settings".
 * @return Its absolute path.
 * @throws std::runtime_error naming `relative` and the first folder searched, when none has it.
 */
std::filesystem::path FindAbove(std::filesystem::path const& relative);

} // namespace ppo::shared::files
