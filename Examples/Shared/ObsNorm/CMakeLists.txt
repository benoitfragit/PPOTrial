# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Normalization of physical quantities by their domain, with a soft saturation. Header-only.
add_library(SharedObsNorm INTERFACE)
add_library(Shared::ObsNorm ALIAS SharedObsNorm)
target_include_directories(SharedObsNorm INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
