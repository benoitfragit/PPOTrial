# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Normalization of physical quantities by their domain, with a soft saturation. Header-only.
add_library(SharedObsNorm INTERFACE)
target_include_directories(SharedObsNorm INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")

ppo_add_test(SharedObsNormTests tests/obsnorm_tests.cpp SharedObsNorm)
