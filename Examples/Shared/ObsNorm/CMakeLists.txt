# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Normalization of physical quantities by their domain, with a soft saturation. Header-only.
add_library(SharedObsNorm INTERFACE)
target_compile_features(SharedObsNorm INTERFACE cxx_std_17)
target_include_directories(SharedObsNorm INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/src")

ppo_add_shared_brick_test(SharedObsNormTests obsnorm_tests.cpp SharedObsNorm)
