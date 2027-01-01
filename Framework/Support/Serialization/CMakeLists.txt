# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The strict reader of the settings files, and the settings of a training.
add_library(FrameworkSettings STATIC
    data/settings_object.hpp
    data/training_settings.hpp
    src/training_settings.cpp)
add_library(Framework::Settings ALIAS FrameworkSettings)
target_include_directories(FrameworkSettings PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(FrameworkSettings PUBLIC nlohmann_json::nlohmann_json)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
