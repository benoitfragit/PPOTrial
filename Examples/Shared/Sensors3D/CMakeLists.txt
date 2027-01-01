# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# A 3D lidar over a World3D scene. Depends on World3D only.
add_library(SharedSensors3D STATIC
    src/lidar3d.hpp
    src/lidar3d.cpp)
add_library(Shared::Sensors3D ALIAS SharedSensors3D)
target_include_directories(SharedSensors3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedSensors3D PUBLIC Shared::World3D)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
