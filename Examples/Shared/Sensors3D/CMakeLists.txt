# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# A 3D lidar over a World3D scene. Depends on World3D only.
add_library(SharedSensors3D STATIC src/lidar3d.hpp src/lidar3d.cpp)
target_include_directories(SharedSensors3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedSensors3D PUBLIC SharedWorld3D)

ppo_add_test(SharedLidar3DTests tests/lidar3d_tests.cpp SharedSensors3D)
