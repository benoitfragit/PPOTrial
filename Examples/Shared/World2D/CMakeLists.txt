# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The mobiles and the restricted zones of the 2D examples, with their motion, control and lidar.
# Airspace and BlueDefense depend on this library, never the other way round.
add_library(SharedWorld STATIC
    data/flightmodelsystem.hpp
    data/mobile.hpp
    data/objective.hpp
    data/restrictedzone.hpp
    data/restrictedzonegeometry.hpp
    data/restrictedzonelidar.hpp
    data/shared_settings.hpp
    data/sharedworldcomponents.hpp
    data/snacontrolsystem.hpp
    data/snasystem.hpp
    src/flightmodelsystem.cpp
    src/mobile.cpp
    src/platform_file.hpp
    src/restrictedzone.cpp
    src/restrictedzonegeometry.cpp
    src/restrictedzonelidar.cpp
    src/snacontrolsystem.cpp
    src/snasystem.cpp)
target_include_directories(SharedWorld PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(SharedWorld PUBLIC GenericEnv SharedFiles)

ppo_add_test(SharedWorldLidarTests tests/restrictedzone_lidar_tests.cpp SharedWorld)
