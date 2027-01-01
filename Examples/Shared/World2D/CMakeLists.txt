# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The mobiles and the restricted zones of the 2D examples, with their motion, control and lidar.
# Airspace and BlueDefense depend on this library, never the other way round.
add_library(SharedWorld2D STATIC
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
add_library(Shared::World2D ALIAS SharedWorld2D)
target_include_directories(SharedWorld2D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(SharedWorld2D PUBLIC Framework::Entities Framework::Settings Shared::Files)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
