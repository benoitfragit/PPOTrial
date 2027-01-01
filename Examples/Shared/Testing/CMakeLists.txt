# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The helpers of the tests (check.hpp, end_to_end.hpp, recording_canvas.hpp), and where the tests find
# ppokit-run, the settings and the installed projects.
add_library(SharedTesting INTERFACE)
add_library(Shared::Testing ALIAS SharedTesting)
target_include_directories(SharedTesting INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(SharedTesting INTERFACE nlohmann_json::nlohmann_json)
target_compile_definitions(SharedTesting INTERFACE
    PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
    PPO_SHARED_SETTINGS="${PPO_TEST_TREE}/Examples/Shared/settings"
    PPO_AIRSPACE_PROJECTS="${PPO_TEST_TREE}/Examples/Airspace/projects"
    PPO_BLUEDEFENSE_PROJECT="${PPO_TEST_TREE}/Examples/BlueDefense/projects/BluePatrol"
    PPO_FLIGHT_T6_PROJECT="${PPO_TEST_TREE}/Examples/FlightControl3D/projects/T6"
    PPO_FLIGHT_PC7_PROJECT="${PPO_TEST_TREE}/Examples/FlightControl3D/projects/PC7")
