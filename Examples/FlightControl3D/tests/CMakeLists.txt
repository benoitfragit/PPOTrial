# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_add_test(FlightControl_core_tests SOURCES core_tests.cpp LIBRARIES Flight::Mission Flight::Observation Flight::Rewards)
ppo_add_test(FlightControl_reward_tests SOURCES reward_tests.cpp LIBRARIES Flight::Mission Flight::Rewards)
ppo_add_test(FlightControl_simulator_tests SOURCES simulator_tests.cpp LIBRARIES Flight::Environment Flight::Rewards)
# task.json (PPOKit) must describe the same observation, actions and rewards as the code.
ppo_add_test(FlightControl_task_layout_tests SOURCES task_layout_tests.cpp
    LIBRARIES Flight::Observation Flight::Rewards PPOKit::Core)
ppokit_generate_task_layout(TARGET FlightControl_task_layout_tests
    TASK "${FLIGHT_PROJECT}/task.json" HEADER flight_task_layout.hpp)
# The environment DLL: who flies, its speed limits, its metrics, and its training state.
ppo_add_test(FlightControl_fleet_tests SOURCES fleet_tests.cpp
    LIBRARIES Flight::Mission Flight::Observation PPOKit::Network
    DEFINITIONS FLIGHT_ENVIRONMENT_LIBRARY="$<TARGET_FILE:flight_environment>"
    DEPENDS flight_environment)
# The Visualiseur end to end: ppokit-run plays the network, FlightView draws its frames; and the
# environment DLL starts its episodes up to the level a curriculum stage sets.
ppo_add_test(FlightControl_visualiser_tests SOURCES visualiser_tests.cpp
    LIBRARIES Flight::Mission nlohmann_json::nlohmann_json PPOKit::View PPOKit::Network
    DEFINITIONS
        FLIGHT_ENVIRONMENT_LIBRARY="$<TARGET_FILE:flight_environment>"
        FLIGHT_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        FLIGHT_VISUALISER_LIBRARY="$<TARGET_FILE:flight_visualiser>"
    DEPENDS ppokit-run ppokit_graph_network flight_environment flight_visualiser)
# The trim tool flies the PC-7 to its action reference (JSBSim's FGTrim cannot trim a turboprop).
ppo_add_command_test(FlightControl_trim_tool
    COMMAND flight_trim --project "${FLIGHT_PROJECT}" --scenario pc7.json
    PASS "aircraft=pc7 method=flight path_deg=-3 [^\n]*converged=true")
# ppokit-run evaluates, plays and resumes the versioned network, and leaves it as it is.
ppo_add_command_test(FlightControl_evaluation_smoke TIMEOUT 600
    COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run>
        -DPROJECT=${PPO_TEST_TREE}/Examples/FlightControl3D/projects/Fleet
        -DWORK=${PPO_TEST_TREE}/work/flight_evaluation_smoke -P ${CMAKE_CURRENT_SOURCE_DIR}/evaluation_smoke.cmake)
