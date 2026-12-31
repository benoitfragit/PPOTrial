# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
add_library(FlightControlCore STATIC Simulation/flight_config.cpp Simulation/runway_geometry.cpp Simulation/flight_spawn.cpp
    Simulation/flight_guidance.cpp Simulation/flight_landing.cpp RL/Rewards/flight_reward.cpp RL/Observation/flight_observation.cpp
    RL/Environment/flight_mission.cpp)
target_include_directories(FlightControlCore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Environment" "${CMAKE_CURRENT_SOURCE_DIR}/RL/Observation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Rewards")
target_link_libraries(FlightControlCore PUBLIC nlohmann_json::nlohmann_json)

add_library(FlightControlSimulator STATIC Simulation/jsbsim_aircraft.cpp RL/Environment/flight_environment.cpp
    Simulation/flight_trim.cpp)
target_compile_definitions(FlightControlSimulator PRIVATE PPO_JSBSIM_DATA_ROOT="${PPO_JSBSIM_DATA_ROOT}")
target_link_libraries(FlightControlSimulator PUBLIC FlightControlCore PRIVATE SharedFiles libJSBSim)

# JSBSim trim of the nominal approach: the action reference of a new aircraft's scenario.
add_executable(flight_trim Tools/flight_trim_tool.cpp)
target_link_libraries(flight_trim PRIVATE FlightControlSimulator)

# The example provides the simulation; ppokit_graph_network reads the project topology.
ppo_add_environment(flight_environment TASK projects/T6/task.json
    SOURCES RL/Environment/flight_environment_library.cpp LIBRARIES FlightControlSimulator PPOKit::Schema)
# The FlightControl3D Visualiseur: an observer block of network.json and a 3D view for ppokit-viewer.
# It decodes the world row with the example's own types and geometry (FlightControlCore).
ppo_add_visualiser(flight_visualiser SOURCES RL/Visualiser/flight_visualiser.cpp
    LIBRARIES FlightControlCore PPOKit::Core)
ppo_install_project(PROJECT projects/T6 TARGETS flight_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
ppo_install_project(PROJECT projects/PC7 TARGETS flight_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
ppo_test_published_models(projects/T6 resume flight_environment flight_visualiser)
# PC7 has a published historical actor but no committed resumable LATEST.
ppo_test_published_models(projects/PC7 scratch flight_environment flight_visualiser)

if (PPO_BUILD_CORE_TESTS)
    ppo_add_test(FlightControl_core_tests tests/core_tests.cpp FlightControlCore)
    ppo_add_test(FlightControl_reward_tests tests/reward_tests.cpp FlightControlCore)
    ppo_add_test(FlightControl_simulator_tests tests/simulator_tests.cpp FlightControlSimulator)
    # task.json (PPOKit) must describe the same observation, actions and rewards as the code.
    ppo_add_test(FlightControl_task_layout_tests tests/task_layout_tests.cpp FlightControlCore PPOKit::Core)
    ppokit_generate_task_layout(TARGET FlightControl_task_layout_tests TASK projects/T6/task.json HEADER flight_task_layout.hpp)
    # The Visualiseur end to end: ppokit-run plays T6, FlightView draws its frames; and the
    # environment DLL starts its episodes up to the level a curriculum stage sets.
    ppo_add_test(FlightControl_visualiser_tests tests/visualiser_tests.cpp
        FlightControlCore PPOKit::View PPOKit::Network)
    add_dependencies(FlightControl_visualiser_tests ppokit-run flight_environment ppokit_graph_network flight_visualiser)
    target_compile_definitions(FlightControl_visualiser_tests PRIVATE
        FLIGHT_ENVIRONMENT_LIBRARY="$<TARGET_FILE:flight_environment>"
        FLIGHT_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        FLIGHT_VISUALISER_LIBRARY="$<TARGET_FILE:flight_visualiser>")
    # The trim tool flies the PC-7 to its action reference (JSBSim's FGTrim cannot trim a turboprop).
    add_test(NAME FlightControl_trim_tool
        COMMAND flight_trim --config "${CMAKE_CURRENT_SOURCE_DIR}/projects/PC7/config/scenario.json")
    set_tests_properties(FlightControl_trim_tool PROPERTIES PASS_REGULAR_EXPRESSION
        "aircraft=pc7 method=flight path_deg=-3 [^\n]*converged=true")
    # ppokit-run evaluates projects/T6 as the BEST record of the same checkpoint; the PC-7
    # project refuses the T-6 policy.
    add_test(NAME FlightControl_t6_evaluation_smoke
        COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run>
            -DPROJECT=${PPO_TEST_TREE}/Examples/FlightControl3D/projects/T6
            -DPC7=${PPO_TEST_TREE}/Examples/FlightControl3D/projects/PC7 -DWORK=${PPO_TEST_TREE}/work/t6_evaluation_smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/t6_evaluation_smoke.cmake)
    set_tests_properties(FlightControl_t6_evaluation_smoke PROPERTIES TIMEOUT 600)
    ppo_requires_installed_projects(FlightControl_t6_evaluation_smoke)
endif()
