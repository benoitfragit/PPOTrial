# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
include(FetchContent)

# JSBSim 1.3.3, immutable release commit and native T-6 and PC-7 data.
set(BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
set(BUILD_JULIA_PACKAGE OFF CACHE BOOL "" FORCE)
set(BUILD_MATLAB_SFUNCTION OFF CACHE BOOL "" FORCE)
set(BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(jsbsim
    GIT_REPOSITORY https://github.com/JSBSim-Team/jsbsim.git
    GIT_TAG 66f7fafc07fe13e7ede9db20873030fed2881713
    GIT_SUBMODULES "")
FetchContent_MakeAvailable(jsbsim)

set(PPO_JSBSIM_DATA_ROOT "${CMAKE_BINARY_DIR}/resources/FlightControl3D/jsbsim")
file(MAKE_DIRECTORY "${PPO_JSBSIM_DATA_ROOT}/aircraft" "${PPO_JSBSIM_DATA_ROOT}/engine" "${PPO_JSBSIM_DATA_ROOT}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/t6texan2" "${jsbsim_SOURCE_DIR}/aircraft/pc7"
    DESTINATION "${PPO_JSBSIM_DATA_ROOT}/aircraft")
file(COPY "${jsbsim_SOURCE_DIR}/engine/PT6A-68.xml" "${jsbsim_SOURCE_DIR}/engine/direct.xml"
    DESTINATION "${PPO_JSBSIM_DATA_ROOT}/engine")
file(COPY "${jsbsim_SOURCE_DIR}/systems/GNCUtilities.xml" DESTINATION "${PPO_JSBSIM_DATA_ROOT}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/COPYING" DESTINATION "${PPO_JSBSIM_DATA_ROOT}")

add_library(FlightControlCore STATIC Simulation/flight_config.cpp Simulation/runway_geometry.cpp Simulation/flight_spawn.cpp
    Simulation/flight_guidance.cpp Simulation/flight_landing.cpp RL/Rewards/flight_reward.cpp RL/Observation/flight_observation.cpp
    RL/Environment/flight_mission.cpp RL/Rewards/flight_reward_tuning.cpp)
target_compile_features(FlightControlCore PUBLIC cxx_std_17)
target_include_directories(FlightControlCore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Environment" "${CMAKE_CURRENT_SOURCE_DIR}/RL/Observation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Rewards")
target_link_libraries(FlightControlCore PUBLIC nlohmann_json::nlohmann_json)

add_library(FlightControlSimulator STATIC Simulation/jsbsim_aircraft.cpp RL/Environment/flight_environment.cpp
    Simulation/flight_trim.cpp)
target_compile_definitions(FlightControlSimulator PRIVATE PPO_JSBSIM_DATA_ROOT="${PPO_JSBSIM_DATA_ROOT}")
target_link_libraries(FlightControlSimulator PUBLIC FlightControlCore PRIVATE libJSBSim)

# JSBSim trim of the nominal approach: the action reference of a new aircraft's scenario.
add_executable(flight_trim Tools/flight_trim_tool.cpp)
target_link_libraries(flight_trim PRIVATE FlightControlSimulator)

# The example provides the simulation; ppokit_graph_network reads the project topology.
add_library(flight_environment SHARED RL/Environment/flight_environment_library.cpp)
target_link_libraries(flight_environment PRIVATE FlightControlSimulator PPOKit::Schema)
set_target_properties(flight_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
ppokit_bind_task_contract(TARGET flight_environment TASK task.json)
ppokit_register_program(flight_environment)
# The FlightControl3D Visualiseur: an observer block of network.json and a 3D view for ppokit-viewer.
add_library(flight_visualiser MODULE RL/Visualiser/flight_visualiser.cpp)
# It decodes the world row with the example's own types and geometry (FlightControlCore).
target_link_libraries(flight_visualiser PRIVATE FlightControlCore PPOKit::Core PPOKit::ComponentSdk PPOKit::Live PPOLayout)
set_target_properties(flight_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
ppokit_register_program(flight_visualiser)
ppo_install_project(PROJECT projects/T6 TARGETS flight_environment flight_visualiser)
ppo_install_project(PROJECT projects/PC7 TARGETS flight_environment flight_visualiser)
if (TARGET PPOKitPublishedModelsTests)
    add_dependencies(PPOKitPublishedModelsTests flight_environment flight_visualiser)
    add_test(NAME PPOKitPublishedModels_T6 COMMAND PPOKitPublishedModelsTests
        "${CMAKE_CURRENT_SOURCE_DIR}/projects/T6" "${CMAKE_CURRENT_BINARY_DIR}/published_models_T6" resume)
    # PC7 has a published historical actor but no committed resumable LATEST.
    add_test(NAME PPOKitPublishedModels_PC7 COMMAND PPOKitPublishedModelsTests
        "${CMAKE_CURRENT_SOURCE_DIR}/projects/PC7" "${CMAKE_CURRENT_BINARY_DIR}/published_models_PC7" scratch)
    ppo_requires_installed_projects(PPOKitPublishedModels_T6 PPOKitPublishedModels_PC7)
endif()

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    enable_testing()
    foreach(test_name IN ITEMS core reward simulator)
        add_executable(FlightControl_${test_name}_tests tests/${test_name}_tests.cpp)
        target_link_libraries(FlightControl_${test_name}_tests PRIVATE FlightControlSimulator)
        set(test_scenario "${CMAKE_CURRENT_SOURCE_DIR}/projects/T6/config/scenario.json")
        target_compile_definitions(FlightControl_${test_name}_tests PRIVATE
            PPO_FLIGHT_CONFIG="${test_scenario}"
            PPO_FLIGHT_PC7_CONFIG="${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/PC7/config/scenario.json")
        add_test(NAME FlightControl_${test_name}_tests COMMAND FlightControl_${test_name}_tests)
    endforeach()
    # The trim tool flies the PC-7 to its action reference (JSBSim's FGTrim cannot trim a turboprop).
    add_test(NAME FlightControl_trim_tool COMMAND flight_trim --config
        "${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/PC7/config/scenario.json")
    set_tests_properties(FlightControl_trim_tool PROPERTIES PASS_REGULAR_EXPRESSION
        "aircraft=pc7 method=flight path_deg=-3 [^\n]*converged=true")
    # task.json (PPOKit) must describe the same observation, actions and rewards as the code.
    add_executable(FlightControl_task_layout_tests tests/task_layout_tests.cpp)
    target_link_libraries(FlightControl_task_layout_tests PRIVATE FlightControlCore PPOKit::Core)
    ppokit_generate_task_layout(TARGET FlightControl_task_layout_tests TASK task.json HEADER flight_task_layout.hpp)
    add_test(NAME FlightControl_task_layout_tests COMMAND FlightControl_task_layout_tests)
    # ppokit-run evaluates projects/T6 as the BEST record of the same checkpoint; the PC-7
    # project refuses the T-6 policy.
    add_test(NAME FlightControl_t6_evaluation_smoke
        COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run>
            -DPROJECT=${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/T6
            -DPC7=${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/PC7
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/t6_evaluation_smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/t6_evaluation_smoke.cmake)
    set_tests_properties(FlightControl_t6_evaluation_smoke PROPERTIES TIMEOUT 600)
    ppo_requires_installed_projects(FlightControl_t6_evaluation_smoke)
    # The Visualiseur end to end: ppokit-run plays T6, FlightView draws its frames; and the
    # environment DLL starts its episodes up to the level a curriculum stage sets.
    add_executable(FlightControl_visualiser_tests tests/visualiser_tests.cpp)
    target_link_libraries(FlightControl_visualiser_tests PRIVATE FlightControlCore PPOKit::View PPOKit::Network
        nlohmann_json::nlohmann_json)
    add_dependencies(FlightControl_visualiser_tests ppokit-run flight_environment ppokit_graph_network flight_visualiser)
    target_compile_definitions(FlightControl_visualiser_tests PRIVATE
        PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        PPO_FLIGHT_T6_PROJECT="${CMAKE_SOURCE_DIR}/Examples/FlightControl3D/projects/T6"
        FLIGHT_ENVIRONMENT_LIBRARY="$<TARGET_FILE:flight_environment>"
        FLIGHT_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        FLIGHT_VISUALISER_LIBRARY="$<TARGET_FILE:flight_visualiser>")
    add_test(NAME FlightControl_visualiser_tests COMMAND FlightControl_visualiser_tests)
endif()
