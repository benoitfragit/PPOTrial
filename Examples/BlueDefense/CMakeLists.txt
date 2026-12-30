# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
add_subdirectory(RL Defenders)

add_library(PPOBlueDefenseSpawn STATIC
    Simulation/spawn.hpp
    Simulation/spawn.cpp
    Simulation/spawn_config.hpp
    Simulation/spawn_config.cpp)
target_compile_features(PPOBlueDefenseSpawn PUBLIC cxx_std_17)
target_include_directories(PPOBlueDefenseSpawn PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation")
target_include_directories(PPOBlueDefenseSpawn PRIVATE
    "${CMAKE_SOURCE_DIR}/Examples/Shared/World2D/data")
target_link_libraries(PPOBlueDefenseSpawn PUBLIC nlohmann_json::nlohmann_json)

add_library(PPOBlueDefenseExample STATIC
    RL/Environment/bluedefenseexample.hpp
    RL/Environment/bluedefenseexample.cpp
    Simulation/initializer.hpp
    Simulation/initializer.cpp
    Simulation/bluedefenserules.hpp
    Simulation/bluedefenserules.cpp)
target_compile_features(PPOBlueDefenseExample PUBLIC cxx_std_17)
target_include_directories(PPOBlueDefenseExample PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Environment")
target_link_libraries(PPOBlueDefenseExample PUBLIC
    PPOAirspaceExample PPOBlueDefenseSpawn
    BlueDefenseDefenderBackend BlueDefensePatrolRuntime
    PRIVATE PPOKit::Schema)

# BluePatrol environment for the common graph network in ppokit-run.
add_library(blue_environment SHARED RL/Environment/blue_environment.cpp)
target_link_libraries(blue_environment PRIVATE PPOBlueDefenseExample PPOKit::Core PPOKit::Schema)
set_target_properties(blue_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_bind_task_contract(TARGET blue_environment TASK projects/BluePatrol/task.json)
ppokit_register_program(blue_environment)
# The BlueDefense Visualiseur: an observer block of network.json and a 2D view for ppokit-viewer.
add_library(blue_visualiser MODULE RL/Visualiser/blue_visualiser.cpp)
target_link_libraries(blue_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(blue_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
ppokit_register_program(blue_visualiser)
ppo_install_project(PROJECT projects/BluePatrol TARGETS blue_environment blue_visualiser)

if (TARGET PPOKitPublishedModelsTests)
    add_dependencies(PPOKitPublishedModelsTests blue_environment blue_visualiser ppokit_graph_network)
    add_test(NAME PPOKitPublishedModels_BluePatrol COMMAND PPOKitPublishedModelsTests
        "${CMAKE_CURRENT_SOURCE_DIR}/projects/BluePatrol" "${CMAKE_CURRENT_BINARY_DIR}/published_models_BluePatrol" resume)
    ppo_requires_installed_projects(PPOKitPublishedModels_BluePatrol)
endif()

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    add_executable(BlueDefenseGeneralizedLeaderRuntimeTests
        tests/generalized_leader_runtime_tests.cpp)
    target_compile_features(BlueDefenseGeneralizedLeaderRuntimeTests PRIVATE cxx_std_17)
    target_include_directories(BlueDefenseGeneralizedLeaderRuntimeTests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Simulation")
    target_link_libraries(BlueDefenseGeneralizedLeaderRuntimeTests PRIVATE
        BlueDefensePatrolRuntime)
    add_test(NAME BlueDefenseGeneralizedLeaderRuntimeTests
        COMMAND BlueDefenseGeneralizedLeaderRuntimeTests)

    # The DLL's world steps with the time step and limits of Environment.json.
    add_executable(BlueDefenseWorldSettingsTests tests/world_settings_tests.cpp)
    target_compile_features(BlueDefenseWorldSettingsTests PRIVATE cxx_std_17)
    target_link_libraries(BlueDefenseWorldSettingsTests PRIVATE PPOBlueDefenseExample GenericEnv PPOLayout
        nlohmann_json::nlohmann_json)
    add_test(NAME BlueDefenseWorldSettingsTests COMMAND BlueDefenseWorldSettingsTests)
    # Its Reds play the policy of RLMission.
    ppo_requires_installed_projects(BlueDefenseWorldSettingsTests)

    # The Visualiseur end to end: BluePatrol play and training send frames to BlueView.
    add_executable(BlueDefenseVisualiserTests tests/visualiser_tests.cpp)
    target_compile_features(BlueDefenseVisualiserTests PRIVATE cxx_std_17)
    target_link_libraries(BlueDefenseVisualiserTests PRIVATE PPOKit::View PPOLayout nlohmann_json::nlohmann_json)
    add_dependencies(BlueDefenseVisualiserTests ppokit-run blue_environment blue_visualiser ppokit_graph_network)
    target_compile_definitions(BlueDefenseVisualiserTests PRIVATE
        PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        BLUE_ENVIRONMENT_LIBRARY="$<TARGET_FILE:blue_environment>"
        BLUE_GRAPH_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        BLUE_VISUALISER_LIBRARY="$<TARGET_FILE:blue_visualiser>")
    add_test(NAME BlueDefenseVisualiserTests COMMAND BlueDefenseVisualiserTests)
    # Its Reds play the network of RLMission, in the runtime/ of that project.
    ppo_requires_installed_projects(BlueDefenseVisualiserTests)

    add_executable(BlueDefenseSpawnTests tests/spawn_tests.cpp)
    target_compile_features(BlueDefenseSpawnTests PRIVATE cxx_std_17)
    target_include_directories(BlueDefenseSpawnTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Simulation")
    target_link_libraries(BlueDefenseSpawnTests PRIVATE
        PPOBlueDefenseSpawn BlueDefenseDefenderBackend)
    add_test(NAME BlueDefenseSpawnTests COMMAND BlueDefenseSpawnTests)

    add_executable(BlueDefenseCollisionRulesTests tests/collision_rules_tests.cpp)
    target_compile_features(BlueDefenseCollisionRulesTests PRIVATE cxx_std_17)
    target_link_libraries(BlueDefenseCollisionRulesTests PRIVATE PPOBlueDefenseExample)
    add_test(NAME BlueDefenseCollisionRulesTests COMMAND BlueDefenseCollisionRulesTests)

    add_executable(BlueDefenseGeneralizedInitializerTests
        tests/generalized_initializer_tests.cpp)
    target_compile_features(BlueDefenseGeneralizedInitializerTests
        PRIVATE cxx_std_17)
    target_link_libraries(BlueDefenseGeneralizedInitializerTests
        PRIVATE PPOBlueDefenseExample)
    add_test(NAME BlueDefenseGeneralizedInitializerTests
        COMMAND BlueDefenseGeneralizedInitializerTests)
endif()
