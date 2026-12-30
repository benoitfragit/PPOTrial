# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
add_subdirectory(Simulation/Entities Entities)
add_subdirectory(Simulation/Initialization Initializer)
add_subdirectory(RL/Evaluation Evaluation)
add_subdirectory(RL/Agents/Interception Agents/Interception)
add_subdirectory(RL/Agents/Mission Agents/mission)

add_library(PPOAirspaceExample STATIC
    RL/Environment/airspaceexample.hpp
    RL/Environment/airspaceexample.cpp
    Simulation/airspaceworldrules.hpp
    Simulation/airspaceworldrules.cpp
    RL/Environment/airspacemeta.hpp
    RL/Environment/airspacemeta.cpp)

target_compile_features(PPOAirspaceExample PUBLIC cxx_std_17)
target_include_directories(PPOAirspaceExample PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Environment")
target_link_libraries(PPOAirspaceExample PUBLIC
    GenericEntities
    AirspaceEntities
    GenericEnv
    EntityInitializer
    MetaReflection
    AirspaceEvaluation
    Interception
    Mission)

# Validate that historical outcomes and published components remain unchanged.
if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    add_executable(AirspaceWorldRulesTests
        tests/airspace_world_rules_tests.cpp)
    target_compile_features(AirspaceWorldRulesTests PRIVATE cxx_std_17)
    target_link_libraries(AirspaceWorldRulesTests PRIVATE PPOAirspaceExample)
    add_test(NAME AirspaceWorldRulesTests COMMAND AirspaceWorldRulesTests)

    add_executable(MissionTrackSelectionTests
        tests/mission_track_selection_tests.cpp)
    target_compile_features(MissionTrackSelectionTests PRIVATE cxx_std_17)
    target_include_directories(MissionTrackSelectionTests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/RL/Agents/Mission")
    target_link_libraries(MissionTrackSelectionTests PRIVATE GenericEntities)
    add_test(NAME MissionTrackSelectionTests COMMAND MissionTrackSelectionTests)
endif()

# Registration must preserve the same concrete factory and reflection names.
if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    add_executable(AirspaceMetaTests tests/airspace_meta_tests.cpp)
    target_compile_features(AirspaceMetaTests PRIVATE cxx_std_17)
    target_link_libraries(AirspaceMetaTests PRIVATE PPOAirspaceExample)
    add_test(NAME AirspaceMetaTests COMMAND AirspaceMetaTests)
    ppo_requires_installed_projects(AirspaceMetaTests)
endif()

# ppokit-run: the Airspace world with its RLMission training agent driven from outside
# (environment DLL), and the shared declarative graph network backend.
add_library(rlmission_environment SHARED RL/Environment/rlmission_environment.cpp)
target_link_libraries(rlmission_environment PRIVATE PPOAirspaceExample PPOKit::Core PPOKit::Schema)
set_target_properties(rlmission_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_bind_task_contract(TARGET rlmission_environment TASK projects/RLMission/task.json)
ppokit_register_program(rlmission_environment)
# RLSNA trains on its scenario (config/scenario.json), plays and evaluates on the evaluator's cases.
add_library(rlsna_environment SHARED RL/Environment/rlsna_environment.cpp)
target_link_libraries(rlsna_environment PRIVATE PPOAirspaceExample PPOKit::Core PPOKit::Schema)
set_target_properties(rlsna_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_bind_task_contract(TARGET rlsna_environment TASK projects/RLSNA/task.json)
ppokit_register_program(rlsna_environment)
# The Airspace Visualiseur: an observer block of network.json (both projects) and a 2D tactical view.
add_library(airspace_visualiser MODULE RL/Visualiser/airspace_visualiser.cpp)
target_link_libraries(airspace_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(airspace_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_register_program(airspace_visualiser)
# An agent that plays a policy of these projects, such as a Red of BlueDefense, opens their network.json,
# which names the Visualiseur: a build of one example only must have it too.
add_dependencies(NetworkPolicy airspace_visualiser)
ppo_install_project(PROJECT projects/RLMission TARGETS rlmission_environment airspace_visualiser)
ppo_install_project(PROJECT projects/RLSNA TARGETS rlsna_environment airspace_visualiser)

if (TARGET PPOKitPublishedModelsTests)
    add_dependencies(PPOKitPublishedModelsTests rlmission_environment rlsna_environment airspace_visualiser)
    foreach(agent IN ITEMS RLMission RLSNA)
        add_test(NAME PPOKitPublishedModels_${agent} COMMAND PPOKitPublishedModelsTests
            "${CMAKE_CURRENT_SOURCE_DIR}/projects/${agent}" "${CMAKE_CURRENT_BINARY_DIR}/published_models_${agent}" resume)
        ppo_requires_installed_projects(PPOKitPublishedModels_${agent})
    endforeach()
endif()

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    # ppokit-run plays RLSNA and RLMission with the Airspace Visualiseur, the view draws them.
    add_executable(AirspaceVisualiserTests tests/visualiser_tests.cpp)
    target_compile_features(AirspaceVisualiserTests PRIVATE cxx_std_17)
    target_link_libraries(AirspaceVisualiserTests PRIVATE PPOKit::View nlohmann_json::nlohmann_json)
    add_dependencies(AirspaceVisualiserTests ppokit-run rlmission_environment rlsna_environment
        ppokit_graph_network airspace_visualiser)
    target_compile_definitions(AirspaceVisualiserTests PRIVATE
        PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        PPO_AIRSPACE_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}"
        PPO_SHARED_SETTINGS="${CMAKE_SOURCE_DIR}/Examples/Shared/settings"
        RLMISSION_ENVIRONMENT_LIBRARY="$<TARGET_FILE:rlmission_environment>"
        RLMISSION_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        RLSNA_ENVIRONMENT_LIBRARY="$<TARGET_FILE:rlsna_environment>"
        RLSNA_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        AIRSPACE_VISUALISER_LIBRARY="$<TARGET_FILE:airspace_visualiser>")
    add_test(NAME AirspaceVisualiserTests COMMAND AirspaceVisualiserTests)
    ppo_requires_installed_projects(AirspaceVisualiserTests)

    # The reward RLMission and RLSNA train on under ppokit-run (no last-step mission failure).
    add_executable(AirspaceTrainingRewardTests tests/training_reward_tests.cpp)
    target_compile_features(AirspaceTrainingRewardTests PRIVATE cxx_std_17)
    target_link_libraries(AirspaceTrainingRewardTests PRIVATE PPOKit::Network nlohmann_json::nlohmann_json)
    add_dependencies(AirspaceTrainingRewardTests rlmission_environment rlsna_environment)
    add_test(NAME AirspaceTrainingRewardTests COMMAND AirspaceTrainingRewardTests
        "$<TARGET_FILE:rlmission_environment>" "${CMAKE_CURRENT_SOURCE_DIR}/projects/RLMission"
        "${CMAKE_CURRENT_SOURCE_DIR}/projects/RLMission/config/rewards.json")
    add_test(NAME AirspaceTrainingRewardTests_RLSNA COMMAND AirspaceTrainingRewardTests
        "$<TARGET_FILE:rlsna_environment>" "${CMAKE_CURRENT_SOURCE_DIR}/projects/RLSNA"
        "${CMAKE_CURRENT_SOURCE_DIR}/projects/RLSNA/config/rewards.json")
    ppo_requires_installed_projects(AirspaceTrainingRewardTests AirspaceTrainingRewardTests_RLSNA)

    # ppokit-run evaluates RLMission and RLSNA, then plays and trains RLMission.
    add_test(NAME Airspace_ppokit_run_smoke
        COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DSOURCE=${CMAKE_SOURCE_DIR}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/ppokit_run_smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/ppokit_run_smoke.cmake)
    set_tests_properties(Airspace_ppokit_run_smoke PROPERTIES TIMEOUT 900)
    ppo_requires_installed_projects(Airspace_ppokit_run_smoke)
endif()

# The production policies load and answer without training.
if (PPO_BUILD_CHECKPOINT_TESTS)
    add_executable(PolicyCheckpointTests tests/policy_checkpoint_tests.cpp)
    target_link_libraries(PolicyCheckpointTests PRIVATE Interception Mission GenericRLBindings)
    target_compile_features(PolicyCheckpointTests PRIVATE cxx_std_17)
    add_test(NAME PolicyCheckpointTests COMMAND PolicyCheckpointTests)
    ppo_requires_installed_projects(PolicyCheckpointTests)
endif()
