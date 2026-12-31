# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The rules, the agents and the evaluation of RLMission and RLSNA. The Reds of BlueDefense use them too.
add_library(PPOAirspaceExample STATIC
    Simulation/airspaceworldrules.hpp
    Simulation/airspaceworldrules.cpp
    Simulation/Initialization/data/randominitializersystem.hpp
    Simulation/Initialization/src/randominitializersystem.cpp
    RL/Agents/Bindings/data/external_training.hpp
    RL/Agents/Bindings/data/network_policy.hpp
    RL/Agents/Bindings/data/network_policy.cpp
    RL/Agents/Bindings/data/prodagent.hpp
    RL/Agents/Bindings/data/trainingagent.hpp
    RL/Agents/Bindings/data/trainingagent_def.hpp
    RL/Agents/Interception/interception.hpp
    RL/Agents/Interception/interception.cpp
    RL/Agents/Mission/missionlayout.hpp
    RL/Agents/Mission/missiontrackfilter.hpp
    RL/Agents/Mission/targetselector.hpp
    RL/Agents/Mission/targetselector.cpp
    RL/Environment/airspaceexample.hpp
    RL/Environment/airspaceexample.cpp
    RL/Environment/airspacemeta.hpp
    RL/Environment/airspacemeta.cpp
    RL/Evaluation/evaluation_campaign.hpp
    RL/Evaluation/evaluation_campaign.cpp)
target_include_directories(PPOAirspaceExample PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation/Initialization/data"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Agents/Bindings/data"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Agents/Interception"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Agents/Mission"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Environment"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Evaluation")
target_link_libraries(PPOAirspaceExample PUBLIC SharedWorld PRIVATE PPOKit::Network PPOKit::Schema)
# A production agent plays the best model of RLMission with the network library of that project.
target_compile_definitions(PPOAirspaceExample PRIVATE
    RLMISSION_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/projects/RLMission"
    PPO_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
# It opens the project's network.json, which names the Visualiseur: a build of one example only must
# have both libraries.
add_dependencies(PPOAirspaceExample ppokit_graph_network airspace_visualiser)

# The two environment DLLs of ppokit-run: the same class (airspace_environment.hpp) on two agents.
# RLMission trains and plays on its scenario; RLSNA plays the evaluator's cases.
ppo_add_environment(rlmission_environment TASK projects/RLMission/task.json
    SOURCES RL/Environment/rlmission_environment.cpp LIBRARIES PPOAirspaceExample PPOKit::Core PPOKit::Schema)
ppo_add_environment(rlsna_environment TASK projects/RLSNA/task.json
    SOURCES RL/Environment/rlsna_environment.cpp LIBRARIES PPOAirspaceExample PPOKit::Core PPOKit::Schema)
# The Airspace Visualiseur: an observer block of network.json (both projects) and a 2D tactical view.
ppo_add_visualiser(airspace_visualiser SOURCES RL/Visualiser/airspace_visualiser.cpp LIBRARIES SharedView2D)
ppo_install_project(PROJECT projects/RLMission TARGETS rlmission_environment airspace_visualiser)
ppo_install_project(PROJECT projects/RLSNA TARGETS rlsna_environment airspace_visualiser)

ppo_test_published_models(projects/RLMission resume rlmission_environment airspace_visualiser)
ppo_test_published_models(projects/RLSNA resume rlsna_environment airspace_visualiser)

if (PPO_BUILD_CORE_TESTS)
    ppo_add_test(TrainingAgentTests RL/Agents/Bindings/tests/training_agent_tests.cpp PPOAirspaceExample)
    ppo_add_test(MissionTrackSelectionTests tests/mission_track_selection_tests.cpp PPOAirspaceExample)
    # The scores of the evaluation and the components that the agents read.
    ppo_add_test(AirspaceWorldRulesTests tests/airspace_world_rules_tests.cpp PPOAirspaceExample)
    # The scenarios create their entities and their agents by their type.
    ppo_add_test(AirspaceMetaTests tests/airspace_meta_tests.cpp PPOAirspaceExample)
    # A mistake in a scenario is refused with the file, the key and the value.
    ppo_add_test(AirspaceScenarioRefusalTests tests/scenario_refusal_tests.cpp
        PPOAirspaceExample PPOKit::Core PPOKit::Schema)
    # The production policy of the red aircraft loads and answers without training.
    ppo_add_test(PolicyCheckpointTests tests/policy_checkpoint_tests.cpp PPOAirspaceExample)

    # ppokit-run plays RLSNA and RLMission with the Airspace Visualiseur, the view draws them.
    ppo_add_test(AirspaceVisualiserTests tests/visualiser_tests.cpp PPOKit::View nlohmann_json::nlohmann_json)
    add_dependencies(AirspaceVisualiserTests ppokit-run rlmission_environment rlsna_environment
        ppokit_graph_network airspace_visualiser)
    target_compile_definitions(AirspaceVisualiserTests PRIVATE
        PPO_AIRSPACE_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}"
        PPO_SHARED_SETTINGS="${CMAKE_SOURCE_DIR}/Examples/Shared/settings"
        RLMISSION_ENVIRONMENT_LIBRARY="$<TARGET_FILE:rlmission_environment>"
        RLSNA_ENVIRONMENT_LIBRARY="$<TARGET_FILE:rlsna_environment>"
        NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        AIRSPACE_VISUALISER_LIBRARY="$<TARGET_FILE:airspace_visualiser>")

    # The reward RLMission and RLSNA train on under ppokit-run (no last-step mission failure).
    ppo_add_test(AirspaceTrainingRewardTests tests/training_reward_tests.cpp
        PPOKit::Network nlohmann_json::nlohmann_json)
    target_compile_definitions(AirspaceTrainingRewardTests PRIVATE
        PROJECT_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}/projects/RLMission"
        ENVIRONMENT_LIBRARY="$<TARGET_FILE:rlmission_environment>")
    ppo_add_test(AirspaceTrainingRewardTests_RLSNA tests/training_reward_tests.cpp
        PPOKit::Network nlohmann_json::nlohmann_json)
    target_compile_definitions(AirspaceTrainingRewardTests_RLSNA PRIVATE
        PROJECT_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}/projects/RLSNA"
        ENVIRONMENT_LIBRARY="$<TARGET_FILE:rlsna_environment>")
    add_dependencies(AirspaceTrainingRewardTests rlmission_environment)
    add_dependencies(AirspaceTrainingRewardTests_RLSNA rlsna_environment)

    # ppokit-run evaluates RLMission and RLSNA, then plays and trains RLMission.
    add_test(NAME Airspace_ppokit_run_smoke
        COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DSOURCE=${CMAKE_SOURCE_DIR}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/ppokit_run_smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/ppokit_run_smoke.cmake)
    set_tests_properties(Airspace_ppokit_run_smoke PROPERTIES TIMEOUT 900)

    ppo_requires_installed_projects(AirspaceMetaTests AirspaceScenarioRefusalTests PolicyCheckpointTests
        AirspaceVisualiserTests AirspaceTrainingRewardTests AirspaceTrainingRewardTests_RLSNA Airspace_ppokit_run_smoke)
endif()
