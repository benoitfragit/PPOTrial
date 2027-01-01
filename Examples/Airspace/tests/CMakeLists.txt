# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_add_test(MissionTrackSelectionTests SOURCES mission_track_selection_tests.cpp LIBRARIES Airspace::Mission)
# The scores of the evaluation and the components that the agents read.
ppo_add_test(AirspaceWorldRulesTests SOURCES airspace_world_rules_tests.cpp LIBRARIES Airspace::Rules Airspace::World)
# The scenarios create their entities and their agents by their type.
ppo_add_test(AirspaceMetaTests SOURCES airspace_meta_tests.cpp LIBRARIES Airspace::World Shared::World2D)
# A mistake in a scenario is refused with the file, the key and the value.
ppo_add_test(AirspaceScenarioRefusalTests SOURCES scenario_refusal_tests.cpp
    LIBRARIES Airspace::World Airspace::Evaluation Airspace::Interception Airspace::Mission Shared::World2D
        PPOKit::Core PPOKit::Schema)
# The production policy of the red aircraft loads and answers without training.
ppo_add_test(PolicyCheckpointTests SOURCES policy_checkpoint_tests.cpp LIBRARIES Airspace::Mission)

# ppokit-run plays RLSNA and RLMission with the Airspace Visualiseur, the view draws them.
set(projects "${PPO_TEST_TREE}/Examples/Airspace/projects")
ppo_add_test(AirspaceVisualiserTests SOURCES visualiser_tests.cpp LIBRARIES PPOKit::View nlohmann_json::nlohmann_json
    DEFINITIONS
        RLMISSION_ENVIRONMENT_LIBRARY="${projects}/RLMission/runtime/$<TARGET_FILE_NAME:rlmission_environment>"
        RLSNA_ENVIRONMENT_LIBRARY="${projects}/RLSNA/runtime/$<TARGET_FILE_NAME:rlsna_environment>"
        NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        AIRSPACE_VISUALISER_LIBRARY="$<TARGET_FILE:airspace_visualiser>"
    DEPENDS ppokit-run ppokit_graph_network rlmission_environment rlsna_environment airspace_visualiser)

# The reward RLMission and RLSNA train on under ppokit-run (no last-step mission failure).
ppo_add_test(AirspaceTrainingRewardTests SOURCES training_reward_tests.cpp
    LIBRARIES PPOKit::Network nlohmann_json::nlohmann_json
    DEFINITIONS
        PROJECT_FOLDER="${projects}/RLMission"
        ENVIRONMENT_LIBRARY="${projects}/RLMission/runtime/$<TARGET_FILE_NAME:rlmission_environment>"
    DEPENDS rlmission_environment)
ppo_add_test(AirspaceTrainingRewardTests_RLSNA SOURCES training_reward_tests.cpp
    LIBRARIES PPOKit::Network nlohmann_json::nlohmann_json
    DEFINITIONS
        PROJECT_FOLDER="${projects}/RLSNA"
        ENVIRONMENT_LIBRARY="${projects}/RLSNA/runtime/$<TARGET_FILE_NAME:rlsna_environment>"
    DEPENDS rlsna_environment)

# ppokit-run evaluates RLMission and RLSNA, then plays and trains RLMission.
ppo_add_command_test(Airspace_ppokit_run_smoke TIMEOUT 900
    COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DSOURCE=${PPO_TEST_TREE}
        -DWORK=${PPO_TEST_TREE}/work/airspace_ppokit_run_smoke
        -P ${CMAKE_CURRENT_SOURCE_DIR}/ppokit_run_smoke.cmake)
