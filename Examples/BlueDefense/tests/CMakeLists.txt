# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
if (NOT PPO_BUILD_CORE_TESTS)
    return()
endif()

# The tests of the headers of BlueDefense: neither the ECS world nor a DLL.
ppo_add_test(BlueDefenseTeamDomainTests team_domain_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefensePatrolGeometryTests patrol_geometry_tests.cpp BlueDefenseDefenderBackend nlohmann_json::nlohmann_json PPOLayout)
ppo_add_test(BlueDefenseGeneralizedRewardEvaluationTests generalized_reward_evaluation_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefenseGeneralizedRewardShapingTests generalized_reward_shaping_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefenseGeneralizedRuntimeStateTests generalized_runtime_state_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefenseGeneralizedPatrolReferenceTests generalized_patrol_reference_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefenseGeneralizedPatrolWaypointTests generalized_patrol_waypoint_sequencer_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefenseGeneralizedEpisodeOutcomeTests generalized_episode_outcome_tests.cpp BlueDefenseDefenderBackend)
ppo_add_test(BlueDefenseGeneralizedUnifiedGuidanceTests generalized_unified_guidance_tests.cpp BlueDefenseDefenderBackend)

# projects/BluePatrol/task.json (PPOKit) must describe the same layouts and channels as the code.
ppo_add_test(BlueDefenseTaskLayoutTests task_layout_tests.cpp BlueDefenseDefenderBackend)
ppokit_generate_task_layout(TARGET BlueDefenseTaskLayoutTests
    TASK ../projects/BluePatrol/task.json HEADER blue_patrol_task_layout.hpp)

if (NOT PPO_BUILD_WORLD)
    return()
endif()

# The tests of the world, of its agent and of the DLLs.
ppo_add_test(BlueDefenseSpawnTests spawn_tests.cpp PPOBlueDefenseSpawn)
ppo_add_test(BlueDefenseCollisionRulesTests collision_rules_tests.cpp PPOBlueDefenseExample)
ppo_add_test(BlueDefenseGeneralizedInitializerTests generalized_initializer_tests.cpp PPOBlueDefenseExample)
ppo_add_test(BlueDefenseGeneralizedLeaderRuntimeTests generalized_leader_runtime_tests.cpp BlueDefensePatrolRuntime)

# The DLL's world steps with the time step and limits of Environment.json.
ppo_add_test(BlueDefenseWorldSettingsTests world_settings_tests.cpp PPOBlueDefenseExample GenericEnv PPOLayout nlohmann_json::nlohmann_json)

# The environment DLL as ppokit-run drives it: curriculum stages, edited scenarios.
ppo_add_test(BlueDefenseEnvironmentTests environment_tests.cpp PPOKit::Network PPOLayout nlohmann_json::nlohmann_json)
add_dependencies(BlueDefenseEnvironmentTests blue_environment)
target_compile_definitions(BlueDefenseEnvironmentTests PRIVATE
    BLUE_ENVIRONMENT_LIBRARY="$<TARGET_FILE:blue_environment>")

# The Visualiseur end to end: BluePatrol play and training send frames to BlueView.
ppo_add_test(BlueDefenseVisualiserTests visualiser_tests.cpp PPOKit::View PPOLayout nlohmann_json::nlohmann_json)
add_dependencies(BlueDefenseVisualiserTests ppokit-run blue_environment blue_visualiser ppokit_graph_network)
target_compile_definitions(BlueDefenseVisualiserTests PRIVATE
    BLUE_ENVIRONMENT_LIBRARY="$<TARGET_FILE:blue_environment>"
    BLUE_GRAPH_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
    BLUE_VISUALISER_LIBRARY="$<TARGET_FILE:blue_visualiser>")

# Their Reds play the network of RLMission, in the runtime/ of that project.
ppo_requires_installed_projects(BlueDefenseWorldSettingsTests BlueDefenseEnvironmentTests BlueDefenseVisualiserTests)
