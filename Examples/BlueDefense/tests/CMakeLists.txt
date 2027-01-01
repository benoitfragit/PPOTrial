# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The tests of the headers of BlueDefense: neither the ECS world nor a DLL.
ppo_add_test(BlueDefenseTeamDomainTests SOURCES team_domain_tests.cpp LIBRARIES BlueDefense::Patrol)
ppo_add_test(BlueDefenseGeneralizedRewardEvaluationTests SOURCES generalized_reward_evaluation_tests.cpp LIBRARIES BlueDefense::Team)
ppo_add_test(BlueDefenseGeneralizedRewardShapingTests SOURCES generalized_reward_shaping_tests.cpp LIBRARIES BlueDefense::Team)
ppo_add_test(BlueDefenseGeneralizedRuntimeStateTests SOURCES generalized_runtime_state_tests.cpp LIBRARIES BlueDefense::Team)
ppo_add_test(BlueDefenseGeneralizedPatrolReferenceTests SOURCES generalized_patrol_reference_tests.cpp LIBRARIES BlueDefense::Team)
ppo_add_test(BlueDefenseGeneralizedPatrolWaypointTests SOURCES generalized_patrol_waypoint_sequencer_tests.cpp LIBRARIES BlueDefense::Team)
ppo_add_test(BlueDefenseGeneralizedEpisodeOutcomeTests SOURCES generalized_episode_outcome_tests.cpp LIBRARIES BlueDefense::Team)
ppo_add_test(BlueDefenseGeneralizedUnifiedGuidanceTests SOURCES generalized_unified_guidance_tests.cpp LIBRARIES BlueDefense::Team)

# projects/BluePatrol/task.json (PPOKit) must describe the same layouts and channels as the code.
ppo_add_test(BlueDefenseTaskLayoutTests SOURCES task_layout_tests.cpp LIBRARIES BlueDefense::Team)
ppokit_generate_task_layout(TARGET BlueDefenseTaskLayoutTests
    TASK "${BLUEDEFENSE_PROJECTS}/BluePatrol/task.json" HEADER blue_patrol_task_layout.hpp)

if (NOT PPO_BUILD_WORLD)
    return()
endif()

# The settings of the installed project, which comes with the world.
ppo_add_test(BlueDefensePatrolGeometryTests SOURCES patrol_geometry_tests.cpp
    LIBRARIES BlueDefense::Team nlohmann_json::nlohmann_json)

# The tests of the world, of its agent and of the DLLs.
ppo_add_test(BlueDefenseSpawnTests SOURCES spawn_tests.cpp LIBRARIES BlueDefense::Simulation)
ppo_add_test(BlueDefenseCollisionRulesTests SOURCES collision_rules_tests.cpp LIBRARIES BlueDefense::Simulation)
ppo_add_test(BlueDefenseGeneralizedInitializerTests SOURCES generalized_initializer_tests.cpp
    LIBRARIES BlueDefense::Simulation)
ppo_add_test(BlueDefenseGeneralizedLeaderRuntimeTests SOURCES generalized_leader_runtime_tests.cpp
    LIBRARIES BlueDefense::Agent BlueDefense::Simulation)

# The DLL's world steps with the time step and limits of Environment.json.
ppo_add_test(BlueDefenseWorldSettingsTests SOURCES world_settings_tests.cpp
    LIBRARIES BlueDefense::World nlohmann_json::nlohmann_json)

# The environment DLL as ppokit-run drives it: curriculum stages, edited scenarios.
set(environment_library
    "${PPO_TEST_TREE}/Examples/BlueDefense/projects/BluePatrol/runtime/$<TARGET_FILE_NAME:blue_environment>")
ppo_add_test(BlueDefenseEnvironmentTests SOURCES environment_tests.cpp
    LIBRARIES PPOKit::Network nlohmann_json::nlohmann_json
    DEFINITIONS BLUE_ENVIRONMENT_LIBRARY="${environment_library}"
    DEPENDS blue_environment)

# The Visualiseur end to end: BluePatrol play and training send frames to BlueView.
ppo_add_test(BlueDefenseVisualiserTests SOURCES visualiser_tests.cpp
    LIBRARIES PPOKit::View nlohmann_json::nlohmann_json
    DEFINITIONS
        BLUE_ENVIRONMENT_LIBRARY="${environment_library}"
        BLUE_GRAPH_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        BLUE_VISUALISER_LIBRARY="$<TARGET_FILE:blue_visualiser>"
    DEPENDS ppokit-run ppokit_graph_network blue_environment blue_visualiser)
