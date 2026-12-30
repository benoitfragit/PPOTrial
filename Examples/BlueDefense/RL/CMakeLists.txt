# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
add_library(BlueDefenseDefenderBackend INTERFACE)
target_compile_features(BlueDefenseDefenderBackend INTERFACE cxx_std_17)
target_include_directories(BlueDefenseDefenderBackend INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/../Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/Agent"
    "${CMAKE_CURRENT_SOURCE_DIR}/Evaluation"
    "${CMAKE_CURRENT_SOURCE_DIR}/Observation"
    "${CMAKE_CURRENT_SOURCE_DIR}/Rewards")
target_link_libraries(BlueDefenseDefenderBackend INTERFACE
    PPOKit::Core)

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    add_executable(BlueDefenseTeamDomainTests ../tests/team_domain_tests.cpp)
    target_link_libraries(BlueDefenseTeamDomainTests PRIVATE
        BlueDefenseDefenderBackend)
    add_test(NAME BlueDefenseTeamDomainTests COMMAND BlueDefenseTeamDomainTests)
    add_executable(BlueDefenseTeamDynamicsTests ../tests/team_dynamics_tests.cpp)
    target_link_libraries(BlueDefenseTeamDynamicsTests PRIVATE
        BlueDefenseDefenderBackend)
    add_test(NAME BlueDefenseTeamDynamicsTests COMMAND BlueDefenseTeamDynamicsTests)
    add_executable(BlueDefenseGeneralizedRewardEvaluationTests
        ../tests/generalized_reward_evaluation_tests.cpp)
    target_link_libraries(BlueDefenseGeneralizedRewardEvaluationTests PRIVATE
        BlueDefenseDefenderBackend)
    target_compile_features(BlueDefenseGeneralizedRewardEvaluationTests PRIVATE
        cxx_std_17)
    add_test(NAME BlueDefenseGeneralizedRewardEvaluationTests
        COMMAND BlueDefenseGeneralizedRewardEvaluationTests)
    add_executable(BlueDefensePatrolDefenseTests ../tests/patrol_defense_tests.cpp)
    target_link_libraries(BlueDefensePatrolDefenseTests PRIVATE
        BlueDefenseDefenderBackend)
    add_test(NAME BlueDefensePatrolDefenseTests COMMAND BlueDefensePatrolDefenseTests)
    add_executable(BlueDefensePatrolGeometryTests ../tests/patrol_geometry_tests.cpp)
    target_link_libraries(BlueDefensePatrolGeometryTests PRIVATE
        BlueDefenseDefenderBackend nlohmann_json::nlohmann_json PPOLayout)
    add_test(NAME BlueDefensePatrolGeometryTests COMMAND BlueDefensePatrolGeometryTests)
    add_executable(BlueDefenseGeneralizedRuntimeStateTests
        ../tests/generalized_runtime_state_tests.cpp)
    add_executable(BlueDefenseGeneralizedRewardShapingTests
        ../tests/generalized_reward_shaping_tests.cpp)
    target_link_libraries(BlueDefenseGeneralizedRewardShapingTests PRIVATE
        BlueDefenseDefenderBackend)
    target_compile_features(BlueDefenseGeneralizedRewardShapingTests PRIVATE cxx_std_17)
    add_test(NAME BlueDefenseGeneralizedRewardShapingTests
        COMMAND BlueDefenseGeneralizedRewardShapingTests)
    target_link_libraries(BlueDefenseGeneralizedRuntimeStateTests PRIVATE
        BlueDefenseDefenderBackend)
    target_compile_features(BlueDefenseGeneralizedRuntimeStateTests PRIVATE
        cxx_std_17)
    add_test(NAME BlueDefenseGeneralizedRuntimeStateTests
        COMMAND BlueDefenseGeneralizedRuntimeStateTests)
    add_executable(BlueDefenseGeneralizedPatrolReferenceTests
        ../tests/generalized_patrol_reference_tests.cpp)
    target_link_libraries(BlueDefenseGeneralizedPatrolReferenceTests PRIVATE
        BlueDefenseDefenderBackend)
    add_test(NAME BlueDefenseGeneralizedPatrolReferenceTests
        COMMAND BlueDefenseGeneralizedPatrolReferenceTests)
    add_executable(BlueDefenseGeneralizedPatrolWaypointTests
        ../tests/generalized_patrol_waypoint_sequencer_tests.cpp)
    target_link_libraries(BlueDefenseGeneralizedPatrolWaypointTests PRIVATE
        BlueDefenseDefenderBackend)
    target_compile_features(BlueDefenseGeneralizedPatrolWaypointTests PRIVATE
        cxx_std_17)
    add_test(NAME BlueDefenseGeneralizedPatrolWaypointTests
        COMMAND BlueDefenseGeneralizedPatrolWaypointTests)
    add_executable(BlueDefenseGeneralizedEpisodeOutcomeTests
        ../tests/generalized_episode_outcome_tests.cpp)
    target_link_libraries(BlueDefenseGeneralizedEpisodeOutcomeTests PRIVATE
        BlueDefenseDefenderBackend)
    target_compile_features(BlueDefenseGeneralizedEpisodeOutcomeTests PRIVATE cxx_std_17)
    add_test(NAME BlueDefenseGeneralizedEpisodeOutcomeTests
        COMMAND BlueDefenseGeneralizedEpisodeOutcomeTests)
endif()

# One generalized MAPPO IAgent owns all P blue ECS mobiles per step.
add_library(BlueDefensePatrolRuntime STATIC
    ../Simulation/blue_team_roles.hpp
    Observation/generalized_observation.hpp
    Rewards/generalized_cooperative_reward.hpp
    ../Simulation/generalized_team_dynamics.hpp
    Agent/patrol_config.hpp
    ../Simulation/patrol_defense.hpp
    ../Simulation/patrol_geometry.hpp
    ../Simulation/team_capacity.hpp
    Evaluation/generalized_evaluation_case.hpp
    Evaluation/generalized_evaluation_metrics.hpp
    Agent/generalized_patrol_team_agent.hpp
    Agent/generalized_runtime_state.hpp
    Agent/generalized_episode_outcome.hpp
    Rewards/generalized_reward_shaping.hpp
    Agent/generalized_patrol_team_agent.cpp
    Observation/generalized_critic_observation.hpp
    Agent/patrol_training_settings.hpp)
target_compile_features(BlueDefensePatrolRuntime PUBLIC cxx_std_17)
target_link_libraries(BlueDefensePatrolRuntime PUBLIC
    PPOKit::Core BlueDefenseDefenderBackend GenericEnv SharedWorld LegacyAgentAPI
    nlohmann_json::nlohmann_json)


