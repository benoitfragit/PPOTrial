# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The rules, observation and rewards of the Blue team are headers: neither the ECS world nor a DLL.
add_library(BlueDefenseDefenderBackend INTERFACE)
target_include_directories(BlueDefenseDefenderBackend INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Agent"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Evaluation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Observation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Rewards")
target_link_libraries(BlueDefenseDefenderBackend INTERFACE
    PPOKit::Core PPOSettings)
if (NOT PPO_BUILD_WORLD)
    # Only the tests of these headers.
    add_subdirectory(tests)
    return()
endif()

# One generalized MAPPO IAgent owns all P blue ECS mobiles per step.
add_library(BlueDefensePatrolRuntime STATIC
    Simulation/blue_team_roles.hpp
    RL/Observation/generalized_observation.hpp
    RL/Rewards/generalized_cooperative_reward.hpp
    RL/Agent/patrol_config.hpp
    Simulation/patrol_defense.hpp
    Simulation/patrol_geometry.hpp
    Simulation/team_capacity.hpp
    RL/Evaluation/generalized_evaluation_case.hpp
    RL/Evaluation/generalized_evaluation_metrics.hpp
    RL/Agent/generalized_patrol_team_agent.hpp
    RL/Agent/generalized_runtime_state.hpp
    RL/Agent/generalized_episode_outcome.hpp
    RL/Rewards/generalized_reward_shaping.hpp
    RL/Agent/generalized_patrol_team_agent.cpp
    RL/Agent/patrol_training_settings.hpp)
target_link_libraries(BlueDefensePatrolRuntime PUBLIC
    PPOKit::Core BlueDefenseDefenderBackend GenericEnv SharedWorld)

add_library(PPOBlueDefenseSpawn STATIC
    Simulation/spawn.hpp
    Simulation/spawn.cpp
    Simulation/spawn_config.hpp
    Simulation/spawn_config.cpp)
target_include_directories(PPOBlueDefenseSpawn PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation")
target_include_directories(PPOBlueDefenseSpawn PRIVATE
    "${CMAKE_SOURCE_DIR}/Examples/Shared/World2D/data")
target_link_libraries(PPOBlueDefenseSpawn PUBLIC PPOSettings)

add_library(PPOBlueDefenseExample STATIC
    RL/Environment/bluedefenseexample.hpp
    RL/Environment/bluedefenseexample.cpp
    Simulation/initializer.hpp
    Simulation/initializer.cpp
    Simulation/bluedefenserules.hpp
    Simulation/bluedefenserules.cpp)
target_include_directories(PPOBlueDefenseExample PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation"
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/Environment")
target_link_libraries(PPOBlueDefenseExample PUBLIC
    PPOAirspaceExample PPOBlueDefenseSpawn
    BlueDefenseDefenderBackend BlueDefensePatrolRuntime
    PRIVATE PPOKit::Schema)

# BluePatrol environment for the common graph network in ppokit-run.
ppo_add_environment(blue_environment TASK projects/BluePatrol/task.json
    SOURCES RL/Environment/blue_environment.cpp LIBRARIES PPOBlueDefenseExample PPOKit::Core PPOKit::Schema)
# The BlueDefense Visualiseur: an observer block of network.json and a 2D view for ppokit-viewer.
ppo_add_visualiser(blue_visualiser SOURCES RL/Visualiser/blue_visualiser.cpp LIBRARIES SharedView2D)
ppo_install_project(PROJECT projects/BluePatrol TARGETS blue_environment blue_visualiser)

ppo_test_published_models(projects/BluePatrol resume blue_environment blue_visualiser ppokit_graph_network)

add_subdirectory(tests)
