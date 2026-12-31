# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The strict reader of the settings files is a header: neither the ECS world nor a library.
add_library(PPOSettings INTERFACE)
target_include_directories(PPOSettings INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/Support/Serialization/data")
target_link_libraries(PPOSettings INTERFACE nlohmann_json::nlohmann_json)
ppo_add_test(SettingsObjectTests Support/Serialization/tests/settings_object_tests.cpp PPOSettings)
if (NOT PPO_BUILD_WORLD)
    return()
endif()

# The world of the 2D examples: its JSON settings, its entities, its agents and the environment that
# steps them. PPOLayout carries the folders of the shared settings and of each example.
add_library(GenericEnv STATIC
    RL/include/ppo/core/policy.hpp
    RL/include/ppo/runtime/iagent.hpp
    Support/Serialization/data/settings_object.hpp
    Support/Serialization/data/training_settings.hpp
    Support/Serialization/src/training_settings.cpp
    Simulation/Entities/data/baseentity.hpp
    Simulation/Entities/data/components.hpp
    Simulation/Entities/data/entity.hpp
    Simulation/Entities/data/entitytypes.hpp
    Simulation/Entities/data/utils.hpp
    Simulation/Entities/src/entity.cpp
    Simulation/Entities/src/utils.cpp
    Simulation/Env/data/environment.hpp
    Simulation/Env/data/scenarioconfig.hpp
    Simulation/Env/data/worldrules.hpp
    Simulation/Env/src/environment.cpp
    Simulation/Env/src/scenarioconfig.cpp)
target_include_directories(GenericEnv PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/RL/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation/Entities/data"
    "${CMAKE_CURRENT_SOURCE_DIR}/Simulation/Env/data")
target_link_libraries(GenericEnv PUBLIC PPOLayout PPOSettings EnTT::EnTT)

ppo_add_test(TrainingSettingsTests Support/Serialization/tests/training_settings_tests.cpp GenericEnv)
ppo_add_test(ScenarioConfigurationTests Simulation/Env/tests/scenario_config_tests.cpp GenericEnv)
# The world driven step by step from the caller's thread, as the environment DLLs do.
ppo_add_test(EnvironmentSteppingTests Simulation/Env/tests/stepping_tests.cpp GenericEnv)
