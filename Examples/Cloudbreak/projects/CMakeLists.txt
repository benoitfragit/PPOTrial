# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The layout of each task.json (offsets, feature and channel names), generated from the project's
# file: the single source of the contract for the observation, the rewards and their tests.
add_library(CloudbreakTaskLayout INTERFACE)
add_library(Cloudbreak::TaskLayout ALIAS CloudbreakTaskLayout)
ppokit_generate_task_layout(TARGET CloudbreakTaskLayout TASK Cloudbreak/task.json HEADER cloudbreak_layout.hpp)
add_library(CloudbreakPilotTaskLayout INTERFACE)
add_library(Cloudbreak::PilotTaskLayout ALIAS CloudbreakPilotTaskLayout)
ppokit_generate_task_layout(TARGET CloudbreakPilotTaskLayout TASK CloudbreakPilot/task.json
    HEADER cloudbreak_pilot_layout.hpp)

# Where the DLLs, the tools and the tests find the data of JSBSim and the DLLs of this build.
add_library(CloudbreakLocations INTERFACE)
add_library(Cloudbreak::Locations ALIAS CloudbreakLocations)
target_compile_definitions(CloudbreakLocations INTERFACE
    CLOUDBREAK_JSBSIM_DATA_ROOT="${PPO_JSBSIM_DATA_ROOT}"
    CLOUDBREAK_PROGRAM_REGISTRY="${PPO_PROGRAM_REGISTRY}")

ppo_install_project(PROJECT Cloudbreak TARGETS cloudbreak_environment cloudbreak_visualiser
    DATA "${PPO_JSBSIM_DATA_ROOT}")
ppo_install_project(PROJECT CloudbreakPilot TARGETS cloudbreak_pilot_environment DATA "${PPO_JSBSIM_DATA_ROOT}")

# The versioned copilot and pilot: their BEST and LATEST load, decide and resume whole. The
# copilot's environment flies the pilot named by config/mission_control.json. A project whose
# model is not versioned yet (a new environment contract, before its first training) has no test.
foreach (project IN ITEMS Cloudbreak CloudbreakPilot)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${project}/checkpoints/latest/policy.ppokit")
        ppo_test_published_models(${project} resume)
    endif()
endforeach()
