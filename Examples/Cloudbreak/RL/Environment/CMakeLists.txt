# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The world ports that the environment writes and the Visualiseur reads: all that they share.
add_library(CloudbreakWorldPorts INTERFACE)
add_library(Cloudbreak::WorldPorts ALIAS CloudbreakWorldPorts)
target_include_directories(CloudbreakWorldPorts INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

# The environment DLL of the copilots: the only assembler of the game, the observation, the
# rewards, the pilot and the PPOKit adaptation. ppokit-run owns MAPPO, evaluation and inference.
ppo_add_environment(cloudbreak_environment TASK "${CLOUDBREAK_PROJECTS}/Cloudbreak/task.json" HEADER cloudbreak_layout.hpp
    SOURCES environment.cpp world_ports.hpp world_writer.hpp world_writer.cpp
    LIBRARIES Cloudbreak::Observation Cloudbreak::Rewards Cloudbreak::ScriptedPilot Cloudbreak::FrozenPilot
        Cloudbreak::MissionControl Cloudbreak::Locations PPOKit::Core)

# The environment DLL of the pilot (single-agent PPO on the pilot's course).
ppo_add_environment(cloudbreak_pilot_environment TASK "${CLOUDBREAK_PROJECTS}/CloudbreakPilot/task.json"
    HEADER cloudbreak_pilot_layout.hpp SOURCES pilot_environment.cpp
    LIBRARIES Cloudbreak::PilotCourse Cloudbreak::Locations PPOKit::Core)
