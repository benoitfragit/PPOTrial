# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
find_package(Threads REQUIRED)

# Steps per second of the environment's work, with one environment per thread.
add_executable(cloudbreak_benchmark cloudbreak_benchmark.cpp)
target_link_libraries(cloudbreak_benchmark PRIVATE Cloudbreak::Observation Cloudbreak::Rewards Cloudbreak::ScriptedPilot
    Cloudbreak::FrozenPilot Cloudbreak::Locations Threads::Threads)

# Qualification before training: what reference and faulty copilots earn on a stage of the
# copilots' curriculum, and reference and faulty pilots on a stage of the pilot's.
add_executable(cloudbreak_reward_audit cloudbreak_reward_audit.cpp)
target_link_libraries(cloudbreak_reward_audit PRIVATE Cloudbreak::MissionControl Cloudbreak::ScriptedPilot
    Cloudbreak::Observation Cloudbreak::Locations)
add_executable(cloudbreak_pilot_audit cloudbreak_pilot_audit.cpp)
target_link_libraries(cloudbreak_pilot_audit PRIVATE Cloudbreak::PilotCourse Cloudbreak::Locations)
# Where the start generator of a stage places the Reds, over many draws (reports/qualification.json).
add_executable(cloudbreak_start_audit cloudbreak_start_audit.cpp)
target_link_libraries(cloudbreak_start_audit PRIVATE Cloudbreak::Game Cloudbreak::Locations)

# Computes the trim table of an aircraft type, to record in config/aircraft/<name>.json.
add_executable(cloudbreak_trim cloudbreak_trim.cpp)
target_link_libraries(cloudbreak_trim PRIVATE Cloudbreak::Game Cloudbreak::Locations)

ppo_place_tools(cloudbreak_benchmark cloudbreak_reward_audit cloudbreak_pilot_audit cloudbreak_start_audit cloudbreak_trim)
