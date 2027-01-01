# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Cloudbreak: a 3D arcade air-combat game on JSBSim dynamics, driven by PPOKit only
# (ppokit-run, ppokit-studio, ppokit-viewer). Two policies: a pilot (single-agent PPO,
# projects/CloudbreakPilot) flies flight goals; the copilots (MAPPO, projects/Cloudbreak) give
# the goals. Reds are scripted, then played by the frozen blue BEST (self-play). See
# README.md and docs/cloudbreak/.
set(CLOUDBREAK_PROJECTS "${CMAKE_CURRENT_SOURCE_DIR}/projects")

add_subdirectory(Simulation)
add_subdirectory(RL)
add_subdirectory(Tools)
add_subdirectory(projects)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
