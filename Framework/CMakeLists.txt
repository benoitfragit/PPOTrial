# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The settings files are read without the ECS world; the rest is the world of the 2D examples.
add_subdirectory(Support/Serialization)
if (PPO_BUILD_WORLD)
    add_subdirectory(RL)
    add_subdirectory(Simulation)
endif()
