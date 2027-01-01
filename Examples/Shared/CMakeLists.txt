# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# What several examples share: small libraries without reinforcement learning, one per folder.
add_subdirectory(Files)
if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(Testing)
endif()
if (PPO_BUILD_WORLD)
    add_subdirectory(View2D)
    add_subdirectory(World2D)
    # The settings that the 2D projects share.
    ppo_install_folder(settings)
endif()
if (PPO_BUILD_CLOUDBREAK)
    add_subdirectory(Math3D)
    add_subdirectory(ObsNorm)
    add_subdirectory(World3D)
    add_subdirectory(Aircraft3D)
    add_subdirectory(Sensors3D)
    add_subdirectory(Ballistics)
    add_subdirectory(Combat)
endif()
