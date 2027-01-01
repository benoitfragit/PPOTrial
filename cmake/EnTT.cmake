# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# EnTT: the entity-component world of the 2D examples (Framework/Simulation, Airspace, BlueDefense).
include(FetchContent)
FetchContent_Declare(entt
    GIT_REPOSITORY https://github.com/skypjack/entt.git
    GIT_TAG b4e58bdd364ad72246c123a0c28538eab3252672) # v3.16.0: a commit, since a tag can be moved
FetchContent_MakeAvailable(entt)
# Only its headers, for the targets that link it: not its installation.
set_property(DIRECTORY "${entt_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL ON)
