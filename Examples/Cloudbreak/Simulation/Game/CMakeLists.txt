# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The rules and the settings of the game, without learner, observation or reward.
add_library(CloudbreakGame STATIC
    capacities.hpp
    combat_rules.hpp
    combat_rules.cpp
    config_reader.hpp
    config_reader.cpp
    game.hpp
    game.cpp
    missile_rules.hpp
    missile_rules.cpp
    racetrack.hpp
    racetrack.cpp
    rules.hpp
    rules.cpp
    settings.hpp
    settings.cpp
    stage.hpp
    stage.cpp
    state.hpp
    threat.hpp
    threat.cpp)
add_library(Cloudbreak::Game ALIAS CloudbreakGame)
target_include_directories(CloudbreakGame PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakGame PUBLIC Shared::Math3D Shared::World3D Shared::Aircraft3D Shared::Sensors3D Shared::Ballistics
    Shared::ObsNorm nlohmann_json::nlohmann_json PRIVATE Shared::Combat)
