# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# An agent of the world played by a network: trained by ppokit-run, or frozen.
add_library(AirspaceBindings STATIC
    data/external_training.hpp
    data/network_policy.hpp
    data/network_policy.cpp
    data/prodagent.hpp
    data/trainingagent.hpp
    data/trainingagent_def.hpp)
add_library(Airspace::Bindings ALIAS AirspaceBindings)
target_include_directories(AirspaceBindings PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(AirspaceBindings PUBLIC Framework::Agents Framework::Settings PRIVATE PPOKit::Network PPOKit::Schema)
# A frozen agent plays the best model of RLMission: it opens the network.json of that project,
# which names the Visualiseur, and a build of BlueDefense only must have that library too.
add_dependencies(AirspaceBindings airspace_visualiser)

if (PPO_BUILD_CORE_TESTS)
    add_subdirectory(tests)
endif()
