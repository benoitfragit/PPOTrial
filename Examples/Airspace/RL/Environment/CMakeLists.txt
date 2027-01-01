# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The world of a scenario: its entities and its agents, created by their type.
add_library(AirspaceWorld STATIC
    airspaceexample.hpp
    airspaceexample.cpp
    airspacemeta.hpp
    airspacemeta.cpp)
add_library(Airspace::World ALIAS AirspaceWorld)
target_include_directories(AirspaceWorld PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(AirspaceWorld PUBLIC Airspace::Bindings Framework::World PRIVATE Airspace::Initialization Airspace::Interception
    Airspace::Mission Airspace::Rules Shared::World2D)

# The two environment DLLs of ppokit-run: the same class (airspace_environment.hpp) on two agents.
# RLMission trains and plays on its scenario; RLSNA plays the evaluator's cases.
ppo_add_environment(rlmission_environment TASK "${AIRSPACE_PROJECTS}/RLMission/task.json" SOURCES rlmission_environment.cpp
    LIBRARIES Airspace::World Airspace::Evaluation Airspace::Mission Shared::World2D PPOKit::Core PPOKit::Schema)
ppo_add_environment(rlsna_environment TASK "${AIRSPACE_PROJECTS}/RLSNA/task.json" SOURCES rlsna_environment.cpp
    LIBRARIES Airspace::World Airspace::Evaluation Airspace::Interception Shared::World2D PPOKit::Core PPOKit::Schema)
