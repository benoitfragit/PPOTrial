# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.15)
project(Mission LANGUAGES CXX)

# RLMission agent: production policy from the PPOKit graph,
# training on the PPOKit graph of task.json and graph.json.
add_library(${PROJECT_NAME} STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/missionlayout.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/targetselector.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/missiontrackfilter.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/targetselector.cpp)

target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(${PROJECT_NAME}
    PUBLIC GenericEntities AirspaceEntities AirspaceEvaluation EntityInitializer GenericSerializer
        GenericRLBindings)

target_compile_definitions(${PROJECT_NAME} PUBLIC
    RESOURCE_RLMISSIONMODEL_PATH="${CMAKE_SOURCE_DIR}/Examples/Airspace/projects/RLMission/checkpoints"
    RL_MISSION_NETWORK_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
