# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.15)
project(Mission LANGUAGES CXX)

# RLMission agent: its task, networks and weights are those of the project projects/RLMission.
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
    RLMISSION_PROJECT="${CMAKE_SOURCE_DIR}/Examples/Airspace/projects/RLMission")
