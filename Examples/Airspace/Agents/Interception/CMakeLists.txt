# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.15)
project(Interception LANGUAGES CXX)

# RLSNA agent: its task, networks and weights are those of the project projects/RLSNA.
add_library(${PROJECT_NAME} STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/interception.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/interception.cpp)

target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(${PROJECT_NAME}
    PUBLIC GenericEntities AirspaceEntities GenericEnv AirspaceEvaluation EntityInitializer GenericSerializer
        GenericRLBindings)

target_compile_definitions(${PROJECT_NAME} PUBLIC
    RLSNA_PROJECT="${CMAKE_SOURCE_DIR}/Examples/Airspace/projects/RLSNA")
