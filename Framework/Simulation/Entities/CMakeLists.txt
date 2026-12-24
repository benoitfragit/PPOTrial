# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
cmake_minimum_required(VERSION 3.15)
project(GenericEntities LANGUAGES CXX)

add_library(${PROJECT_NAME}
	STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/data/baseentity.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/data/entity.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/data/entityruntime.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/data/interface.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/data/entitytypes.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/data/components.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/data/utils.hpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/entity.cpp)

target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/data)

# PPOLayout carries the folders of the shared world and of each example.
target_link_libraries(${PROJECT_NAME} PUBLIC GenericSerializer EnTT::EnTT PPOLayout)

add_dependencies(${PROJECT_NAME} GenericSerializer)