# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The groups of task.json from the point of view of a camp.
add_library(CloudbreakObservation STATIC
    observation.hpp
    observation.cpp)
add_library(Cloudbreak::Observation ALIAS CloudbreakObservation)
target_include_directories(CloudbreakObservation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakObservation PUBLIC Cloudbreak::Game Cloudbreak::TaskLayout PRIVATE Cloudbreak::FlightLaws)
