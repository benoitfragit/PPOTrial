# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The reference pilot: the flight laws that turn a flight goal into control actions.
add_library(CloudbreakFlightLaws STATIC
    flight_laws.hpp
    flight_laws.cpp)
add_library(Cloudbreak::FlightLaws ALIAS CloudbreakFlightLaws)
target_include_directories(CloudbreakFlightLaws PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakFlightLaws PUBLIC Cloudbreak::Game)
