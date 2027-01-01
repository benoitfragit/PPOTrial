# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Each example depends on Framework and Shared; BlueDefense also flies the Reds of Airspace.
add_subdirectory(Shared)
if (PPO_BUILD_WORLD)
    add_subdirectory(Airspace)
endif()
# Without the world: only the headers of its rules, and their tests.
add_subdirectory(BlueDefense)
if (PPO_BUILD_FLIGHT_CONTROL)
    add_subdirectory(FlightControl3D)
    # The same flights, with one network for several aircraft.
    add_subdirectory(MultiAircraft)
endif()
if (PPO_BUILD_CLOUDBREAK)
    add_subdirectory(Cloudbreak)
endif()
