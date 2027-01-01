# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_add_test(MultiAircraft_fleet_tests SOURCES fleet_tests.cpp
    LIBRARIES Flight::Mission Flight::Observation PPOKit::Network
    DEFINITIONS
        FLIGHT_FLEET_LIBRARY="$<TARGET_FILE:fleet_environment>"
        FLIGHT_FLEET_PROJECT="${PPO_TEST_TREE}/Examples/MultiAircraft/projects/Fleet"
    DEPENDS fleet_environment)
