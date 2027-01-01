# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The FlightControl3D Visualiseur: an observer block of network.json and a 3D view for ppokit-viewer.
# It decodes the world row with the example's own types and geometry.
ppo_add_visualiser(flight_visualiser SOURCES flight_visualiser.cpp
    LIBRARIES Flight::Mission Flight::Observation PPOKit::Core)
