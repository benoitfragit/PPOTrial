# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The Cloudbreak Visualiseur: an observer block of network.json and a 3D view for ppokit-viewer.
ppo_add_visualiser(cloudbreak_visualiser SOURCES cloudbreak_visualiser.cpp LIBRARIES Cloudbreak::WorldPorts)
