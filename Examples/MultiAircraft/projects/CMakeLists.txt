# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Its dynamic range block needs a PPOStudio newer than PPOSTUDIO_VERSION.
ppo_install_project(PROJECT Fleet TARGETS fleet_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
# A BEST without a LATEST: the training starts from the T6 of FlightControl3D (docs/multiaircraft/README.md).
ppo_test_published_models(Fleet scratch)
