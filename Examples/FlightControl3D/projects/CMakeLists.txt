# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# One network that lands every aircraft.
ppo_install_project(PROJECT Fleet TARGETS flight_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
ppo_test_published_models(Fleet resume)
