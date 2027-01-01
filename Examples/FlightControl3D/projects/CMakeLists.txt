# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_install_project(PROJECT T6 TARGETS flight_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
ppo_install_project(PROJECT PC7 TARGETS flight_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
# One network for both aircraft. Its dynamic range block needs a PPOStudio newer than PPOSTUDIO_VERSION.
ppo_install_project(PROJECT Trainers TARGETS trainers_environment flight_visualiser DATA "${PPO_JSBSIM_DATA_ROOT}")
ppo_test_published_models(T6 resume)
# PC7 has a published historical actor but no committed resumable LATEST.
ppo_test_published_models(PC7 scratch)
# A BEST without a LATEST: the training starts from the T6 (docs/flightcontrol3d/README.md, chapter 14).
ppo_test_published_models(Trainers scratch)
