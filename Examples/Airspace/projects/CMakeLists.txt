# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_install_project(PROJECT RLMission TARGETS rlmission_environment airspace_visualiser)
ppo_install_project(PROJECT RLSNA TARGETS rlsna_environment airspace_visualiser)
ppo_test_published_models(RLMission resume)
ppo_test_published_models(RLSNA resume)
