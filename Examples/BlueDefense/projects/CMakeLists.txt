# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_install_project(PROJECT BluePatrol TARGETS blue_environment blue_visualiser)
ppo_test_published_models(BluePatrol resume)
