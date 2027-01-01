# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_add_test(SettingsObjectTests SOURCES settings_object_tests.cpp LIBRARIES Framework::Settings)
if (PPO_BUILD_WORLD)
    ppo_add_test(TrainingSettingsTests SOURCES training_settings_tests.cpp LIBRARIES Framework::Settings)
endif()
