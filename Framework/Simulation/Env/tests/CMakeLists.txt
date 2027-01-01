# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_add_test(ScenarioConfigurationTests SOURCES scenario_config_tests.cpp LIBRARIES Framework::World)
# The world driven step by step from the caller's thread, as the environment DLLs do.
ppo_add_test(EnvironmentSteppingTests SOURCES stepping_tests.cpp LIBRARIES Framework::World)
