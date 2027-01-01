# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
ppo_add_test(SharedAircraft3DTests SOURCES aircraft3d_tests.cpp LIBRARIES Shared::Aircraft3D
    DEFINITIONS PPO_JSBSIM_DATA_ROOT="${PPO_JSBSIM_DATA_ROOT}")
