# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# One aircraft flown by a native JSBSim model: the only code that talks to JSBSim.
add_library(SharedAircraft3D STATIC src/aircraft3d.hpp src/aircraft3d.cpp)
target_compile_features(SharedAircraft3D PUBLIC cxx_std_17)
target_include_directories(SharedAircraft3D PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedAircraft3D PUBLIC SharedMath3D PRIVATE libJSBSim)

ppo_add_shared_brick_test(SharedAircraft3DTests aircraft3d_tests.cpp SharedAircraft3D)
if (TARGET SharedAircraft3DTests)
    target_compile_definitions(SharedAircraft3DTests PRIVATE
        PPO_SHARED_JSBSIM_DATA_ROOT="${PPO_SHARED_JSBSIM_DATA_ROOT}")
endif()
