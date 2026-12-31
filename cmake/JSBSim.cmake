# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# JSBSim 1.3.3 (immutable release commit), for FlightControl3D and Cloudbreak, and the data of
# their aircraft in PPO_JSBSIM_DATA_ROOT: T-6, PC-7, and the F-16 under Cloudbreak's name, `jet`.
include(FetchContent)
foreach(option IN ITEMS BUILD_PYTHON_MODULE BUILD_JULIA_PACKAGE BUILD_MATLAB_SFUNCTION BUILD_DOCS BUILD_SHARED_LIBS)
    set(${option} OFF CACHE BOOL "" FORCE)
endforeach()
FetchContent_Declare(jsbsim
    GIT_REPOSITORY https://github.com/JSBSim-Team/jsbsim.git
    GIT_TAG 66f7fafc07fe13e7ede9db20873030fed2881713
    GIT_SUBMODULES "")
FetchContent_MakeAvailable(jsbsim)

set(PPO_JSBSIM_DATA_ROOT "${CMAKE_BINARY_DIR}/resources/jsbsim")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/t6texan2" "${jsbsim_SOURCE_DIR}/aircraft/pc7"
    DESTINATION "${PPO_JSBSIM_DATA_ROOT}/aircraft")
file(REMOVE_RECURSE "${PPO_JSBSIM_DATA_ROOT}/aircraft/jet")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/f16/" DESTINATION "${PPO_JSBSIM_DATA_ROOT}/aircraft/jet")
file(RENAME "${PPO_JSBSIM_DATA_ROOT}/aircraft/jet/f16.xml" "${PPO_JSBSIM_DATA_ROOT}/aircraft/jet/jet.xml")
file(COPY "${jsbsim_SOURCE_DIR}/engine/PT6A-68.xml" "${jsbsim_SOURCE_DIR}/engine/direct.xml"
    "${jsbsim_SOURCE_DIR}/engine/F100-PW-229.xml" DESTINATION "${PPO_JSBSIM_DATA_ROOT}/engine")
file(COPY "${jsbsim_SOURCE_DIR}/systems/GNCUtilities.xml" DESTINATION "${PPO_JSBSIM_DATA_ROOT}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/COPYING" DESTINATION "${PPO_JSBSIM_DATA_ROOT}")
