# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# JSBSim 1.3.3 (immutable release commit), for FlightControl3D and Cloudbreak, and the data of
# their aircraft: the six of FlightControl3D, and the F-16 under Cloudbreak's name, `jet`.
include(FetchContent)
# Variables of this build, not entries of the cache of the user.
foreach(option IN ITEMS BUILD_PYTHON_MODULE BUILD_JULIA_PACKAGE BUILD_MATLAB_SFUNCTION BUILD_DOCS BUILD_SHARED_LIBS)
    set(${option} OFF)
endforeach()
FetchContent_Declare(jsbsim
    GIT_REPOSITORY https://github.com/JSBSim-Team/jsbsim.git
    GIT_TAG 66f7fafc07fe13e7ede9db20873030fed2881713
    GIT_SUBMODULES "")
FetchContent_MakeAvailable(jsbsim)
# Only its library, for the targets that link it: neither its programs nor its installation.
set_property(DIRECTORY "${jsbsim_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL ON)
# Its headers are not ours: no warning about them.
get_target_property(jsbsim_headers libJSBSim INTERFACE_INCLUDE_DIRECTORIES)
set_target_properties(libJSBSim PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${jsbsim_headers}")

# The code looks for these data around itself (Examples/Shared/Files): a project has them in its
# runtime/ (ppo_install_project, DATA), a program of the build folder in the build folder.
set(PPO_JSBSIM_DATA_ROOT "resources/jsbsim")
set(jsbsim_data "${CMAKE_BINARY_DIR}/${PPO_JSBSIM_DATA_ROOT}")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/t6texan2" "${jsbsim_SOURCE_DIR}/aircraft/pc7"
    "${jsbsim_SOURCE_DIR}/aircraft/c172p" "${jsbsim_SOURCE_DIR}/aircraft/A4" "${jsbsim_SOURCE_DIR}/aircraft/T37"
    "${jsbsim_SOURCE_DIR}/aircraft/OV10"
    DESTINATION "${jsbsim_data}/aircraft")
file(REMOVE_RECURSE "${jsbsim_data}/aircraft/jet")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/f16/" DESTINATION "${jsbsim_data}/aircraft/jet")
file(RENAME "${jsbsim_data}/aircraft/jet/f16.xml" "${jsbsim_data}/aircraft/jet/jet.xml")
file(COPY "${jsbsim_SOURCE_DIR}/engine/PT6A-68.xml" "${jsbsim_SOURCE_DIR}/engine/direct.xml"
    "${jsbsim_SOURCE_DIR}/engine/F100-PW-229.xml" "${jsbsim_SOURCE_DIR}/engine/eng_io320.xml"
    "${jsbsim_SOURCE_DIR}/engine/prop_75in2f.xml" "${jsbsim_SOURCE_DIR}/engine/J52.xml"
    "${jsbsim_SOURCE_DIR}/engine/J69-T25.xml" "${jsbsim_SOURCE_DIR}/engine/T76.xml" DESTINATION "${jsbsim_data}/engine")
file(COPY "${jsbsim_SOURCE_DIR}/systems/GNCUtilities.xml" DESTINATION "${jsbsim_data}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/COPYING" DESTINATION "${jsbsim_data}")
