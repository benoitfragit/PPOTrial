# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The shared 3D bricks (Math3D, ObsNorm, World3D, Aircraft3D, Sensors3D, Ballistics, Combat):
# small static libraries without reinforcement learning or PPOKit, for 3D examples.
# An example includes this file once; SharedAircraft3D needs the libJSBSim target, which the
# example fetches itself (pinned version) before including this file.
#
#   ppo_add_shared_bricks_3d(JSBSIM_DATA_ROOT <dir>)
#
# JSBSIM_DATA_ROOT: directory holding aircraft/, engine/ and systems/ of the JSBSim data the
# example copied; the Aircraft3D tests fly these models.
function(ppo_add_shared_bricks_3d)
    cmake_parse_arguments(BRICKS "" "JSBSIM_DATA_ROOT" "" ${ARGN})
    if (TARGET SharedMath3D)
        return()
    endif()
    if (NOT TARGET libJSBSim)
        message(FATAL_ERROR "ppo_add_shared_bricks_3d: fetch JSBSim (target libJSBSim) before the shared 3D bricks")
    endif()
    set(PPO_SHARED_JSBSIM_DATA_ROOT "${BRICKS_JSBSIM_DATA_ROOT}")
    set(shared "${CMAKE_SOURCE_DIR}/Examples/Shared")
    foreach(brick IN ITEMS Math3D ObsNorm World3D Aircraft3D Sensors3D Ballistics Combat)
        add_subdirectory("${shared}/${brick}" "${CMAKE_BINARY_DIR}/Examples/Shared/${brick}")
    endforeach()
endfunction()

# Adds the test program <name> of a shared brick, built from tests/<source> and linked to
# <libraries>. Tests are programs that throw on the first failed check (Testing/check.hpp).
function(ppo_add_shared_brick_test name source)
    if (NOT (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS))
        return()
    endif()
    add_executable(${name} tests/${source})
    target_compile_features(${name} PRIVATE cxx_std_17)
    target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/Examples/Shared/Testing")
    target_link_libraries(${name} PRIVATE ${ARGN})
    add_test(NAME ${name} COMMAND ${name})
endfunction()
