# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# PPOStudio: the PPOKit programs (ppokit-run, ppokit-studio, ppokit-viewer, ppokit-codegen...)
# and SDK the examples build on. FetchContent builds the selected PPOStudio release by default.
# PPO_PPOSTUDIO_SOURCE_REF can override the pinned Git tag.
#
#   PPO_PPOSTUDIO_DIR   an installed PPOStudio (the folder holding bin/, include/, lib/), to
#                       use instead of FetchContent, e.g. a local PPOStudio build installed
#                       with cmake --install. Needs an empty PPO_PPOSTUDIO_SOURCE_REF.
#   PPO_PPOSTUDIO_SOURCE_REF
#                       a PPOStudio Git reference built through FetchContent. HEAD
#                       follows the upstream default branch.
#
# After this file: the PPOKit::<Name> libraries, the imported programs under their own names
# (ppokit-run, ppokit_graph_network...), nlohmann_json::nlohmann_json and RLtools::Core, and
# the CMake helpers of PPOKitTask.cmake (ppokit_bind_task_contract, ppokit_register_program...).
set(PPO_PPOSTUDIO_DIR "" CACHE PATH "Installed PPOStudio to use instead of building a Git reference")
set(PPO_PPOSTUDIO_SOURCE_REF "v1.2.0" CACHE STRING
    "PPOStudio Git reference to build with FetchContent")

if (PPO_PPOSTUDIO_DIR AND PPO_PPOSTUDIO_SOURCE_REF)
    message(FATAL_ERROR "PPO_PPOSTUDIO_DIR and PPO_PPOSTUDIO_SOURCE_REF are mutually exclusive")
endif()

set(_ppostudio_from_source FALSE)
if (PPO_PPOSTUDIO_SOURCE_REF)
    if (CMAKE_VERSION VERSION_LESS 3.24)
        message(FATAL_ERROR "PPOStudio source builds require CMake 3.24 or newer")
    endif()
    set(_ppostudio_from_source TRUE)
    include(FetchContent)
    # PPOTrial only needs the SDK and its programs. Desktop follows PPOTrial's own build;
    # PPOStudio's tests, documentation and example games belong to its upstream build.
    set(PPOSTUDIO_BUILD_DESKTOP ${PPO_BUILD_DESKTOP} CACHE BOOL "" FORCE)
    set(PPOSTUDIO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(PPOSTUDIO_BUILD_GAMES OFF CACHE BOOL "" FORCE)
    set(PPOSTUDIO_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(_ppostudio_git_tag "${PPO_PPOSTUDIO_SOURCE_REF}")
    if (PPO_PPOSTUDIO_SOURCE_REF STREQUAL "HEAD")
        # A literal detached HEAD would not advance on the next configure. Track the upstream
        # default branch while keeping HEAD as the short user-facing choice.
        set(_ppostudio_git_tag main)
    endif()
    # Keep the existing build directory used by the launchers and Cloudbreak packaging.
    FetchContent_Declare(PPOStudio
        SOURCE_DIR "${FETCHCONTENT_BASE_DIR}/ppostudio_source-src"
        BINARY_DIR "${FETCHCONTENT_BASE_DIR}/ppostudio_source-build"
        GIT_REPOSITORY https://github.com/benoitfragit/PPOStudio.git
        GIT_TAG "${_ppostudio_git_tag}"
        GIT_SHALLOW TRUE
        GIT_PROGRESS TRUE
        OVERRIDE_FIND_PACKAGE)
    find_package(PPOStudio CONFIG REQUIRED)
    set(PPOSTUDIO_BIN_DIR "$<TARGET_FILE_DIR:ppokit-run>")
    message(STATUS "PPOStudio from Git reference ${PPO_PPOSTUDIO_SOURCE_REF}")
elseif (PPO_PPOSTUDIO_DIR)
    set(_ppostudio_root "${PPO_PPOSTUDIO_DIR}")
else()
    message(FATAL_ERROR "PPOStudio: set PPO_PPOSTUDIO_SOURCE_REF to a Git reference to build, or "
        "PPO_PPOSTUDIO_DIR to an installed PPOStudio")
endif()

if (NOT _ppostudio_from_source)
    # The package and its two dependencies come from the chosen root, also when
    # PPO_PPOSTUDIO_DIR changes in an existing build: their cached locations are dropped first.
    unset(PPOStudio_DIR CACHE)
    unset(nlohmann_json_DIR CACHE)
    unset(RLtools_DIR CACHE)
    find_package(PPOStudio CONFIG REQUIRED PATHS "${_ppostudio_root}" NO_DEFAULT_PATH)
    message(STATUS "PPOStudio ${PPOStudio_VERSION}: ${_ppostudio_root}")
    # The installed programs, for the launchers, the workflows and the tests that run them.
    set(PPOSTUDIO_BIN_DIR "${_ppostudio_root}/bin")
endif()

if (NOT TARGET PPOKit::Core OR NOT TARGET ppokit-run OR NOT TARGET ppokit_graph_network
    OR NOT COMMAND ppokit_bind_task_contract)
    message(FATAL_ERROR "PPOStudio does not expose the PPOKit CMake contract required by PPOTrial")
endif()

# The registry of this build (ppokit_write_program_registry) also lists the PPOStudio programs
# and the network library, as the PPOKit build did: the examples' own lookups (e.g. the frozen
# Cloudbreak pilot) find them there.
# A source build registers its own programs. An installed package only imports them, so
# PPOTrial adds them to the registry it writes at the end of its root CMakeLists.txt.
if (NOT _ppostudio_from_source)
    ppokit_register_program(ppokit_graph_network)
    ppokit_register_program(ppokit-run)
    if (TARGET ppokit-viewer)
        ppokit_register_program(ppokit-viewer)
    endif()
endif()

# ppo_write_program_registry(): finishes the program registry once all PPOTrial targets exist.
# A source PPOStudio already generated its registry from the same build and a second
# file(GENERATE) for that path is invalid. In that mode, project DLLs are resolved beside each
# installed project, which is also the normal package-mode runtime layout.
function(ppo_write_program_registry)
    if (NOT _ppostudio_from_source)
        ppokit_write_program_registry()
    endif()
endfunction()

# ppo_install_beside_project(PROJECT <project folder> TARGETS <environment and component DLLs>...)
#     The project is the entry point: project.json names its environment and network libraries
#     and network.json its components, and ppokit-run looks for them in the project folder.
#     cmake --install <build> --component projects copies the project's DLLs there, with the
#     ppokit_graph_network of PPOStudio (git ignores them). OPTIONAL: a build that compiled only
#     some of the DLLs (e.g. --target blue_environment blue_visualiser) installs those.
function(ppo_install_beside_project)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "PROJECT" "TARGETS")
    get_filename_component(folder "${ARG_PROJECT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    install(TARGETS ${ARG_TARGETS} COMPONENT projects OPTIONAL
        RUNTIME DESTINATION "${folder}" LIBRARY DESTINATION "${folder}")
    install(FILES "$<TARGET_FILE:ppokit_graph_network>" DESTINATION "${folder}" COMPONENT projects)
endfunction()

# ppo_requires_installed_projects(<test>...)
#     Tests that open the repository's projects (ppokit-run, the network and environment ABIs)
#     run after the test PPOTrial_install_projects, which installs their DLLs beside them.
function(ppo_requires_installed_projects)
    set_tests_properties(${ARGN} PROPERTIES FIXTURES_REQUIRED ppo_projects_installed)
endfunction()

# ppo_add_install_test(): the test PPOTrial_install_projects, once, in the root folder.
function(ppo_add_install_test)
    add_test(NAME PPOTrial_install_projects
        COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}" --config $<CONFIG> --component projects)
    set_tests_properties(PPOTrial_install_projects PROPERTIES FIXTURES_SETUP ppo_projects_installed)
endfunction()
