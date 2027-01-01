# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# cmake --install <build> fills install/release (install/debug for build/debug), a folder that works
# on its own: it can be moved, and the build folder deleted.
#   bin/, include/, lib/, share/            PPOStudio: the Studio, ppokit-run, the viewer and the SDK
#   Examples/<Example>/projects/<Project>   a copy of each project, with its DLLs in runtime/
#   Examples/Shared/settings                the settings that the 2D projects share
# The projects are trained and changed there, never in the repository: a new installation keeps what
# was changed (InstallFiles.cmake). --component projects leaves PPOStudio out.
get_filename_component(PPO_BUILD_NAME "${CMAKE_BINARY_DIR}" NAME)
# A build folder made before keeps in its cache the default of CMake, or a folder inside itself.
cmake_path(IS_PREFIX CMAKE_BINARY_DIR "${CMAKE_INSTALL_PREFIX}" NORMALIZE PPO_INSTALL_IN_BUILD)
if (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT OR PPO_INSTALL_IN_BUILD
    OR CMAKE_INSTALL_PREFIX MATCHES "/TopPPO$|^/usr/local$")
    set(CMAKE_INSTALL_PREFIX "${CMAKE_SOURCE_DIR}/install/${PPO_BUILD_NAME}" CACHE PATH "Folder of cmake --install" FORCE)
endif()
# Only what changes is listed.
set(CMAKE_INSTALL_MESSAGE LAZY)

# ppo_install_folder(<folder>): a copy of a folder of the repository, at the same place in the installation.
function(ppo_install_folder folder)
    get_filename_component(folder "${folder}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    file(RELATIVE_PATH place "${CMAKE_SOURCE_DIR}" "${folder}")
    install(CODE "include(\"${CMAKE_SOURCE_DIR}/cmake/InstallFiles.cmake\")
ppo_install_files(\"${folder}\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${place}\")" COMPONENT projects)
endfunction()

# ppo_install_project(PROJECT <project folder> TARGETS <environment and component DLLs>... [DATA <folder>])
#     The project is the entry point: project.json names its environment and network libraries
#     (runtime/<name>) and network.json its components, and ppokit-run looks for them there. Its
#     copy receives them in runtime/, with the ppokit_graph_network of PPOStudio and DATA, a folder
#     of the build that the DLLs read. The target project_dlls compiles the DLLs of every project.
#     OPTIONAL: a build that compiled only some of the DLLs (e.g. --target blue_environment
#     blue_visualiser) installs those.
function(ppo_install_project)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "PROJECT;DATA" "TARGETS")
    get_filename_component(folder "${ARG_PROJECT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    file(RELATIVE_PATH place "${CMAKE_SOURCE_DIR}" "${folder}")
    if (NOT TARGET project_dlls)
        add_custom_target(project_dlls)
    endif()
    add_dependencies(project_dlls ${ARG_TARGETS})
    ppo_install_folder("${folder}")
    install(TARGETS ${ARG_TARGETS} COMPONENT projects OPTIONAL
        RUNTIME DESTINATION "${place}/runtime" LIBRARY DESTINATION "${place}/runtime")
    install(FILES "$<TARGET_FILE:ppokit_graph_network>" DESTINATION "${place}/runtime" COMPONENT projects)
    if (ARG_DATA)
        install(DIRECTORY "${CMAKE_BINARY_DIR}/${ARG_DATA}/" DESTINATION "${place}/runtime/${ARG_DATA}"
            COMPONENT projects MESSAGE_NEVER)
    endif()
endfunction()

# ppo_place_tools(<program>...): the command-line tools of Examples/<Example>/Tools, in <build>/Examples/<Example>.
function(ppo_place_tools)
    cmake_path(GET CMAKE_CURRENT_BINARY_DIR PARENT_PATH folder)
    set_target_properties(${ARGN} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${folder}")
endfunction()

# ppo_test_published_models(<project folder> resume|scratch)
#     The versioned models of a project load and decide (tests/published_models_tests.cpp); `resume`: its LATEST also
#     goes on training. Nothing without PPO_BUILD_CORE_TESTS.
function(ppo_test_published_models folder mode)
    if (NOT PPO_BUILD_CORE_TESTS)
        return()
    endif()
    get_filename_component(project "${folder}" NAME)
    file(RELATIVE_PATH place "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/${folder}")
    ppo_add_command_test(PPOKitPublishedModels_${project} COMMAND PPOKitPublishedModelsTests
        "${PPO_TEST_TREE}/${place}" "${PPO_TEST_TREE}/work/published_models_${project}" ${mode})
endfunction()
