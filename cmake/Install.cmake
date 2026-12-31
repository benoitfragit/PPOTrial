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

# The tests run on an installation of their own, never on the one where projects are trained:
# <build>/tests holds the projects, installed again by the test PPOTrial_install_projects, and the
# test programs (bin/), which look around themselves for the settings and the models they need.
set(PPO_TEST_TREE "${CMAKE_BINARY_DIR}/tests")
function(ppo_add_install_tests)
    add_test(NAME PPOTrial_install_projects COMMAND "${CMAKE_COMMAND}" -DBUILD=${CMAKE_BINARY_DIR} -DCONFIG=$<CONFIG>
        -DTREE=${PPO_TEST_TREE} -P "${CMAKE_SOURCE_DIR}/tests/install_test_tree.cmake")
    set_tests_properties(PPOTrial_install_projects PROPERTIES FIXTURES_SETUP ppo_projects_installed)
    # What was trained or changed in a copy stays (InstallFiles.cmake).
    add_test(NAME PPOTrial_install_files COMMAND "${CMAKE_COMMAND}" -DWORK=${PPO_TEST_TREE}/work/install_files
        -P "${CMAKE_SOURCE_DIR}/tests/install_files_tests.cmake")
endfunction()

# ppo_requires_installed_projects(<test>...): these tests run after PPOTrial_install_projects.
function(ppo_requires_installed_projects)
    set_tests_properties(${ARGN} PROPERTIES FIXTURES_REQUIRED ppo_projects_installed)
endfunction()
