# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# How the tests are declared, in the tests/ folder of what they test. Included with PPO_BUILD_CORE_TESTS only.
#
# They run on an installation of their own, never on the one where projects are trained: <build>/tests holds
# the projects, installed again by the test PPOTrial_install_projects (tests/CMakeLists.txt), and the test
# programs (bin/), which look around themselves for the settings and the models they need.
set(PPO_TEST_TREE "${CMAKE_BINARY_DIR}/tests")
set(PPO_TEST_TIMEOUT 1500 CACHE STRING "Seconds after which a test that names no limit of its own is stopped")

# ppo_add_command_test(<name> COMMAND <command>... [TIMEOUT <seconds>] [PASS <regex>] [WITHOUT_PROJECTS])
#     A test that runs a command, after the installation of the projects unless WITHOUT_PROJECTS. Its label is the
#     example whose folder declares it (ctest -L Cloudbreak). PASS: what the output must hold.
function(ppo_add_command_test name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "WITHOUT_PROJECTS" "TIMEOUT;PASS" "COMMAND")
    if (ARG_UNPARSED_ARGUMENTS OR NOT ARG_COMMAND)
        message(FATAL_ERROR "ppo_add_command_test(${name}): COMMAND is required; not understood: ${ARG_UNPARSED_ARGUMENTS}")
    endif()
    if (NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT "${PPO_TEST_TIMEOUT}")
    endif()
    file(RELATIVE_PATH label "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    string(REGEX REPLACE "^Examples/" "" label "${label}")
    string(REGEX REPLACE "/.*" "" label "${label}")
    add_test(NAME ${name} COMMAND ${ARG_COMMAND})
    set_tests_properties(${name} PROPERTIES LABELS "${label}" TIMEOUT "${ARG_TIMEOUT}")
    if (NOT ARG_WITHOUT_PROJECTS)
        set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED ppo_projects_installed)
    endif()
    if (DEFINED ARG_PASS)
        set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${ARG_PASS}")
    endif()
endfunction()

# ppo_add_test(<name> SOURCES <file>... [LIBRARIES <target>...] [DEFINITIONS <definition>...] [DEPENDS <target>...]
#              [TIMEOUT <seconds>])
#     A test program, with the helpers and the paths of Shared::Testing, and the test of the same name that runs it.
#     DEPENDS: the programs and the DLLs that it starts or loads, which no link names.
function(ppo_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "TIMEOUT" "SOURCES;LIBRARIES;DEFINITIONS;DEPENDS")
    if (ARG_UNPARSED_ARGUMENTS OR NOT ARG_SOURCES)
        message(FATAL_ERROR "ppo_add_test(${name}): SOURCES is required; not understood: ${ARG_UNPARSED_ARGUMENTS}")
    endif()
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE ${ARG_LIBRARIES} Shared::Testing)
    target_compile_definitions(${name} PRIVATE ${ARG_DEFINITIONS})
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PPO_TEST_TREE}/bin")
    if (ARG_DEPENDS)
        add_dependencies(${name} ${ARG_DEPENDS})
    endif()
    ppo_add_command_test(${name} COMMAND ${name} TIMEOUT "${ARG_TIMEOUT}")
endfunction()
