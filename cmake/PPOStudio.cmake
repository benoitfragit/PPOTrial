# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# PPOStudio: the PPOKit programs (ppokit-run, ppokit-studio, ppokit-viewer, ppokit-codegen...)
# and SDK the examples build on. The configure step downloads the SDK that PPOStudio publishes
# (https://benoitfragit.github.io/ppostudio-production/), checks its SHA-256 and unpacks it in
# <build>/ppostudio: the programs are in <build>/ppostudio/bin.
#
#   PPO_PPOSTUDIO_DIR   an installed PPOStudio (the folder holding bin/, include/, lib/), to
#                       use instead of the download, e.g. a local PPOStudio build installed
#                       with cmake --install.
#   PPO_PPOSTUDIO_PACKAGES
#                       where the archives are: the address of the release, or a folder.
#
# After this file: the PPOKit::<Name> libraries, the imported programs under their own names
# (ppokit-run, ppokit_graph_network...) and nlohmann_json::nlohmann_json, and
# the CMake helpers of PPOKitTask.cmake (ppokit_bind_task_contract, ppokit_register_program...).
set(PPOSTUDIO_VERSION 2.10.0)
# SHA-256 of ppostudio-sdk-<version>-<system>-x64-<configuration>, from the catalog of the site.
set(PPOSTUDIO_SHA256_windows_release 80601be8ece5ff0c9445239c5217c0c5ea193fb17c97b130b6c3818794660133)
set(PPOSTUDIO_SHA256_windows_debug d14126055936b30a659c8e6f809491f564c6d1bdbd3d263e576ac02ae70290d1)
set(PPOSTUDIO_SHA256_linux_release ae1732b0047c446959c4bc6b9d45b036ad4de171a71f62aeffdacb51922cca2b)

set(PPO_PPOSTUDIO_DIR "" CACHE PATH "Installed PPOStudio to use instead of the published SDK")
set(PPO_PPOSTUDIO_PACKAGES "" CACHE STRING "Address or folder of the PPOStudio archives (empty: its release)")

# ppo_fetch_ppostudio(<system> <configuration> <folder>): one SDK archive, unpacked in <folder>.
function(ppo_fetch_ppostudio system configuration folder)
    set(extension tar.gz)
    if (system STREQUAL "windows")
        set(extension zip)
    endif()
    set(packages "${PPO_PPOSTUDIO_PACKAGES}")
    if (packages AND NOT packages MATCHES "://")
        # A folder, also given as a relative or a Windows path.
        file(TO_CMAKE_PATH "${packages}" packages)
        get_filename_component(packages "${packages}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    elseif (NOT packages)
        set(packages "https://github.com/benoitfragit/ppostudio-production/releases/download/v${PPOSTUDIO_VERSION}")
    endif()
    include(FetchContent)
    FetchContent_Declare(ppostudio_${configuration}
        URL "${packages}/ppostudio-sdk-${PPOSTUDIO_VERSION}-${system}-x64-${configuration}.${extension}"
        URL_HASH "SHA256=${PPOSTUDIO_SHA256_${system}_${configuration}}"
        DOWNLOAD_EXTRACT_TIMESTAMP FALSE
        SOURCE_DIR "${folder}")
    # An archive has no CMakeLists.txt: this unpacks it and adds nothing to the build.
    FetchContent_MakeAvailable(ppostudio_${configuration})
endfunction()

if (PPO_PPOSTUDIO_DIR)
    set(_ppostudio_root "${PPO_PPOSTUDIO_DIR}")
else()
    if (NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
        OR CMAKE_GENERATOR_PLATFORM MATCHES "ARM" OR NOT (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
        message(FATAL_ERROR "PPOTrial downloads PPOStudio for Windows and Linux x64 only: "
            "give an installed PPOStudio with PPO_PPOSTUDIO_DIR")
    endif()
    set(_ppostudio_root "${CMAKE_BINARY_DIR}/ppostudio")
    if (WIN32)
        ppo_fetch_ppostudio(windows release "${_ppostudio_root}")
        # Visual C++ cannot link Release libraries into a Debug program: the Debug ones join them
        # (their names end in "d"). The programs stay the Release ones, which run much faster and
        # load Debug libraries of a project as well: they meet through C interfaces.
        if ("Debug" IN_LIST CMAKE_CONFIGURATION_TYPES OR CMAKE_BUILD_TYPE STREQUAL "Debug")
            set(_ppostudio_debug "${CMAKE_BINARY_DIR}/ppostudio-debug")
            ppo_fetch_ppostudio(windows debug "${_ppostudio_debug}")
            file(GLOB _ppostudio_libraries "${_ppostudio_debug}/lib/*.lib")
            file(COPY ${_ppostudio_libraries} DESTINATION "${_ppostudio_root}/lib")
            file(COPY "${_ppostudio_debug}/lib/cmake/PPOStudio/PPOStudioTargets-debug.cmake"
                DESTINATION "${_ppostudio_root}/lib/cmake/PPOStudio")
        endif()
    else()
        # GCC and Clang link the same libraries into a Debug and a Release program.
        ppo_fetch_ppostudio(linux release "${_ppostudio_root}")
    endif()
endif()

# The other optimised configurations of Visual Studio link the Release libraries, never the Debug ones.
if (MSVC)
    set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release)
    set(CMAKE_MAP_IMPORTED_CONFIG_MINSIZEREL Release)
endif()
# The package and its dependency come from the chosen root, also when PPO_PPOSTUDIO_DIR
# changes in an existing build: their cached locations are dropped first.
unset(PPOStudio_DIR CACHE)
unset(nlohmann_json_DIR CACHE)
find_package(PPOStudio CONFIG REQUIRED PATHS "${_ppostudio_root}" NO_DEFAULT_PATH)
message(STATUS "PPOStudio ${PPOStudio_VERSION}: ${_ppostudio_root}")

if (NOT TARGET PPOKit::Core OR NOT TARGET ppokit-run OR NOT TARGET ppokit_graph_network
    OR NOT COMMAND ppokit_bind_task_contract)
    message(FATAL_ERROR "PPOStudio does not expose the PPOKit CMake contract required by PPOTrial")
endif()

# The registry of this build (ppokit_write_program_registry) also lists the PPOStudio programs
# and the network library: the examples' own lookups (e.g. the frozen Cloudbreak pilot) find them there.
ppokit_register_program(ppokit_graph_network)
ppokit_register_program(ppokit-run)
if (TARGET ppokit-viewer)
    ppokit_register_program(ppokit-viewer)
endif()

# ppo_install_project(PROJECT <project folder> TARGETS <environment and component DLLs>...)
#     The project is the entry point: project.json names its environment and network libraries
#     (runtime/<name>) and network.json its components, and ppokit-run looks for them there.
#     cmake --install <build> --component projects copies the project's DLLs in its runtime/,
#     with the ppokit_graph_network of PPOStudio (git ignores them). The target project_dlls
#     compiles the DLLs of every project. OPTIONAL: a build that compiled only some of the DLLs
#     (e.g. --target blue_environment blue_visualiser) installs those.
function(ppo_install_project)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "PROJECT" "TARGETS")
    get_filename_component(folder "${ARG_PROJECT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if (NOT TARGET project_dlls)
        add_custom_target(project_dlls)
    endif()
    add_dependencies(project_dlls ${ARG_TARGETS})
    install(TARGETS ${ARG_TARGETS} COMPONENT projects OPTIONAL
        RUNTIME DESTINATION "${folder}/runtime" LIBRARY DESTINATION "${folder}/runtime")
    install(FILES "$<TARGET_FILE:ppokit_graph_network>" DESTINATION "${folder}/runtime" COMPONENT projects)
endfunction()

# ppo_requires_installed_projects(<test>...)
#     Tests that open the repository's projects (ppokit-run, the network and environment ABIs)
#     run after the test PPOTrial_install_projects, which installs their DLLs in their runtime/.
function(ppo_requires_installed_projects)
    set_tests_properties(${ARGN} PROPERTIES FIXTURES_REQUIRED ppo_projects_installed)
endfunction()

# ppo_add_install_test(): the test PPOTrial_install_projects, once, in the root folder.
function(ppo_add_install_test)
    add_test(NAME PPOTrial_install_projects
        COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}" --config $<CONFIG> --component projects)
    set_tests_properties(PPOTrial_install_projects PROPERTIES FIXTURES_SETUP ppo_projects_installed)
endfunction()

# ppo_add_environment(<name> TASK <task.json> [HEADER <layout.hpp>] SOURCES <file>... LIBRARIES <target>...)
#     The environment DLL of a project for ppokit-run, bound to the contract of its task.json.
function(ppo_add_environment name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "TASK;HEADER" "SOURCES;LIBRARIES")
    add_library(${name} SHARED ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE ${ARG_LIBRARIES})
    set_target_properties(${name} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
    if (ARG_HEADER)
        set(ARG_HEADER HEADER ${ARG_HEADER})
    endif()
    ppokit_bind_task_contract(TARGET ${name} TASK ${ARG_TASK} ${ARG_HEADER})
    ppokit_register_program(${name})
endfunction()

# ppo_add_visualiser(<name> SOURCES <file>... [LIBRARIES <target>...])
#     The Visualiseur of an example: an observer block of network.json and a view for ppokit-viewer.
function(ppo_add_visualiser name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "SOURCES;LIBRARIES")
    add_library(${name} MODULE ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE ${ARG_LIBRARIES} PPOKit::ComponentSdk PPOKit::Live)
    set_target_properties(${name} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
    ppokit_register_program(${name})
endfunction()

# ppo_add_test(<name> <source> <library>...)
#     A test program, with the helpers of Examples/Shared/Testing (check.hpp, end_to_end.hpp, recording_canvas.hpp).
#     Nothing without PPO_BUILD_CORE_TESTS.
function(ppo_add_test name source)
    if (NOT PPO_BUILD_CORE_TESTS)
        return()
    endif()
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/Examples/Shared/Testing")
    target_compile_definitions(${name} PRIVATE PPOKIT_RUN="$<TARGET_FILE:ppokit-run>")
    target_link_libraries(${name} PRIVATE ${ARGN})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

# ppo_test_published_models(<project folder> resume|scratch <its DLLs>...)
#     The versioned models of a project load and decide; `resume`: its LATEST also goes on training.
function(ppo_test_published_models folder mode)
    if (NOT TARGET PPOKitPublishedModelsTests)
        return()
    endif()
    get_filename_component(project "${folder}" NAME)
    add_dependencies(PPOKitPublishedModelsTests ${ARGN})
    add_test(NAME PPOKitPublishedModels_${project} COMMAND PPOKitPublishedModelsTests
        "${CMAKE_CURRENT_SOURCE_DIR}/${folder}" "${CMAKE_CURRENT_BINARY_DIR}/published_models_${project}" ${mode})
    ppo_requires_installed_projects(PPOKitPublishedModels_${project})
endfunction()
