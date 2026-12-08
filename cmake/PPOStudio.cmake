# PPOStudio: the PPOKit programs (ppokit-run, ppokit-studio, ppokit-viewer, ppokit-codegen...)
# and SDK the examples build on, from a PPOStudio release published in this repository
# (tags ppostudio-v<version>, assets checked against their SHA-256).
#
#   PPO_PPOSTUDIO_DIR   an installed PPOStudio (the folder holding bin/, include/, lib/), to
#                       use instead of the release, e.g. a local PPOStudio build installed
#                       with cmake --install. Empty: the release package below is downloaded.
#
# After this file: the PPOKit::<Name> libraries, the imported programs under their own names
# (ppokit-run, ppokit_graph_network...), nlohmann_json::nlohmann_json and RLtools::Core, and
# the CMake helpers of PPOKitTask.cmake (ppokit_bind_task_contract, ppokit_register_program...).
set(PPOSTUDIO_VERSION 0.2.0)
set(PPOSTUDIO_SHA256_linux-x64 4fd7b38c47587511702eebc5135e7cbae97d479461e625e35a2d3b1684d94622)
set(PPOSTUDIO_SHA256_windows-x64 b9432659af5adfbb762043f7998bae2d5a0349e1acae81cd517a075923493502)

set(PPO_PPOSTUDIO_DIR "" CACHE PATH "Installed PPOStudio to use instead of the release package")

if (PPO_PPOSTUDIO_DIR)
    set(_ppostudio_root "${PPO_PPOSTUDIO_DIR}")
else()
    if (WIN32)
        set(_ppostudio_platform windows-x64)
        set(_ppostudio_archive zip)
    elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_ppostudio_platform linux-x64)
        set(_ppostudio_archive tar.gz)
    else()
        message(FATAL_ERROR "PPOStudio ${PPOSTUDIO_VERSION} is released for Windows x64 and Linux x64; "
            "set PPO_PPOSTUDIO_DIR to an installed PPOStudio")
    endif()
    include(FetchContent)
    FetchContent_Declare(ppostudio
        URL "https://github.com/benoitfragit/PPOTrial/releases/download/ppostudio-v${PPOSTUDIO_VERSION}/ppostudio-${PPOSTUDIO_VERSION}-${_ppostudio_platform}.${_ppostudio_archive}"
        URL_HASH SHA256=${PPOSTUDIO_SHA256_${_ppostudio_platform}}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(ppostudio)
    set(_ppostudio_root "${ppostudio_SOURCE_DIR}")
endif()

# The package and its two dependencies come from the chosen root, also when PPO_PPOSTUDIO_DIR
# changes in an existing build: their cached locations are dropped first.
unset(PPOStudio_DIR CACHE)
unset(nlohmann_json_DIR CACHE)
unset(RLtools_DIR CACHE)
find_package(PPOStudio ${PPOSTUDIO_VERSION} EXACT CONFIG REQUIRED PATHS "${_ppostudio_root}" NO_DEFAULT_PATH)
message(STATUS "PPOStudio ${PPOStudio_VERSION}: ${_ppostudio_root}")
# The installed programs, for the launchers, the workflows and the tests that run them.
set(PPOSTUDIO_BIN_DIR "${_ppostudio_root}/bin")


# The registry of this build (ppokit_write_program_registry) also lists the PPOStudio programs
# and the network library, as the PPOKit build did: the examples' own lookups (e.g. the frozen
# Cloudbreak pilot) find them there.
ppokit_register_program(ppokit_graph_network)
ppokit_register_program(ppokit-run)
if (TARGET ppokit-viewer)
    ppokit_register_program(ppokit-viewer)
endif()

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
