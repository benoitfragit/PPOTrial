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
set(PPOSTUDIO_VERSION 0.1.0)
set(PPOSTUDIO_SHA256_linux-x64 0a51676a102d20801bd5f734b5f4ef901683b52a30a06d1612ccaca8753499ea)
set(PPOSTUDIO_SHA256_windows-x64 4932044faeae9b86201e5f1a077e02c1eeb5034e54f2cad9689570395813d172)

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
# the projects name, as the PPOKit build did: ppokit-run, ppokit_graph_network, ppokit-viewer.
ppokit_register_program(ppokit_graph_network)
ppokit_register_program(ppokit-run)
if (TARGET ppokit-viewer)
    ppokit_register_program(ppokit-viewer)
endif()

# ppo_write_program_registry()
#     Called once at the end of the configuration: writes this build's registry
#     (<build>/ppokit_programs_<config>.txt), and CTest runs every test with the environment
#     variable PPOKIT_PROGRAM_REGISTRY naming it, so that the installed ppokit-run,
#     ppokit_graph_network and ppokit-artifact find the DLLs of the examples by name. The
#     launchers (.bat) and the workflows set it the same way.
function(ppo_write_program_registry)
    ppokit_write_program_registry()
    # Read by CTest before the tests of every directory; the configuration is ctest -C, or
    # the build type of a single-configuration generator.
    set(prelude "${CMAKE_BINARY_DIR}/ppokit_programs_ctest.cmake")
    file(WRITE "${prelude}"
        "if (CTEST_CONFIGURATION_TYPE)\n"
        "    set(ENV{PPOKIT_PROGRAM_REGISTRY} \"${CMAKE_BINARY_DIR}/ppokit_programs_\${CTEST_CONFIGURATION_TYPE}.txt\")\n"
        "else()\n"
        "    set(ENV{PPOKIT_PROGRAM_REGISTRY} \"${CMAKE_BINARY_DIR}/ppokit_programs_${CMAKE_BUILD_TYPE}.txt\")\n"
        "endif()\n")
    set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY TEST_INCLUDE_FILES "${prelude}")
endfunction()
