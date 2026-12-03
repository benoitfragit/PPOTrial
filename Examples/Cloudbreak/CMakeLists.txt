# Cloudbreak: a 3D arcade air-combat game on JSBSim dynamics, driven by PPOKit only
# (ppokit-run, ppokit-studio, ppokit-viewer). Blues learn with MAPPO; Reds are scripted, then
# played by the frozen blue BEST (self-play). See README.md.
include(FetchContent)

if (NOT TARGET nlohmann_json::nlohmann_json)
    FetchContent_Declare(json GIT_REPOSITORY https://github.com/nlohmann/json.git GIT_TAG v3.12.0)
    FetchContent_MakeAvailable(json)
endif()

# JSBSim 1.3.3, the immutable release commit FlightControl3D pins too. Cloudbreak declares its
# own copy and its own aircraft data, so that neither example depends on the other.
set(BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
set(BUILD_JULIA_PACKAGE OFF CACHE BOOL "" FORCE)
set(BUILD_MATLAB_SFUNCTION OFF CACHE BOOL "" FORCE)
set(BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(jsbsim
    GIT_REPOSITORY https://github.com/JSBSim-Team/jsbsim.git
    GIT_TAG 66f7fafc07fe13e7ede9db20873030fed2881713
    GIT_SUBMODULES "")
FetchContent_MakeAvailable(jsbsim)

set(CLOUDBREAK_JSBSIM_DATA_ROOT "${CMAKE_BINARY_DIR}/resources/Cloudbreak/jsbsim")
file(MAKE_DIRECTORY "${CLOUDBREAK_JSBSIM_DATA_ROOT}/aircraft" "${CLOUDBREAK_JSBSIM_DATA_ROOT}/engine"
    "${CLOUDBREAK_JSBSIM_DATA_ROOT}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/t6texan2" "${jsbsim_SOURCE_DIR}/aircraft/pc7"
    DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}/aircraft")
file(COPY "${jsbsim_SOURCE_DIR}/engine/PT6A-68.xml" "${jsbsim_SOURCE_DIR}/engine/direct.xml"
    DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}/engine")
file(COPY "${jsbsim_SOURCE_DIR}/systems/GNCUtilities.xml" DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/COPYING" DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}")

# The environment DLL: the simulation only; ppokit-run owns PPO, evaluation and inference.
add_library(cloudbreak_environment SHARED Environment/environment.cpp Environment/task.hpp)
target_link_libraries(cloudbreak_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(cloudbreak_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET cloudbreak_environment TASK projects/Cloudbreak/task.json HEADER cloudbreak_layout.hpp)
ppokit_register_program(cloudbreak_environment)
