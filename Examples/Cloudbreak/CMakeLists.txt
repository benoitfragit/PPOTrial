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

# Shared 3D bricks (no reinforcement learning, no PPOKit), new with this example.
include("${CMAKE_SOURCE_DIR}/Examples/Shared/Bricks3D.cmake")
ppo_add_shared_bricks_3d(JSBSIM_DATA_ROOT "${CLOUDBREAK_JSBSIM_DATA_ROOT}")

set(CLOUDBREAK_PROJECT "${CMAKE_CURRENT_SOURCE_DIR}/projects/Cloudbreak")

# Game: the rules and the settings, without learner, observation or reward.
add_library(CloudbreakGame STATIC
    Game/capacities.hpp
    Game/combat_rules.hpp Game/combat_rules.cpp
    Game/config_reader.hpp Game/config_reader.cpp
    Game/game.hpp Game/game.cpp
    Game/racetrack.hpp Game/racetrack.cpp
    Game/rules.hpp Game/rules.cpp
    Game/settings.hpp Game/settings.cpp
    Game/stage.hpp Game/stage.cpp
    Game/state.hpp)
target_compile_features(CloudbreakGame PUBLIC cxx_std_17)
target_include_directories(CloudbreakGame PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Game")
target_link_libraries(CloudbreakGame PUBLIC SharedMath3D SharedWorld3D SharedAircraft3D SharedSensors3D SharedBallistics SharedCombat
    SharedObsNorm nlohmann_json::nlohmann_json)

# The layout of task.json (offsets, feature and channel names), generated from the project's
# file: the single source of the contract for the observation, the rewards and their tests.
add_library(CloudbreakTaskLayout INTERFACE)
ppokit_generate_task_layout(TARGET CloudbreakTaskLayout TASK "${CLOUDBREAK_PROJECT}/task.json"
    HEADER cloudbreak_layout.hpp)

# Observation: the groups of task.json from the point of view of a camp.
add_library(CloudbreakObservation STATIC Observation/observation.hpp Observation/observation.cpp)
target_include_directories(CloudbreakObservation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Observation")
target_link_libraries(CloudbreakObservation PUBLIC CloudbreakGame CloudbreakTaskLayout)

# Rewards: one function per channel of task.json, of the states before and after a step.
add_library(CloudbreakRewards STATIC Rewards/rewards.hpp Rewards/rewards.cpp)
target_include_directories(CloudbreakRewards PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Rewards")
target_link_libraries(CloudbreakRewards PUBLIC CloudbreakGame CloudbreakTaskLayout)

# Pilots: who flies the Reds. A scripted pilot reads the game and answers with its commands.
add_library(CloudbreakPilots STATIC
    Pilots/ScriptedPilot/flight_laws.hpp Pilots/ScriptedPilot/flight_laws.cpp
    Pilots/ScriptedPilot/scripted_pilot.hpp Pilots/ScriptedPilot/scripted_pilot.cpp)
target_include_directories(CloudbreakPilots PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Pilots/ScriptedPilot")
target_link_libraries(CloudbreakPilots PUBLIC CloudbreakGame)

# Self-play: a frozen policy of the learned team flies the other camp, through the inference
# API of PPOKit and the project's own network library.
add_library(CloudbreakFrozenPilot STATIC
    Pilots/FrozenPolicyPilot/frozen_policy_pilot.hpp Pilots/FrozenPolicyPilot/frozen_policy_pilot.cpp)
target_include_directories(CloudbreakFrozenPilot PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Pilots/FrozenPolicyPilot")
target_link_libraries(CloudbreakFrozenPilot PUBLIC CloudbreakObservation
    PRIVATE PPOKit::Network PPOKit::Schema PPOKit::Artifacts)

# The environment DLL: the only assembler of the game, the observation, the rewards and the
# PPOKit adaptation. ppokit-run owns PPO, evaluation and inference.
add_library(cloudbreak_environment SHARED Environment/environment.cpp
    Environment/world_writer.hpp Environment/world_writer.cpp World/world_ports.hpp)
target_include_directories(cloudbreak_environment PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/World")
target_link_libraries(cloudbreak_environment PRIVATE CloudbreakObservation CloudbreakRewards CloudbreakPilots
    CloudbreakFrozenPilot PPOKit::Core)
target_compile_definitions(cloudbreak_environment PRIVATE
    CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}"
    CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
set_target_properties(cloudbreak_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_bind_task_contract(TARGET cloudbreak_environment TASK projects/Cloudbreak/task.json HEADER cloudbreak_layout.hpp)
ppokit_register_program(cloudbreak_environment)

# The Cloudbreak Visualiseur: an observer block of network.json and a 3D view for ppokit-viewer.
# It shares the world ports' layout with the environment, and nothing else.
add_library(cloudbreak_visualiser MODULE Visualiser/cloudbreak_visualiser.cpp World/world_ports.hpp)
target_include_directories(cloudbreak_visualiser PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/World")
target_link_libraries(cloudbreak_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(cloudbreak_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_register_program(cloudbreak_visualiser)

# Steps per second of the environment's work, with one environment per thread.
add_executable(cloudbreak_benchmark Tools/cloudbreak_benchmark.cpp)
target_link_libraries(cloudbreak_benchmark PRIVATE CloudbreakObservation CloudbreakRewards CloudbreakPilots
    CloudbreakFrozenPilot)
target_compile_definitions(cloudbreak_benchmark PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}"
    CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
find_package(Threads REQUIRED)
target_link_libraries(cloudbreak_benchmark PRIVATE Threads::Threads)

# What typical Blue behaviours earn, channel by channel, on a combat stage.
add_executable(cloudbreak_reward_audit Tools/cloudbreak_reward_audit.cpp)
target_link_libraries(cloudbreak_reward_audit PRIVATE CloudbreakRewards CloudbreakPilots)
target_compile_definitions(cloudbreak_reward_audit PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}")

# Computes the trim table of an aircraft type, to record in aircraft/<name>.json.
add_executable(cloudbreak_trim Tools/cloudbreak_trim.cpp)
target_link_libraries(cloudbreak_trim PRIVATE CloudbreakGame)
target_compile_definitions(cloudbreak_trim PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}")

# Adds the test program <name> from tests/<source>, linked to <libraries>; it knows the
# repository's project and the JSBSim data.
function(cloudbreak_add_test name source)
    add_executable(${name} tests/${source})
    target_compile_features(${name} PRIVATE cxx_std_17)
    target_include_directories(${name} PRIVATE "${CMAKE_SOURCE_DIR}/Examples/Shared/Testing")
    target_compile_definitions(${name} PRIVATE CLOUDBREAK_PROJECT="${CLOUDBREAK_PROJECT}"
        CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}")
    target_link_libraries(${name} PRIVATE ${ARGN})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    enable_testing()
    cloudbreak_add_test(CloudbreakSettingsTests settings_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakRacetrackTests racetrack_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakRulesTests rules_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakGameTests game_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakCombatTests combat_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakScriptedPilotTests scripted_pilot_tests.cpp CloudbreakPilots)
    cloudbreak_add_test(CloudbreakObservationTests observation_tests.cpp CloudbreakObservation)
    cloudbreak_add_test(CloudbreakRewardsTests rewards_tests.cpp CloudbreakRewards)
    # The Visualiseur end to end: training sends frames to the view, and a replay plays back.
    cloudbreak_add_test(CloudbreakVisualiserTests visualiser_tests.cpp PPOKit::View nlohmann_json::nlohmann_json)
    add_dependencies(CloudbreakVisualiserTests ppokit-run cloudbreak_environment cloudbreak_visualiser
        ppokit_graph_network)
    target_compile_definitions(CloudbreakVisualiserTests PRIVATE
        CLOUDBREAK_PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        CLOUDBREAK_ENVIRONMENT_LIBRARY="$<TARGET_FILE:cloudbreak_environment>"
        CLOUDBREAK_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        CLOUDBREAK_VISUALISER_LIBRARY="$<TARGET_FILE:cloudbreak_visualiser>")
    set_tests_properties(CloudbreakVisualiserTests PROPERTIES TIMEOUT 600)
    # Self-play end to end: ppokit-run trains at a self-play stage, and the policy it saved
    # flies the Reds as the frozen opponent.
    cloudbreak_add_test(CloudbreakSelfplayTests selfplay_tests.cpp CloudbreakFrozenPilot PPOKit::Artifacts
        nlohmann_json::nlohmann_json)
    add_dependencies(CloudbreakSelfplayTests ppokit-run cloudbreak_environment ppokit_graph_network)
    target_compile_definitions(CloudbreakSelfplayTests PRIVATE
        CLOUDBREAK_PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        CLOUDBREAK_ENVIRONMENT_LIBRARY="$<TARGET_FILE:cloudbreak_environment>"
        CLOUDBREAK_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
    set_tests_properties(CloudbreakSelfplayTests PROPERTIES TIMEOUT 600)
    # ppokit-run trains, resumes, evaluates and plays the project; one or two collection
    # threads give the same checkpoints.
    add_test(NAME Cloudbreak_train_smoke
        COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DPROJECT=${CLOUDBREAK_PROJECT}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/train_smoke -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_smoke.cmake)
    set_tests_properties(Cloudbreak_train_smoke PROPERTIES TIMEOUT 600)
    # Every stage of curriculum.json trains for a few updates and resumes.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CLOUDBREAK_PROJECT}/curriculum.json")
    file(READ "${CLOUDBREAK_PROJECT}/curriculum.json" cloudbreak_curriculum)
    string(JSON cloudbreak_stage_count LENGTH "${cloudbreak_curriculum}" stages)
    math(EXPR cloudbreak_last_stage "${cloudbreak_stage_count} - 1")
    foreach(index RANGE ${cloudbreak_last_stage})
        string(JSON cloudbreak_stage GET "${cloudbreak_curriculum}" stages ${index} name)
        # A self-play stage evaluates two episodes: one against the frozen opponent, one
        # against its scripted Reds, so that both gates of the suite have a match.
        string(JSON cloudbreak_opponent ERROR_VARIABLE cloudbreak_no_opponent
            GET "${cloudbreak_curriculum}" stages ${index} payload opponent)
        set(cloudbreak_episodes 1)
        if (cloudbreak_opponent STREQUAL "frozen")
            set(cloudbreak_episodes 2)
        endif()
        add_test(NAME Cloudbreak_stage_smoke_${cloudbreak_stage}
            COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DPROJECT=${CLOUDBREAK_PROJECT}
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/stage_smoke/${cloudbreak_stage} -DSTAGE=${cloudbreak_stage}
                -DEPISODES=${cloudbreak_episodes}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/stage_smoke.cmake)
        set_tests_properties(Cloudbreak_stage_smoke_${cloudbreak_stage} PROPERTIES TIMEOUT 600)
    endforeach()
endif()
