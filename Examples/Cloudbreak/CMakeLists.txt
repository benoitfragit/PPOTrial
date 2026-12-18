# Cloudbreak: a 3D arcade air-combat game on JSBSim dynamics, driven by PPOKit only
# (ppokit-run, ppokit-studio, ppokit-viewer). Two policies: a pilot (single-agent PPO,
# projects/CloudbreakPilot) flies flight goals; the copilots (MAPPO, projects/Cloudbreak) give
# the goals. Reds are scripted, then played by the frozen blue BEST (self-play). See
# README.md and ARCHITECTURE.md.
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
# The game's `jet`: a fast flight model staged under the game's own name (the folder and its
# main file renamed; the model's files are JSBSim's, unchanged).
file(REMOVE_RECURSE "${CLOUDBREAK_JSBSIM_DATA_ROOT}/aircraft/jet")
file(COPY "${jsbsim_SOURCE_DIR}/aircraft/f16/" DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}/aircraft/jet")
file(RENAME "${CLOUDBREAK_JSBSIM_DATA_ROOT}/aircraft/jet/f16.xml" "${CLOUDBREAK_JSBSIM_DATA_ROOT}/aircraft/jet/jet.xml")
file(COPY "${jsbsim_SOURCE_DIR}/engine/PT6A-68.xml" "${jsbsim_SOURCE_DIR}/engine/direct.xml"
    "${jsbsim_SOURCE_DIR}/engine/F100-PW-229.xml"
    DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}/engine")
file(COPY "${jsbsim_SOURCE_DIR}/systems/GNCUtilities.xml" DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}/systems")
file(COPY "${jsbsim_SOURCE_DIR}/COPYING" DESTINATION "${CLOUDBREAK_JSBSIM_DATA_ROOT}")

# Shared 3D bricks (no reinforcement learning, no PPOKit), new with this example.
include("${CMAKE_SOURCE_DIR}/Examples/Shared/Bricks3D.cmake")
ppo_add_shared_bricks_3d(JSBSIM_DATA_ROOT "${CLOUDBREAK_JSBSIM_DATA_ROOT}")

set(CLOUDBREAK_PROJECT "${CMAKE_CURRENT_SOURCE_DIR}/projects/Cloudbreak")
set(CLOUDBREAK_PILOT_PROJECT "${CMAKE_CURRENT_SOURCE_DIR}/projects/CloudbreakPilot")

# Game: the rules and the settings, without learner, observation or reward.
add_library(CloudbreakGame STATIC
    Game/capacities.hpp
    Game/combat_rules.hpp Game/combat_rules.cpp
    Game/config_reader.hpp Game/config_reader.cpp
    Game/game.hpp Game/game.cpp
    Game/missile_rules.hpp Game/missile_rules.cpp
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

# The reference pilot: the flight laws that turn a flight goal into control actions.
add_library(CloudbreakFlightLaws STATIC FlightControl/flight_laws.hpp FlightControl/flight_laws.cpp)
target_include_directories(CloudbreakFlightLaws PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/FlightControl")
target_link_libraries(CloudbreakFlightLaws PUBLIC CloudbreakGame)

# Observation: the groups of task.json from the point of view of a camp.
add_library(CloudbreakObservation STATIC Observation/observation.hpp Observation/observation.cpp)
target_include_directories(CloudbreakObservation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Observation")
target_link_libraries(CloudbreakObservation PUBLIC CloudbreakGame CloudbreakTaskLayout CloudbreakFlightLaws)

# Rewards: one function per channel of task.json, of the states before and after a step.
add_library(CloudbreakRewards STATIC Rewards/rewards.hpp Rewards/rewards.cpp)
target_include_directories(CloudbreakRewards PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Rewards")
target_link_libraries(CloudbreakRewards PUBLIC CloudbreakGame CloudbreakTaskLayout)

# The pilot's task (projects/CloudbreakPilot/task.json) and its course: goals to hold, the
# pilot's observation and rewards. No game knowledge beyond one aircraft of the game.
add_library(CloudbreakPilotTaskLayout INTERFACE)
ppokit_generate_task_layout(TARGET CloudbreakPilotTaskLayout TASK "${CLOUDBREAK_PILOT_PROJECT}/task.json"
    HEADER cloudbreak_pilot_layout.hpp)
add_library(CloudbreakPilotCourse STATIC
    FlightControl/pilot_course.hpp FlightControl/pilot_course.cpp
    FlightControl/pilot_observation.hpp FlightControl/pilot_observation.cpp)
target_link_libraries(CloudbreakPilotCourse PUBLIC CloudbreakFlightLaws CloudbreakPilotTaskLayout)

# The pilot of a camp in a match: the reference laws, or a frozen neural pilot (inference only).
add_library(CloudbreakGoalPilot STATIC FlightControl/goal_pilot.hpp FlightControl/goal_pilot.cpp)
target_link_libraries(CloudbreakGoalPilot PUBLIC CloudbreakPilotCourse
    PRIVATE PPOKit::Network PPOKit::Schema PPOKit::Artifacts)

# The copilot's interface: goal actions, decision rate, the macro step that flies a decision.
add_library(CloudbreakMissionControl STATIC MissionControl/mission_control.hpp MissionControl/mission_control.cpp)
target_include_directories(CloudbreakMissionControl PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/MissionControl")
target_link_libraries(CloudbreakMissionControl PUBLIC CloudbreakRewards CloudbreakGoalPilot)

# Pilots: who flies the Reds. A scripted pilot reads the game and answers with its commands.
add_library(CloudbreakPilots STATIC
    Pilots/ScriptedPilot/scripted_pilot.hpp Pilots/ScriptedPilot/scripted_pilot.cpp)
target_include_directories(CloudbreakPilots PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Pilots/ScriptedPilot")
target_link_libraries(CloudbreakPilots PUBLIC CloudbreakFlightLaws)

# Self-play: a frozen policy of the learned team flies the other camp, through the inference
# API of PPOKit and the project's own network library.
add_library(CloudbreakFrozenPilot STATIC
    Pilots/FrozenPolicyPilot/frozen_policy_pilot.hpp Pilots/FrozenPolicyPilot/frozen_policy_pilot.cpp)
target_include_directories(CloudbreakFrozenPilot PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Pilots/FrozenPolicyPilot")
target_link_libraries(CloudbreakFrozenPilot PUBLIC CloudbreakObservation CloudbreakMissionControl
    PRIVATE PPOKit::Network PPOKit::Schema PPOKit::Artifacts)

# The environment DLL of the copilots: the only assembler of the game, the observation, the
# rewards, the pilot and the PPOKit adaptation. ppokit-run owns MAPPO, evaluation and inference.
add_library(cloudbreak_environment SHARED Environment/environment.cpp Environment/paired_duels.hpp
    Environment/patrol_metrics.hpp
    Environment/world_writer.hpp Environment/world_writer.cpp World/world_ports.hpp)
target_include_directories(cloudbreak_environment PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/World")
target_link_libraries(cloudbreak_environment PRIVATE CloudbreakObservation CloudbreakRewards CloudbreakPilots
    CloudbreakFrozenPilot CloudbreakMissionControl PPOKit::Core)
target_compile_definitions(cloudbreak_environment PRIVATE
    CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}"
    CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
set_target_properties(cloudbreak_environment PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_bind_task_contract(TARGET cloudbreak_environment TASK projects/Cloudbreak/task.json HEADER cloudbreak_layout.hpp)
ppokit_register_program(cloudbreak_environment)

# The environment DLL of the pilot (single-agent PPO on the pilot's course).
add_library(cloudbreak_pilot_environment SHARED FlightControl/pilot_environment.cpp)
target_link_libraries(cloudbreak_pilot_environment PRIVATE CloudbreakPilotCourse PPOKit::Core)
target_compile_definitions(cloudbreak_pilot_environment PRIVATE
    CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}")
set_target_properties(cloudbreak_pilot_environment PROPERTIES CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON PREFIX "")
ppokit_bind_task_contract(TARGET cloudbreak_pilot_environment TASK projects/CloudbreakPilot/task.json
    HEADER cloudbreak_pilot_layout.hpp)
ppokit_register_program(cloudbreak_pilot_environment)

# The Cloudbreak Visualiseur: an observer block of network.json and a 3D view for ppokit-viewer.
# It shares the world ports' layout with the environment, and nothing else.
add_library(cloudbreak_visualiser MODULE Visualiser/cloudbreak_visualiser.cpp World/world_ports.hpp)
target_include_directories(cloudbreak_visualiser PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/World")
target_link_libraries(cloudbreak_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(cloudbreak_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    PREFIX "")
ppokit_register_program(cloudbreak_visualiser)
# Each project is the entry point of ppokit-run: cmake --install <build> --component projects
# puts its DLLs beside its project.json (with the ppokit_graph_network of PPOStudio).
ppo_install_beside_project(PROJECT projects/Cloudbreak TARGETS cloudbreak_environment cloudbreak_visualiser)
ppo_install_beside_project(PROJECT projects/CloudbreakPilot TARGETS cloudbreak_pilot_environment)

# The versioned copilot and pilot: their BEST and LATEST load, decide and resume whole. The
# copilot's environment flies the pilot named by config/mission_control.json. A project whose
# model is not versioned yet (a new environment contract, before its first training) has no test.
if (TARGET PPOKitPublishedModelsTests)
    add_dependencies(PPOKitPublishedModelsTests cloudbreak_environment cloudbreak_pilot_environment)
    foreach (cloudbreak_published Cloudbreak CloudbreakPilot)
        if (NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/projects/${cloudbreak_published}/checkpoints/latest/policy.ppokit")
            continue()
        endif()
        add_test(NAME PPOKitPublishedModels_${cloudbreak_published} COMMAND PPOKitPublishedModelsTests
            "${CMAKE_CURRENT_SOURCE_DIR}/projects/${cloudbreak_published}"
            "${CMAKE_CURRENT_BINARY_DIR}/published_models_${cloudbreak_published}" resume)
        ppo_requires_installed_projects(PPOKitPublishedModels_${cloudbreak_published})
    endforeach()
endif()

# Steps per second of the environment's work, with one environment per thread.
add_executable(cloudbreak_benchmark Tools/cloudbreak_benchmark.cpp)
target_link_libraries(cloudbreak_benchmark PRIVATE CloudbreakObservation CloudbreakRewards CloudbreakPilots
    CloudbreakFrozenPilot)
target_compile_definitions(cloudbreak_benchmark PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}"
    CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
find_package(Threads REQUIRED)
target_link_libraries(cloudbreak_benchmark PRIVATE Threads::Threads)

# Offline sensitivity of the copilot on a verified patrol X-ray.
add_executable(cloudbreak_wingman_audit Tools/cloudbreak_wingman_audit.cpp)
target_link_libraries(cloudbreak_wingman_audit PRIVATE CloudbreakMissionControl CloudbreakTaskLayout
    PPOKit::Network PPOKit::Schema PPOKit::Artifacts PPOKit::View)

# Qualification before training: what reference and faulty copilots earn on a stage of the
# copilots' curriculum, and reference and faulty pilots on a stage of the pilot's.
add_executable(cloudbreak_reward_audit Tools/cloudbreak_reward_audit.cpp)
target_link_libraries(cloudbreak_reward_audit PRIVATE CloudbreakMissionControl CloudbreakPilots CloudbreakObservation)
target_compile_definitions(cloudbreak_reward_audit PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}"
    CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
# Where the start generator of a stage places the Reds, over many draws (qualification.json).
add_executable(cloudbreak_start_audit Tools/cloudbreak_start_audit.cpp)
target_link_libraries(cloudbreak_start_audit PRIVATE CloudbreakGame)
target_compile_definitions(cloudbreak_start_audit PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}")
add_executable(cloudbreak_pilot_audit Tools/cloudbreak_pilot_audit.cpp)
target_link_libraries(cloudbreak_pilot_audit PRIVATE CloudbreakPilotCourse)
target_compile_definitions(cloudbreak_pilot_audit PRIVATE CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}")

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
        CLOUDBREAK_JSBSIM_DATA_ROOT="${CLOUDBREAK_JSBSIM_DATA_ROOT}"
        CLOUDBREAK_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    target_link_libraries(${name} PRIVATE ${ARGN})
    # A test function may hold several game states (about 35 KB each): an MSVC Debug frame
    # outgrows the 1 MB stack that Windows gives a program (stack overflow, reported as a
    # segmentation fault). The tests get the 8 MB that Linux gives them.
    target_link_options(${name} PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/STACK:8388608>)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

if (PPO_BUILD_CORE_TESTS OR PPO_BUILD_CHECKPOINT_TESTS)
    enable_testing()
    if (UNIX)
        find_program(CLOUDBREAK_BASH bash)
        find_program(CLOUDBREAK_JQ jq)
        if (CLOUDBREAK_BASH AND CLOUDBREAK_JQ)
            add_test(NAME CloudbreakPatrolConfirmationTests
                COMMAND "${CLOUDBREAK_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/patrol_confirmation_tests.sh")
        endif()
    endif()
    cloudbreak_add_test(CloudbreakSettingsTests settings_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakRacetrackTests racetrack_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakRulesTests rules_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakGameTests game_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakCombatTests combat_tests.cpp CloudbreakGame)
    cloudbreak_add_test(CloudbreakMissileTests missile_tests.cpp CloudbreakPilots)
    cloudbreak_add_test(CloudbreakScriptedPilotTests scripted_pilot_tests.cpp CloudbreakPilots)
    cloudbreak_add_test(CloudbreakObservationTests observation_tests.cpp CloudbreakObservation)
    cloudbreak_add_test(CloudbreakArrivalTests arrival_tests.cpp CloudbreakObservation)
    cloudbreak_add_test(CloudbreakRewardsTests rewards_tests.cpp CloudbreakRewards CloudbreakMissionControl)
    cloudbreak_add_test(CloudbreakMissionControlTests mission_control_tests.cpp CloudbreakMissionControl CloudbreakPilots)
    target_compile_definitions(CloudbreakMissionControlTests PRIVATE
        CLOUDBREAK_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt"
        CLOUDBREAK_PILOT_PROJECT="${CLOUDBREAK_PILOT_PROJECT}")
    cloudbreak_add_test(CloudbreakPilotCourseTests pilot_course_tests.cpp CloudbreakPilotCourse PPOKit::Training)
    target_compile_definitions(CloudbreakPilotCourseTests PRIVATE CLOUDBREAK_PILOT_PROJECT="${CLOUDBREAK_PILOT_PROJECT}")
    cloudbreak_add_test(CloudbreakQualificationTests qualification_tests.cpp CloudbreakMissionControl CloudbreakPilotCourse PPOKit::Training)
    target_compile_definitions(CloudbreakQualificationTests PRIVATE CLOUDBREAK_PILOT_PROJECT="${CLOUDBREAK_PILOT_PROJECT}")
    # The environment library as ppokit-run drives it: how an episode ends for the learner.
    cloudbreak_add_test(CloudbreakEnvironmentTests environment_tests.cpp CloudbreakTaskLayout PPOKit::Network
        nlohmann_json::nlohmann_json)
    add_dependencies(CloudbreakEnvironmentTests cloudbreak_environment)
    target_compile_definitions(CloudbreakEnvironmentTests PRIVATE
        CLOUDBREAK_ENVIRONMENT_LIBRARY="$<TARGET_FILE:cloudbreak_environment>")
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
    ppo_requires_installed_projects(CloudbreakVisualiserTests)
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
    ppo_requires_installed_projects(CloudbreakSelfplayTests)
    if (EXISTS "${CLOUDBREAK_PROJECT}/checkpoints/latest/policy.ppokit")
        add_test(NAME CloudbreakWingmanAuditTests
            COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DAUDIT=$<TARGET_FILE:cloudbreak_wingman_audit>
                -DPROJECT=${CLOUDBREAK_PROJECT} -DWORK=${CMAKE_CURRENT_BINARY_DIR}/wingman_audit
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/wingman_audit.cmake)
        ppo_requires_installed_projects(CloudbreakWingmanAuditTests)
    endif()
    # ppokit-run trains, resumes, evaluates and plays the project; one or two collection
    # threads give the same checkpoints.
    add_test(NAME Cloudbreak_train_smoke
        COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DPROJECT=${CLOUDBREAK_PROJECT}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/train_smoke -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_smoke.cmake)
    set_tests_properties(Cloudbreak_train_smoke PROPERTIES TIMEOUT 600)
    ppo_requires_installed_projects(Cloudbreak_train_smoke)
    # Every stage of curriculum.json trains for a few updates and resumes.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CLOUDBREAK_PROJECT}/curriculum.json")
    file(READ "${CLOUDBREAK_PROJECT}/curriculum.json" cloudbreak_curriculum)
    string(JSON cloudbreak_stage_count LENGTH "${cloudbreak_curriculum}" stages)
    math(EXPR cloudbreak_last_stage "${cloudbreak_stage_count} - 1")
    foreach(index RANGE ${cloudbreak_last_stage})
        string(JSON cloudbreak_stage GET "${cloudbreak_curriculum}" stages ${index} name)
        # The self-play smoke exercises both legs and the scripted check.
        string(JSON cloudbreak_opponent ERROR_VARIABLE cloudbreak_no_opponent
            GET "${cloudbreak_curriculum}" stages ${index} payload opponent)
        set(cloudbreak_episodes 1)
        if (cloudbreak_opponent STREQUAL "frozen")
            set(cloudbreak_episodes 3)
        endif()
        add_test(NAME Cloudbreak_stage_smoke_${cloudbreak_stage}
            COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DPROJECT=${CLOUDBREAK_PROJECT}
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/stage_smoke/${cloudbreak_stage} -DSTAGE=${cloudbreak_stage}
                -DEPISODES=${cloudbreak_episodes}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/stage_smoke.cmake)
        set_tests_properties(Cloudbreak_stage_smoke_${cloudbreak_stage} PROPERTIES TIMEOUT 600)
        ppo_requires_installed_projects(Cloudbreak_stage_smoke_${cloudbreak_stage})
    endforeach()
    # Every stage of the pilot's curriculum trains for a few updates and resumes.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CLOUDBREAK_PILOT_PROJECT}/curriculum.json")
    file(READ "${CLOUDBREAK_PILOT_PROJECT}/curriculum.json" cloudbreak_pilot_curriculum)
    string(JSON cloudbreak_pilot_stage_count LENGTH "${cloudbreak_pilot_curriculum}" stages)
    math(EXPR cloudbreak_pilot_last_stage "${cloudbreak_pilot_stage_count} - 1")
    foreach(index RANGE ${cloudbreak_pilot_last_stage})
        string(JSON cloudbreak_pilot_stage GET "${cloudbreak_pilot_curriculum}" stages ${index} name)
        add_test(NAME CloudbreakPilot_stage_smoke_${cloudbreak_pilot_stage}
            COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DPROJECT=${CLOUDBREAK_PILOT_PROJECT}
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/pilot_stage_smoke/${cloudbreak_pilot_stage}
                -DSTAGE=${cloudbreak_pilot_stage} -DEPISODES=1 -DGAME=${CLOUDBREAK_PROJECT}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/stage_smoke.cmake)
        set_tests_properties(CloudbreakPilot_stage_smoke_${cloudbreak_pilot_stage} PROPERTIES TIMEOUT 600)
        ppo_requires_installed_projects(CloudbreakPilot_stage_smoke_${cloudbreak_pilot_stage})
    endforeach()
endif()
