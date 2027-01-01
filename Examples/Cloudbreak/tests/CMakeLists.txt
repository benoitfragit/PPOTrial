# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The tests use the installed projects.
set(installed_project "${PPO_TEST_TREE}/Examples/Cloudbreak/projects/Cloudbreak")
set(installed_pilot_project "${PPO_TEST_TREE}/Examples/Cloudbreak/projects/CloudbreakPilot")

# What every test of this folder needs.
add_library(CloudbreakTestSupport INTERFACE)
add_library(Cloudbreak::TestSupport ALIAS CloudbreakTestSupport)
target_link_libraries(CloudbreakTestSupport INTERFACE Cloudbreak::Locations)
target_compile_definitions(CloudbreakTestSupport INTERFACE
    CLOUDBREAK_PROJECT="${installed_project}"
    CLOUDBREAK_PILOT_PROJECT="${installed_pilot_project}"
    CLOUDBREAK_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
# A test function may hold several game states (about 35 KB each): an MSVC Debug frame
# outgrows the 1 MB stack that Windows gives a program (stack overflow, reported as a
# segmentation fault). The tests get the 8 MB that Linux gives them.
target_link_options(CloudbreakTestSupport INTERFACE $<$<CXX_COMPILER_ID:MSVC>:/STACK:8388608>)

ppo_add_test(CloudbreakSettingsTests SOURCES settings_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::Game)
ppo_add_test(CloudbreakRacetrackTests SOURCES racetrack_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::Game)
ppo_add_test(CloudbreakRulesTests SOURCES rules_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::Game)
ppo_add_test(CloudbreakGameTests SOURCES game_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::Game)
ppo_add_test(CloudbreakCombatTests SOURCES combat_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::Game)
ppo_add_test(CloudbreakMissileTests SOURCES missile_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::ScriptedPilot)
ppo_add_test(CloudbreakScriptedPilotTests SOURCES scripted_pilot_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::ScriptedPilot)
ppo_add_test(CloudbreakObservationTests SOURCES observation_tests.cpp LIBRARIES Cloudbreak::TestSupport Cloudbreak::Observation)
# It starts more than 400 episodes: 20 to 30 minutes in Debug on the Windows machines of the CI.
ppo_add_test(CloudbreakArrivalTests SOURCES arrival_tests.cpp TIMEOUT 3000
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::Observation)
ppo_add_test(CloudbreakRewardsTests SOURCES rewards_tests.cpp
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::Rewards Cloudbreak::MissionControl)
ppo_add_test(CloudbreakMissionControlTests SOURCES mission_control_tests.cpp
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::MissionControl Cloudbreak::ScriptedPilot)
ppo_add_test(CloudbreakPilotCourseTests SOURCES pilot_course_tests.cpp
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::PilotCourse PPOKit::Training)
ppo_add_test(CloudbreakQualificationTests SOURCES qualification_tests.cpp
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::MissionControl Cloudbreak::PilotCourse)

# The environment library as ppokit-run drives it: how an episode ends for the learner.
ppo_add_test(CloudbreakEnvironmentTests SOURCES environment_tests.cpp
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::TaskLayout PPOKit::Network nlohmann_json::nlohmann_json
    DEFINITIONS CLOUDBREAK_ENVIRONMENT_LIBRARY="$<TARGET_FILE:cloudbreak_environment>"
    DEPENDS cloudbreak_environment)
# The Visualiseur end to end: training sends frames to the view, and a replay plays back.
ppo_add_test(CloudbreakVisualiserTests SOURCES visualiser_tests.cpp TIMEOUT 600
    LIBRARIES Cloudbreak::TestSupport PPOKit::View nlohmann_json::nlohmann_json
    DEFINITIONS
        CLOUDBREAK_PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        CLOUDBREAK_ENVIRONMENT_LIBRARY="$<TARGET_FILE:cloudbreak_environment>"
        CLOUDBREAK_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
        CLOUDBREAK_VISUALISER_LIBRARY="$<TARGET_FILE:cloudbreak_visualiser>"
    DEPENDS ppokit-run ppokit_graph_network cloudbreak_environment cloudbreak_visualiser)
# Self-play end to end: ppokit-run trains at a self-play stage, and the policy it saved
# flies the Reds as the frozen opponent.
ppo_add_test(CloudbreakSelfplayTests SOURCES selfplay_tests.cpp TIMEOUT 600
    LIBRARIES Cloudbreak::TestSupport Cloudbreak::FrozenPilot PPOKit::Artifacts nlohmann_json::nlohmann_json
    DEFINITIONS
        CLOUDBREAK_PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        CLOUDBREAK_ENVIRONMENT_LIBRARY="$<TARGET_FILE:cloudbreak_environment>"
        CLOUDBREAK_NETWORK_LIBRARY="$<TARGET_FILE:ppokit_graph_network>"
    DEPENDS ppokit-run ppokit_graph_network cloudbreak_environment)

# ppokit-run trains, resumes, evaluates and plays the project; one or two collection
# threads give the same checkpoints.
ppo_add_command_test(Cloudbreak_train_smoke TIMEOUT 600
    COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run> -DPROJECT=${installed_project}
        -DWORK=${PPO_TEST_TREE}/work/cloudbreak_train_smoke -P ${CMAKE_CURRENT_SOURCE_DIR}/train_smoke.cmake)

# cloudbreak_add_stage_tests(<test prefix> <project> <work prefix> [<argument>...])
#     One test for each stage of the curriculum.json of a project: it trains for a few updates and resumes.
function(cloudbreak_add_stage_tests prefix project work)
    set(file "${CLOUDBREAK_PROJECTS}/${project}/curriculum.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
    file(READ "${file}" curriculum)
    string(JSON count LENGTH "${curriculum}" stages)
    math(EXPR last "${count} - 1")
    foreach (index RANGE ${last})
        string(JSON stage GET "${curriculum}" stages ${index} name)
        # A self-play stage evaluates two episodes: one against the frozen opponent, one
        # against its scripted Reds, so that both gates of the suite have a match.
        string(JSON opponent ERROR_VARIABLE no_opponent GET "${curriculum}" stages ${index} payload opponent)
        set(episodes 1)
        if (opponent STREQUAL "frozen")
            set(episodes 2)
        endif()
        ppo_add_command_test(${prefix}_stage_smoke_${stage} TIMEOUT 600
            COMMAND ${CMAKE_COMMAND} -DRUN=$<TARGET_FILE:ppokit-run>
                -DPROJECT=${PPO_TEST_TREE}/Examples/Cloudbreak/projects/${project} -DWORK=${PPO_TEST_TREE}/work/${work}_${stage}
                -DSTAGE=${stage} -DEPISODES=${episodes} ${ARGN} -P ${CMAKE_CURRENT_SOURCE_DIR}/stage_smoke.cmake)
    endforeach()
endfunction()
cloudbreak_add_stage_tests(Cloudbreak Cloudbreak cloudbreak)
cloudbreak_add_stage_tests(CloudbreakPilot CloudbreakPilot cloudbreak_pilot -DGAME=${installed_project})
