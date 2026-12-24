# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Smoke of one curriculum stage of Cloudbreak under ppokit-run, on a copy of the project with
# a small rollout, EPISODES evaluation episodes and short episodes: a fresh training of a few updates at that
# stage, without a non-finite value, then a resumed one. CTest runs it for every stage of curriculum.json.
# A self-play stage starts without a policy file, against its scripted Reds; the resumed run
# finds the LATEST and trains against it, frozen.
# Arguments: RUN (ppokit-run), PROJECT (projects/Cloudbreak or projects/CloudbreakPilot), WORK
# (scratch folder), STAGE, EPISODES (evaluation episodes), and for the pilot's project GAME (the
# game project its copy flies, an absolute path).
cmake_minimum_required(VERSION 3.19)
include("${CMAKE_CURRENT_LIST_DIR}/pilot_path.cmake")

file(REMOVE_RECURSE "${WORK}")
file(COPY "${PROJECT}/" DESTINATION "${WORK}" PATTERN "checkpoints" EXCLUDE)
point_pilot_at_repository("${WORK}")
# A small rollout and a single optimisation epoch: the smoke checks that a stage trains,
# saves and resumes, not what it learns, and in a Debug build the optimisation is the slow part.
file(READ "${WORK}/training.json" training)
string(JSON training SET "${training}" ppo rollout_steps 256)
string(JSON training SET "${training}" ppo environments 2)
string(JSON training SET "${training}" ppo minibatch 128)
string(JSON training SET "${training}" ppo epochs 1)
file(WRITE "${WORK}/training.json" "${training}")
# A few evaluation episodes instead of the suite's 26, and episodes of 30 s at most: the
# campaign at the end of a training plays whole episodes, and at nine against nine an episode
# of the stage's own length costs more than the smoke's training.
file(READ "${WORK}/eval/validation.json" suite)
string(JSON suite SET "${suite}" seeds count ${EPISODES})
file(WRITE "${WORK}/eval/validation.json" "${suite}")
file(READ "${WORK}/curriculum.json" curriculum)
string(JSON stage_count LENGTH "${curriculum}" stages)
math(EXPR last_stage "${stage_count} - 1")
foreach(index RANGE ${last_stage})
    string(JSON curriculum SET "${curriculum}" stages ${index} payload max_seconds 30)
    # Delayed Reds arrive within the 30 s, so that the smoke plays their arrival too.
    string(JSON arrival ERROR_VARIABLE no_arrival GET "${curriculum}" stages ${index} payload red_arrival)
    if (NOT no_arrival)
        string(JSON curriculum SET "${curriculum}" stages ${index} payload red_arrival window_s "[1, 20]")
    endif()
    if (DEFINED GAME)
        # The pilot's last stages ask only for an aircraft kept: a fresh policy can hold one for 30 s
        # and complete the curriculum, and a completed curriculum has nothing left to resume.
        string(JSON curriculum SET "${curriculum}" stages ${index} payload tracking_required 1)
    endif()
endforeach()
file(WRITE "${WORK}/curriculum.json" "${curriculum}")
if (DEFINED GAME)
    file(READ "${WORK}/config/pilot.json" pilot)
    string(JSON pilot SET "${pilot}" game "\"${GAME}\"")
    file(WRITE "${WORK}/config/pilot.json" "${pilot}")
endif()

# Runs ppokit-run train and fails with its output on an error or a non-finite value.
function(train what)
    execute_process(COMMAND "${RUN}" train --project "${WORK}" ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "${what} of stage ${STAGE} failed (${result}):\n${output}\n${errors}")
    endif()
    if ("${output}" MATCHES "[^a-zA-Z](nan|inf)[^a-zA-Z]" OR "${output}${errors}" MATCHES "non-finite")
        message(FATAL_ERROR "${what} of stage ${STAGE} printed a non-finite value:\n${output}\n${errors}")
    endif()
    set(last_output "${output}" PARENT_SCOPE)
endfunction()

train("fresh training" --fresh --curriculum-stage "${STAGE}" --one-curriculum-stage --updates 2 --save-every 1
    --threads 2)
if (NOT "${last_output}" MATCHES "Curriculum stage [0-9]+/[0-9]+ '${STAGE}'")
    message(FATAL_ERROR "the training did not start at stage ${STAGE}:\n${last_output}")
endif()
train("resumed training" --resume --updates 1 --threads 2)
if (NOT "${last_output}" MATCHES "update 3/3")
    message(FATAL_ERROR "the resumed training of stage ${STAGE} did not continue at update 3:\n${last_output}")
endif()
