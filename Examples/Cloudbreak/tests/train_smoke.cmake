# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Cloudbreak under ppokit-run, on copies of the project with a small rollout:
# - a training of a few updates of the first stage runs without a non-finite value;
# - its result does not depend on the number of collection threads (same checkpoints with
#   one thread and with two, their creation date apart);
# - it resumes, evaluates on the validation suite and plays an episode.
# Each stage of the curriculum has its own smoke: stage_smoke.cmake.
# Arguments: RUN (ppokit-run), PROJECT (projects/Cloudbreak), WORK (scratch folder).
cmake_minimum_required(VERSION 3.19)
include("${CMAKE_CURRENT_LIST_DIR}/pilot_path.cmake")
set(updates 2)

# Copies the project without its checkpoints and shrinks the rollout of training.json.
function(prepare_copy name)
    file(REMOVE_RECURSE "${WORK}/${name}")
    file(COPY "${PROJECT}/" DESTINATION "${WORK}/${name}" PATTERN "checkpoints" EXCLUDE)
    point_pilot_at_repository("${WORK}/${name}")
    file(READ "${WORK}/${name}/training.json" training)
    string(JSON training SET "${training}" ppo rollout_steps 256)
    string(JSON training SET "${training}" ppo environments 2)
    string(JSON training SET "${training}" ppo minibatch 128)
    file(WRITE "${WORK}/${name}/training.json" "${training}")
endfunction()

# Runs ppokit-run and fails with its output unless it exits with one of the accepted codes.
function(run_step what accepted)
    execute_process(COMMAND "${RUN}" ${ARGN} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT "${result}" IN_LIST accepted)
        message(FATAL_ERROR "${what} failed (${result}):\n${output}\n${errors}")
    endif()
    # A number printed as nan or inf, or the learner's own refusal of a non-finite value.
    if ("${output}" MATCHES "[^a-zA-Z](nan|inf)[^a-zA-Z]" OR "${output}${errors}" MATCHES "non-finite")
        message(FATAL_ERROR "${what} printed a non-finite value:\n${output}\n${errors}")
    endif()
    set(last_output "${output}" PARENT_SCOPE)
endfunction()

# A checkpoint file without the creation date of its identity line.
function(read_checkpoint file variable)
    file(READ "${file}" content)
    string(REGEX REPLACE "\"created\":\"[^\"]*\"" "" content "${content}")
    set(${variable} "${content}" PARENT_SCOPE)
endfunction()

# The first stage of the curriculum.
file(READ "${PROJECT}/curriculum.json" curriculum)
string(JSON first_stage GET "${curriculum}" stages 0 name)

prepare_copy(one_thread)
prepare_copy(two_threads)
run_step("training on one thread" "0" train --project "${WORK}/one_thread" --fresh --curriculum-stage ${first_stage}
    --one-curriculum-stage --updates ${updates} --save-every 1 --threads 1)
if (NOT "${last_output}" MATCHES "Curriculum stage 1/[0-9]+ '${first_stage}'")
    message(FATAL_ERROR "the training did not start at stage ${first_stage}:\n${last_output}")
endif()
run_step("training on two threads" "0" train --project "${WORK}/two_threads" --fresh --curriculum-stage ${first_stage}
    --one-curriculum-stage --updates ${updates} --save-every 1 --threads 2)
foreach(file IN ITEMS training.ppokit policy.ppokit)
    read_checkpoint("${WORK}/one_thread/checkpoints/latest/${file}" one)
    read_checkpoint("${WORK}/two_threads/checkpoints/latest/${file}" two)
    if (NOT "${one}" STREQUAL "${two}")
        message(FATAL_ERROR "${file} differs between one and two collection threads")
    endif()
endforeach()
message(STATUS "Cloudbreak: the same checkpoints with one and two collection threads")

# The run resumes from its published generation (weights, curriculum, environment state).
run_step("resumed training" "0" train --project "${WORK}/one_thread" --resume --updates 1 --threads 1)
if (NOT "${last_output}" MATCHES "update 3/3")
    message(FATAL_ERROR "the resumed training did not continue at update 3:\n${last_output}")
endif()
# Exit code 3: the suite ran and its gates are not met, which an untrained policy may well do.
run_step("evaluation" "0;3" eval --project "${WORK}/one_thread" --suite validation)
if (NOT "${last_output}" MATCHES "26 episodes")
    message(FATAL_ERROR "the validation suite did not play its 26 episodes:\n${last_output}")
endif()
run_step("inference" "0" play --project "${WORK}/one_thread" --episodes 1)
