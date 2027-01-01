# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# ppokit-run evaluates, plays and resumes a copy of projects/Fleet (environment and network DLLs).
# Without a selection, evaluation and play take the versioned BEST; a training resumes the versioned
# LATEST. None of them changes the versioned BEST. A network trained for another fleet is refused.
# Arguments: RUN (ppokit-run), PROJECT (projects/Fleet), WORK (scratch folder).
file(REMOVE_RECURSE "${WORK}")
file(COPY "${PROJECT}/" DESTINATION "${WORK}")
file(READ "${PROJECT}/checkpoints/best/validation.json" manifest)
string(JSON best_update GET "${manifest}" update)
file(STRINGS "${PROJECT}/checkpoints/latest/training.ppokit" header LIMIT_COUNT 1)
string(JSON latest_update GET "${header}" updates)

# Two episodes per aircraft are enough to compare play with the evaluation: no gate decides here.
file(READ "${WORK}/eval/validation.json" suite)
string(JSON suite SET "${suite}" seeds count 12)
string(JSON suite REMOVE "${suite}" gates)
string(JSON suite REMOVE "${suite}" goal)
string(JSON suite REMOVE "${suite}" best)
string(JSON suite REMOVE "${suite}" during_training)
string(JSON suite SET "${suite}" suite "\"smoke\"")
file(WRITE "${WORK}/eval/smoke.json" "${suite}")
execute_process(COMMAND "${RUN}" eval --suite smoke --project "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "ppokit-run eval failed (${result}):\n${output}\n${errors}")
endif()
file(READ "${WORK}/checkpoints/evaluation_smoke.json" report)
string(JSON role GET "${report}" policy_role)
string(JSON update GET "${report}" update)
string(JSON stopped GET "${report}" aggregates stopped.rate)
string(JSON file GET "${report}" policy_file)
string(JSON digest GET "${report}" policy_sha256)
file(SHA256 "${file}" actual)
if(NOT role STREQUAL "BEST" OR NOT update EQUAL best_update OR NOT actual STREQUAL digest OR stopped LESS 0.8)
    message(FATAL_ERROR "the versioned BEST: role ${role}, update ${update}, stopped.rate ${stopped}")
endif()
message(STATUS "BEST ${update}: stopped.rate ${stopped}")

execute_process(COMMAND "${RUN}" play --episodes 1 --project "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE played ERROR_VARIABLE errors)
if(NOT result EQUAL 0 OR NOT played MATCHES "Model BEST [^\n]*best[/\\]policy.ppokit")
    message(FATAL_ERROR "play did not take the BEST (${result}):\n${played}\n${errors}")
endif()

# The first scenario gives the run profile: up to the update of the LATEST, there is none left to do.
file(READ "${WORK}/config/c172p.json" scenario)
string(JSON scenario SET "${scenario}" training maxUpdates ${latest_update})
string(JSON scenario SET "${scenario}" training checkpointEvery 3)
file(WRITE "${WORK}/config/c172p.json" "${scenario}")
execute_process(COMMAND "${RUN}" train --resume --project "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE trained ERROR_VARIABLE errors)
math(EXPR next "${latest_update} + 1")
if(NOT result EQUAL 0 OR NOT trained MATCHES "checkpoint every 3[.]"
    OR NOT trained MATCHES "up to update ${latest_update}" OR trained MATCHES "update ${next}/"
    OR NOT trained MATCHES "Curriculum stage 13/13 'runway-heading-offset'")
    message(FATAL_ERROR "the training did not resume the versioned LATEST (${result}):\n${trained}\n${errors}")
endif()
foreach(versioned IN ITEMS policy.ppokit training.ppokit validation.json)
    file(SHA256 "${PROJECT}/checkpoints/best/${versioned}" expected)
    file(SHA256 "${WORK}/checkpoints/best/${versioned}" actual)
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "the versioned BEST changed: ${versioned}\n${trained}")
    endif()
endforeach()

# Another fleet: here, its first aircraft under another contract version.
file(READ "${WORK}/task.json" task)
string(REPLACE "\"contract\": \"c172p@9" "\"contract\": \"pc7@9" task "${task}")
file(WRITE "${WORK}/task.json" "${task}")
execute_process(COMMAND "${RUN}" eval --suite smoke --project "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(result EQUAL 0 OR NOT errors MATCHES "pc7@9")
    message(FATAL_ERROR "the network of another fleet was not refused (${result}):\n${output}\n${errors}")
endif()
file(REMOVE_RECURSE "${WORK}")
