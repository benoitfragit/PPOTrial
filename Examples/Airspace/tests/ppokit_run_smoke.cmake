# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# RLMission and RLSNA under ppokit-run (evaluation, play, training), on a copy of the Airspace
# projects: the repository's checkpoints are never written. Each project versions its LATEST
# (checkpoints/latest: what training resumes and overwrites) and its BEST (checkpoints/best).
# Arguments: RUN (ppokit-run), SOURCE (repository root), WORK (scratch folder).
if(DEFINED ENV{PPOKIT_RUN_TEST_EXECUTABLE})
    set(RUN "$ENV{PPOKIT_RUN_TEST_EXECUTABLE}")
endif()
file(REMOVE_RECURSE "${WORK}")
foreach(folder Examples/Airspace/projects Examples/Shared/settings)
    get_filename_component(parent "${WORK}/${folder}" DIRECTORY)
    file(COPY "${SOURCE}/${folder}" DESTINATION "${parent}")
endforeach()
set(projects "${WORK}/Examples/Airspace/projects")

# The evaluation suite of a project plays the evaluator's cases: one episode per case, each
# with its score. Its mean is pinned: the score of the latest policy given by the former
# in-world Evaluator (RLMission 465.708, RLSNA 5485.94, checked equal to 1e-4 before it was
# removed), to the digits of `expected`. The other entities of a case play the BEST of their
# family, read where the agents are compiled to find it: the pinned score also shows they do.
function(check_evaluation family expected)
    execute_process(COMMAND "${RUN}" eval --project "${projects}/${family}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT result EQUAL 0 OR NOT output MATCHES "100 episodes"
        OR NOT output MATCHES "Model LATEST [^\n]*latest[/\\\\]policy.ppokit")
        message(FATAL_ERROR "${family} ppokit-run eval failed (${result}):\n${output}\n${errors}")
    endif()
    file(READ "${projects}/${family}/checkpoints/evaluation_campaign.json" report)
    string(JSON mean GET "${report}" aggregates score.mean)
    string(FIND "${mean}" "${expected}" at)
    if (NOT at EQUAL 0)
        message(FATAL_ERROR "${family}: score.mean ${mean}, the former Evaluator's notation was ${expected}...")
    endif()
    message(STATUS "${family}: score.mean ${mean}")
endfunction()

# The project may be given relative to the current folder, as in the README.
foreach(family RLMission RLSNA)
    execute_process(COMMAND "${RUN}" play --project "Examples/Airspace/projects/${family}" --episodes 1
        WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "${family}: a relative project folder does not play (${result}):\n${output}\n${errors}")
    endif()
endforeach()
execute_process(COMMAND "${RUN}" eval --project Examples/Airspace/projects/RLMission
    WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "a relative project folder cannot be evaluated (${result}):\n${output}\n${errors}")
endif()

check_evaluation(RLMission "465.70")
check_evaluation(RLSNA "5485.93")

set(project "${projects}/RLMission")

# The latest policy plays two episodes. The first starts from the world's re-initialization
# like the next ones: on the scenario's raw state it ended at its first step.
execute_process(COMMAND "${RUN}" play --project "${project}" --episodes 2 --model LATEST
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if (NOT result EQUAL 0 OR NOT output MATCHES "episode 2: return")
    message(FATAL_ERROR "ppokit-run play failed (${result}):\n${output}\n${errors}")
endif()
if (output MATCHES "episode 1: return [^,]*, 1 steps")
    message(FATAL_ERROR "the first RLMission episode ended at its first step:\n${output}")
endif()

# Without a selection, inference plays the BEST of the project.
foreach(family RLMission RLSNA)
    execute_process(COMMAND "${RUN}" play --project "${projects}/${family}" --episodes 1
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT result EQUAL 0 OR NOT output MATCHES "Model BEST [^\n]*best[/\\\\]policy.ppokit")
        message(FATAL_ERROR "${family} inference did not play its BEST (${result}):\n${output}\n${errors}")
    endif()
endforeach()

# A training of `family` resumes its versioned LATEST at `update` and saves update + 1 over it,
# in the copy; the BEST stays readable, whether or not the run promoted its own.
function(check_training family update)
    set(latest "${projects}/${family}/checkpoints/latest/training.ppokit")
    file(SHA256 "${SOURCE}/Examples/Airspace/projects/${family}/checkpoints/latest/training.ppokit" versioned)
    file(READ "${latest}" header LIMIT 4096)
    if (NOT header MATCHES "\"updates\":${update}")
        message(FATAL_ERROR "the versioned ${family} LATEST is not at update ${update}")
    endif()
    execute_process(COMMAND "${RUN}" train --project "${projects}/${family}" --updates 1
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "ppokit-run train ${family} failed (${result}):\n${output}\n${errors}")
    endif()
    math(EXPR next "${update} + 1")
    file(READ "${latest}" header LIMIT 4096)
    if (NOT header MATCHES "\"updates\":${next}")
        message(FATAL_ERROR "the ${family} run did not resume its LATEST: it is not saved at update ${next}")
    endif()
    file(SHA256 "${SOURCE}/Examples/Airspace/projects/${family}/checkpoints/latest/training.ppokit" after)
    if (NOT after STREQUAL versioned)
        message(FATAL_ERROR "the run of the copy wrote the repository's ${family} LATEST")
    endif()
    execute_process(COMMAND "${RUN}" eval --best --project "${projects}/${family}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
    if (NOT result EQUAL 0 OR NOT output MATCHES "Model BEST")
        message(FATAL_ERROR "the ${family} BEST cannot be evaluated after a training (${result}):\n${output}\n${errors}")
    endif()
endfunction()

# Training resumes the converted checkpoint (model version 127) and runs one update.
check_training(RLMission 127)
# RLSNA trains on its scenario: it resumes the converted checkpoint (model version 888).
check_training(RLSNA 888)
file(REMOVE_RECURSE "${WORK}")
