# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# cmake/InstallFiles.cmake on a small project: an installation follows the repository, and never loses
# a training nor a setting changed in the copy.
# Argument: WORK (scratch folder).
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/InstallFiles.cmake")
cmake_policy(VERSION 3.24)
file(REMOVE_RECURSE "${WORK}")
set(source "${WORK}/repository/Game")
set(copy "${WORK}/install/Game")

# expect(<what> <file>=<content>...): the copy holds exactly these files, with these contents.
function(expect what)
    set(expected)
    foreach(item IN LISTS ARGN)
        string(REGEX MATCH "^([^=]+)=(.*)$" parts "${item}")
        list(APPEND expected "${CMAKE_MATCH_1}")
        set(content "nothing")
        if (EXISTS "${copy}/${CMAKE_MATCH_1}")
            file(READ "${copy}/${CMAKE_MATCH_1}" content)
        endif()
        if (NOT content STREQUAL CMAKE_MATCH_2)
            message(FATAL_ERROR "${what}: ${CMAKE_MATCH_1} holds '${content}', not '${CMAKE_MATCH_2}'")
        endif()
    endforeach()
    file(GLOB_RECURSE found RELATIVE "${copy}" "${copy}/*")
    list(REMOVE_ITEM found .installed)
    list(SORT found)
    list(SORT expected)
    if (NOT found STREQUAL expected)
        message(FATAL_ERROR "${what}: the copy holds ${found}, not ${expected}")
    endif()
endfunction()

file(WRITE "${source}/project.json" "project 1")
file(WRITE "${source}/config/rules.json" "rules 1")
file(WRITE "${source}/checkpoints/best/policy.ppokit" "best 1")
file(WRITE "${source}/checkpoints/latest/policy.ppokit" "latest 1")
file(WRITE "${source}/.gitignore" "local")
file(WRITE "${source}/runtime/game.dll" "local")
file(WRITE "${source}/game.dll" "local")
file(WRITE "${source}/checkpoints/latest/.ppokit-writer.lock" "local")
file(WRITE "${source}/checkpoints/latest/archive/policy.ppokit" "local")
ppo_install_files("${source}" "${copy}")
expect("a first installation copies the project" "project.json=project 1" "config/rules.json=rules 1"
    "checkpoints/best/policy.ppokit=best 1" "checkpoints/latest/policy.ppokit=latest 1")

file(WRITE "${source}/project.json" "project 2")
file(WRITE "${source}/config/extra.json" "extra 1")
file(WRITE "${source}/checkpoints/best/policy.ppokit" "best 2")
file(REMOVE "${source}/config/rules.json")
ppo_install_files("${source}" "${copy}")
expect("what nobody changed follows the repository" "project.json=project 2" "config/extra.json=extra 1"
    "checkpoints/best/policy.ppokit=best 2" "checkpoints/latest/policy.ppokit=latest 1")

# A training, a setting and a note in the copy; then the repository changes too, twice.
file(WRITE "${copy}/checkpoints/latest/policy.ppokit" "trained")
file(WRITE "${copy}/config/extra.json" "mine")
file(WRITE "${copy}/notes.txt" "notes")
foreach(version IN ITEMS 3 4)
    file(WRITE "${source}/project.json" "project ${version}")
    file(WRITE "${source}/config/extra.json" "extra ${version}")
    file(WRITE "${source}/checkpoints/best/policy.ppokit" "best ${version}")
    file(WRITE "${source}/checkpoints/latest/training.ppokit" "training ${version}")
    ppo_install_files("${source}" "${copy}")
    expect("a change in the copy stays, and the models stay together" "project.json=project ${version}"
        "config/extra.json=mine" "notes.txt=notes" "checkpoints/best/policy.ppokit=best 2"
        "checkpoints/latest/policy.ppokit=trained")
endforeach()

file(REMOVE_RECURSE "${copy}/checkpoints")
file(REMOVE "${copy}/config/extra.json")
ppo_install_files("${source}" "${copy}")
expect("what was deleted comes back from the repository" "project.json=project 4" "config/extra.json=extra 4"
    "notes.txt=notes" "checkpoints/best/policy.ppokit=best 4" "checkpoints/latest/policy.ppokit=latest 1"
    "checkpoints/latest/training.ppokit=training 4")

# Models that a training added where the repository had none (PC7 versions its BEST only).
file(REMOVE_RECURSE "${source}/checkpoints/latest" "${copy}")
ppo_install_files("${source}" "${copy}")
file(WRITE "${copy}/checkpoints/latest/policy.ppokit" "trained")
file(WRITE "${source}/checkpoints/latest/policy.ppokit" "latest 5")
file(WRITE "${source}/checkpoints/best/policy.ppokit" "best 5")
ppo_install_files("${source}" "${copy}")
expect("the models of a first training stay together" "project.json=project 4" "config/extra.json=extra 4"
    "checkpoints/best/policy.ppokit=best 4" "checkpoints/latest/policy.ppokit=trained")

# Models trained in the repository itself, then a repository that goes back to its own.
function(git)
    execute_process(COMMAND git -c user.name=test -c user.email=test@localhost -c commit.gpgsign=false ${ARGN}
        WORKING_DIRECTORY "${source}/.." OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
endfunction()
git(init --quiet)
git(add .)
git(commit --quiet -m "delivered")
file(REMOVE_RECURSE "${copy}")
file(WRITE "${source}/checkpoints/latest/policy.ppokit" "trained before")
ppo_install_files("${source}" "${copy}")
ppo_install_files("${source}" "${copy}")
git(checkout --quiet -- .)
ppo_install_files("${source}" "${copy}")
expect("a training made in the repository stays in the copy" "project.json=project 4" "config/extra.json=extra 4"
    "checkpoints/best/policy.ppokit=best 5" "checkpoints/latest/policy.ppokit=trained before")
file(REMOVE_RECURSE "${copy}/checkpoints")
ppo_install_files("${source}" "${copy}")
file(WRITE "${source}/checkpoints/latest/policy.ppokit" "latest 6")
git(commit --quiet --all -m "another model")
ppo_install_files("${source}" "${copy}")
expect("the models that the repository delivers follow it" "project.json=project 4" "config/extra.json=extra 4"
    "checkpoints/best/policy.ppokit=best 5" "checkpoints/latest/policy.ppokit=latest 6")

# --prefix <repository>: the project is its own copy.
ppo_install_files("${source}" "${source}")
if (EXISTS "${source}/.installed")
    message(FATAL_ERROR "an installation in the repository changes the project")
endif()
file(REMOVE_RECURSE "${WORK}")
