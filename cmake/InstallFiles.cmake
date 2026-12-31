# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Run by cmake --install (Install.cmake): copies the files of a project in the installation without
# ever losing what was changed there.
#   - The copy keeps the list of its files with the SHA-256 they were installed with (.installed). A
#     file that still has this SHA-256 follows the repository; another one was changed, by the Studio,
#     a training or by hand, and stays.
#   - The models of checkpoints/ belong together: once a training changed one, they all stay. So do
#     those that git shows as changed in the repository, trained there before install/ existed: once
#     copied, they stay, even if the repository goes back to its own.
#   - What was deleted comes back: to take the version of the repository, delete the file (for a model,
#     the whole checkpoints/) or the whole copy, then install.
cmake_policy(VERSION 3.24)

# Not in the copy: what cmake --install puts there itself, and what a run leaves for itself only.
set(PPO_NOT_INSTALLED "^runtime/" "^[^/]+\\.(dll|so)$" "(^|/)\\.gitignore$" "/\\.ppokit-writer\\.lock$"
    "^checkpoints/(.*/)?(archive|opponent|tune|\\.evaluation)/")

# ppo_sha256(<file> <variable>): empty for a file that does not exist.
function(ppo_sha256 file variable)
    set(sha256 "")
    if (EXISTS "${file}")
        file(SHA256 "${file}" sha256)
    endif()
    set(${variable} "${sha256}" PARENT_SCOPE)
endfunction()

# ppo_install_files(<folder of the repository> <its copy>)
function(ppo_install_files source copy)
    file(MAKE_DIRECTORY "${copy}")
    file(REAL_PATH "${source}" source)
    file(REAL_PATH "${copy}" copy)
    if (source STREQUAL copy)
        # Installed in the repository itself (--prefix <repository>, in CI): only the DLLs are missing.
        return()
    endif()

    file(GLOB_RECURSE files RELATIVE "${source}" "${source}/*")
    foreach(pattern IN LISTS PPO_NOT_INSTALLED)
        list(FILTER files EXCLUDE REGEX "${pattern}")
    endforeach()
    # The last installation: "<SHA-256> <file>" for each file.
    set(lines)
    if (EXISTS "${copy}/.installed")
        file(STRINGS "${copy}/.installed" lines ENCODING UTF-8)
    endif()
    foreach(line IN LISTS lines)
        string(SUBSTRING "${line}" 0 64 sha256)
        string(SUBSTRING "${line}" 65 -1 file)
        set("installed_${file}" "${sha256}")
        list(APPEND files "${file}")
    endforeach()
    list(REMOVE_DUPLICATES files)

    execute_process(COMMAND git status --porcelain -- checkpoints WORKING_DIRECTORY "${source}"
        OUTPUT_VARIABLE trained_in_repository ERROR_QUIET)
    set(trained OFF)
    if (EXISTS "${copy}/checkpoints")
        foreach(file IN LISTS files)
            ppo_sha256("${copy}/${file}" here)
            if (file MATCHES "^checkpoints/" AND NOT here STREQUAL "${installed_${file}}")
                set(trained ON)
            endif()
        endforeach()
    endif()

    set(record "")
    set(copied 0)
    set(kept)
    set(outdated)
    foreach(file IN LISTS files)
        ppo_sha256("${source}/${file}" new)
        ppo_sha256("${copy}/${file}" here)
        set(installed "${installed_${file}}")
        if (here STREQUAL new)
            # Nothing to do.
        elseif ((trained AND file MATCHES "^checkpoints/") OR NOT (here STREQUAL "" OR here STREQUAL installed))
            string(REGEX REPLACE "^checkpoints/.*" "checkpoints/" shown "${file}")
            list(APPEND kept "${shown}")
            if (NOT new STREQUAL installed)
                list(APPEND outdated "${shown}")
            endif()
            # Its line does not change: the next installation will see the change too.
            if (NOT new STREQUAL "")
                set(new "${installed}")
            endif()
        elseif (new STREQUAL "")
            # It left the repository.
            file(REMOVE "${copy}/${file}")
        else()
            get_filename_component(folder "${copy}/${file}" DIRECTORY)
            file(MAKE_DIRECTORY "${folder}")
            file(COPY_FILE "${source}/${file}" "${copy}/${file}")
            math(EXPR copied "${copied} + 1")
        endif()
        if (trained_in_repository AND file MATCHES "^checkpoints/" AND NOT new STREQUAL "")
            # Not the SHA-256 of the file: the next installation will see a change.
            string(REPEAT "0" 64 new)
        endif()
        if (NOT new STREQUAL "")
            string(APPEND record "${new} ${file}\n")
        endif()
    endforeach()
    file(WRITE "${copy}/.installed" "${record}")

    get_filename_component(name "${source}" NAME)
    if (copied)
        message(STATUS "${name}: ${copied} file(s) copied")
    endif()
    list(REMOVE_DUPLICATES kept)
    list(REMOVE_DUPLICATES outdated)
    if (kept)
        list(JOIN kept ", " text)
        message(STATUS "${name}: changed in ${copy}, kept: ${text}")
    endif()
    if (outdated)
        list(JOIN outdated ", " text)
        message(STATUS "${name}: the repository has another version of ${text}: to take it, delete yours and install again")
    endif()
endfunction()
