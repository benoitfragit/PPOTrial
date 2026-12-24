# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Included by the smokes that copy a project: in a copy of projects/Cloudbreak, names the neural
# pilot of config/mission_control.json by its path in the repository, since the project's
# relative path ("../CloudbreakPilot") does not lead to it from the copy.
# PROJECT is the project copied (the smokes' argument).
function(point_pilot_at_repository copy)
    set(file "${copy}/config/mission_control.json")
    if (NOT EXISTS "${file}")
        return()
    endif()
    file(READ "${file}" mission)
    string(JSON kind GET "${mission}" pilot kind)
    if (NOT kind STREQUAL "neural")
        return()
    endif()
    string(JSON pilot GET "${mission}" pilot project)
    get_filename_component(pilot "${PROJECT}/${pilot}" ABSOLUTE)
    string(JSON mission SET "${mission}" pilot project "\"${pilot}\"")
    file(WRITE "${file}" "${mission}")
endfunction()
