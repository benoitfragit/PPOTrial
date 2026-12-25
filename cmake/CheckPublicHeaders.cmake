# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# PPOTrial is an ordinary client of PPOStudio: its C++ includes only the public headers of the
# SDK, never the engine (networks, learners, rl_tools), which runs in ppokit_graph_network.
# The SDK installs both until PPOStudio 2.0, so this script refuses the headers of the engine:
#   cmake -DSOURCE=<repository> -P cmake/CheckPublicHeaders.cmake
# A header missing below may be used once the public list of PPOStudio
# (cmake/PublicHeaders.cmake of its repository) has it: add it here too.
cmake_minimum_required(VERSION 3.19)

set(public_headers
    ppokit/artifacts/artifact.hpp
    ppokit/artifacts/random_state.hpp
    ppokit/artifacts/sha256.hpp
    ppokit/component/native_module.hpp
    ppokit/component/sdk.hpp
    ppokit/environment/environment_library.hpp
    ppokit/environment/run_profile.h
    ppokit/environment/sdk.hpp
    ppokit/eval/best_store.hpp
    ppokit/network/network_library.hpp
    ppokit/runtime/curriculum.hpp
    ppokit/schema/project.hpp
    ppokit/schema/task_schema.hpp
    ppokit/view/frames.hpp
    ppokit/view/replay.hpp
    ppokit/view/sdk.hpp
    ppokit/view/view_library.hpp)

set(patterns)
foreach(folder IN ITEMS Examples Framework tests tools)
    foreach(extension IN ITEMS h hh hpp hxx inl ipp tpp c cc cpp cxx in)
        list(APPEND patterns "${SOURCE}/${folder}/*.${extension}")
    endforeach()
endforeach()
file(GLOB_RECURSE sources LIST_DIRECTORIES FALSE RELATIVE "${SOURCE}" ${patterns})
if (NOT sources)
    message(FATAL_ERROR "No C++ file under '${SOURCE}': give the repository with -DSOURCE=")
endif()

set(refused 0)
foreach(source IN LISTS sources)
    file(STRINGS "${SOURCE}/${source}" lines REGEX "^[ \t]*#[ \t]*include[ \t]*[<\"][^>\"]*(ppokit/|rl_tools[/.])")
    foreach(line IN LISTS lines)
        string(REGEX REPLACE "^[^<\"]*[<\"]([^>\"]*)[>\"].*$" "\\1" header "${line}")
        if (NOT header IN_LIST public_headers)
            message(SEND_ERROR "${source} includes ${header}, which is not a public header of PPOStudio")
            math(EXPR refused "${refused} + 1")
        endif()
    endforeach()
endforeach()
if (refused EQUAL 0)
    list(LENGTH sources count)
    message(STATUS "${count} C++ files include only public headers of PPOStudio")
endif()
