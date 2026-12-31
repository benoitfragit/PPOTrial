# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The installation of the tests (cmake/Install.cmake), made again: nothing stays of the former one.
# Arguments: BUILD (build folder), CONFIG (Debug, Release...), TREE (folder of the installation).
file(REMOVE_RECURSE "${TREE}/Examples")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BUILD}" --config "${CONFIG}" --prefix "${TREE}"
    --component projects COMMAND_ERROR_IS_FATAL ANY)
