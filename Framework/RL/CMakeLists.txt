# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# What the world asks of an agent and of its policy: header only.
add_library(FrameworkAgents INTERFACE)
add_library(Framework::Agents ALIAS FrameworkAgents)
target_include_directories(FrameworkAgents INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
