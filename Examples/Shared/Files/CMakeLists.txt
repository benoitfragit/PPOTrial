# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Finds the files that a project reads out of its folder, around the library that asks for them.
add_library(SharedFiles STATIC src/files.hpp src/files.cpp)
target_include_directories(SharedFiles PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(SharedFiles PRIVATE ${CMAKE_DL_LIBS})
# Each library must use its own copy, which knows where that library is.
set_target_properties(SharedFiles PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

ppo_add_test(SharedFilesTests tests/files_tests.cpp SharedFiles)
