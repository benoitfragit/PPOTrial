# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The entities of the world and their components.
add_library(FrameworkEntities STATIC
    data/baseentity.hpp
    data/components.hpp
    data/entity.hpp
    data/entitytypes.hpp
    data/utils.hpp
    src/entity.cpp
    src/utils.cpp)
add_library(Framework::Entities ALIAS FrameworkEntities)
target_include_directories(FrameworkEntities PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/data")
target_link_libraries(FrameworkEntities PUBLIC EnTT::EnTT)
