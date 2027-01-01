# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The cases that the evaluator plays, and their scores.
add_library(AirspaceEvaluation STATIC
    evaluation_campaign.hpp
    evaluation_campaign.cpp)
add_library(Airspace::Evaluation ALIAS AirspaceEvaluation)
target_include_directories(AirspaceEvaluation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(AirspaceEvaluation PUBLIC Framework::World PRIVATE Airspace::Bindings Airspace::World Shared::World2D)
