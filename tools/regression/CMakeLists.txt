# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Compares two versions of the repository bit for bit (compare_trees.py).
add_executable(project_trace EXCLUDE_FROM_ALL project_trace.cpp)
target_link_libraries(project_trace PRIVATE
    PPOKit::Network PPOKit::Evaluation PPOKit::Schema PPOKit::Artifacts PPOKit::Training)
