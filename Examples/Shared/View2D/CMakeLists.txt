# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# What the 2D views of Airspace and BlueDefense share: header only.
add_library(SharedView2D INTERFACE)
target_include_directories(SharedView2D INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
