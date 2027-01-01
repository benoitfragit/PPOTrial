# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Six aircraft from 30 to 80 m/s: four are taught, two only fly in evaluation.
ppo_add_environment(fleet_environment TASK "${MULTI_AIRCRAFT_PROJECTS}/Fleet/task.json"
    SOURCES mixed_environment_library.hpp fleet_environment_library.cpp
    LIBRARIES Flight::Environment Flight::Rewards nlohmann_json::nlohmann_json PPOKit::Schema)
