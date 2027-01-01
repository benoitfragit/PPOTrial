# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# The pilot's task (projects/CloudbreakPilot/task.json) and its course: goals to hold, the
# pilot's observation and rewards. No game knowledge beyond one aircraft of the game.
add_library(CloudbreakPilotCourse STATIC
    pilot_course.hpp
    pilot_course.cpp
    pilot_observation.hpp
    pilot_observation.cpp)
add_library(Cloudbreak::PilotCourse ALIAS CloudbreakPilotCourse)
target_include_directories(CloudbreakPilotCourse PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(CloudbreakPilotCourse PUBLIC Cloudbreak::FlightLaws Cloudbreak::PilotTaskLayout)

# The pilot of a camp in a match: the reference laws, or a frozen neural pilot (inference only).
add_library(CloudbreakGoalPilot STATIC
    goal_pilot.hpp
    goal_pilot.cpp)
add_library(Cloudbreak::GoalPilot ALIAS CloudbreakGoalPilot)
target_link_libraries(CloudbreakGoalPilot PUBLIC Cloudbreak::PilotCourse
    PRIVATE PPOKit::Network PPOKit::Schema PPOKit::Artifacts)
