// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/pilot_observation.hpp
 * @brief The pilot's observation (CloudbreakPilot task.json): its flight, its controls, its
 *        goal, its margins to the floor and the ceiling. The same function writes it in the
 *        pilot's course and in a match, so that a frozen pilot reads in a match exactly what
 *        it learned on.
 * @details Every value is about 1 in magnitude: flight quantities are centred on the
 * aircraft's domains and softly saturated (obsnorm), angles are sines and cosines or divided
 * by the pilot's scales, errors are softly saturated beyond their scale. Everything is read in
 * the aircraft's local horizon (attitude, velocity, climb angle, altitude) and nothing tells
 * where the aircraft is over the ground: the pilot is the same anywhere. Keeping away from the
 * walls of a match is the copilot's task; the course has none (decision 171).
 *
 * | Group      | Values | What it answers                                                   |
 * |------------|--------|-------------------------------------------------------------------|
 * | flight     | 13     | How the aircraft flies: speed, altitude, angles, rates, load       |
 * | controls   | 4      | Where the filtered controls are, which lag behind the actions      |
 * | goal       | 6      | How far the goal is on each axis, and the goal itself              |
 * | navigation | 2      | What is left above the floor and below the ceiling                 |
 * | directions | 6      | Where the goal points and where it flies, in the aircraft's axes   |
 *
 * The errors and the directions tell the same thing twice, on purpose: the errors are what the
 * rewards measure, the directions say which way to pull once the aircraft is banked
 * (FlightControl3D shows its pilot the same, decision 136).
 */
#pragma once

#include "pilot_course.hpp"

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief Values of the pilot's observation (task.json of CloudbreakPilot). */
std::size_t PilotObservationSize() noexcept;

/**
 * @brief Writes the observation of a pilot flying `unit` towards `goal`.
 * @param unit The aircraft: its flight and its filtered controls.
 * @param goal The goal its next action is for.
 * @param domains Usual ranges of the aircraft type, which centre and scale its flight values.
 * @param arena The floor and the ceiling of the flight: the course's arena, or the match's.
 * @param settings Scales of the errors and margins; those the policy was trained with.
 * @param out PilotObservationSize() values.
 */
void WritePilotObservation(Unit const& unit, FlightGoal const& goal, FlightDomains const& domains,
    shared::world3d::Arena const& arena, PilotSettings const& settings, float* out) noexcept;

} // namespace ppo::examples::cloudbreak
