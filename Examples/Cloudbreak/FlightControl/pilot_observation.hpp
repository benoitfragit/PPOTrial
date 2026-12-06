/**
 * @file Examples/Cloudbreak/FlightControl/pilot_observation.hpp
 * @brief The pilot's observation (CloudbreakPilot task.json): its flight, its controls, its
 *        goal, its margins to the arena's limits. The same function writes it in the pilot's
 *        course and in a match, so that a frozen pilot reads in a match exactly what it
 *        learned on.
 * @details Every value is about 1 in magnitude: flight quantities are centred on the
 * aircraft's domains and softly saturated (obsnorm), angles are sines and cosines or divided
 * by the pilot's scales, errors are softly saturated beyond their scale.
 */
#pragma once

#include "pilot_course.hpp"

#include <cstddef>

namespace ppo::examples::cloudbreak {

/** @brief Values of the pilot's observation (task.json of CloudbreakPilot). */
std::size_t PilotObservationSize() noexcept;

/**
 * @brief Writes the observation of a pilot flying `unit` towards `goal`.
 * @param arena The limits of the flight: the course's arena, or the match's.
 * @param out PilotObservationSize() values.
 */
void WritePilotObservation(Unit const& unit, FlightGoal const& goal, FlightDomains const& domains,
    shared::world3d::Arena const& arena, PilotSettings const& settings, float* out) noexcept;

} // namespace ppo::examples::cloudbreak
