// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_landing.hpp
 * @brief Ground-contact detection, touchdown limits and crash diagnostics.
 *
 * Role in the chain: JSBSim state -> **contact and crash rules** -> mission. These pure
 * functions decide whether a physics substep touched the ground and whether that contact
 * was safe. Sink, speed and attitude limits are checked on both snapshots around the substep
 * (before and after), because a hard contact can bounce within one step; gear, structural
 * contact and the landable surface are read after it.
 *
 * Contact detection: native JSBSim wheel and structure contacts first; only when the wheel
 * samples are missing, a geometric fallback compares the height above the deck (or the sea
 * outside it) with MissionSettings::contactHeightMeters.
 *
 * Not here: the episode state machine (flight_mission.cpp) and the reward values
 * (flight_reward.cpp).
 *
 * Read next: flight_landing.cpp, flight_mission.cpp.
 */
#pragma once

#include "runway_geometry.hpp"

namespace ppo::examples::flight {

/**
 * @brief Time flown against the command after which a flight is lost, in seconds.
 *
 * A flight 90 degrees off loses half a second per second. A good flight, holding lap included, stays
 * near 1 s. Without this limit, an aircraft that ignores a turn flies on for up to 15 minutes: the
 * episode teaches nothing more, and its cost of several hundred points hides the others from the critic.
 */
inline constexpr double MaximumWrongWaySeconds = 10.0;

/**
 * @brief Ground lost again on the way to the runway after which a flight is lost, in metres.
 *
 * In a turn the command leads the track by a few degrees only, so flying straight away from a gate costs
 * almost no wrong-way time; neither does flying on beyond the runway. Both lengthen the remaining path.
 * The widest turn of a good flight loses a few hundred metres.
 */
inline constexpr double MaximumSetbackMeters = 2000.0;

/**
 * @brief Detects the first physical contact with the deck or the sea.
 * @param config Episode configuration and runway pose.
 * @param aircraft Aircraft state after a physics substep.
 * @return True for native wheel or structure contact, a belly contact with the gear not locked
 *     down, or a geometric fallback without wheel data.
 */
bool ContactDetected(Config const& config, AircraftState const& aircraft) noexcept;

/** @brief Whether every native wheel lies on the landable surface (true without wheel data). */
bool WheelsInside(Config const& config, AircraftState const& aircraft) noexcept;

/** @brief Whether every native wheel is in contact with the ground (weight on wheels without wheel data). */
bool AllWheelsDown(AircraftState const& aircraft) noexcept;

/**
 * @brief Checks every crash condition of a substep: the only place where these limits are written.
 *
 * The mission ends the episode from this report, and the crash panel shows the same one.
 * @param config Episode configuration and runway pose.
 * @param mission Mission state used by the crash checks: phase and route progress.
 * @param guidance Guidance of `after`: its position relative to the runway.
 * @param before Aircraft state before the substep.
 * @param after Aircraft state after the substep.
 * @param contact Whether the contact detector fired.
 * @return One condition per CrashReason; angles are reported in degrees.
 */
CrashDiagnostic DiagnoseCrash(Config const& config, MissionState const& mission, Guidance const& guidance,
    AircraftState const& before, AircraftState const& after, bool contact) noexcept;

/** @brief Whether the flight leaves its episode limits, distance or altitude: alone, they truncate it. */
bool OutsideLimits(CrashDiagnostic const& report) noexcept;

/** @brief Whether the flight crashes: any failed condition other than the episode limits. */
bool Crashed(CrashDiagnostic const& report) noexcept;

} // namespace ppo::examples::flight
