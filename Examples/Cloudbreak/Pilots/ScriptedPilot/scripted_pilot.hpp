// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Pilots/ScriptedPilot/scripted_pilot.hpp
 * @brief The scripted pilots of a team: a tactic chooses what each aircraft does, the flight
 *        laws turn it into the commands of the game.
 * @details A pilot reads the game state and never changes it. Its tactic comes from its
 * unit's red type (red_types/<name>.json): passive, patrol, fighter or striker, with or
 * without a coordination of its patrol (pincer, cover). A hunter launches its missiles, when
 * it carries some, by the reference rule (ReadyToLaunch), and every pilot but a passive one
 * breaks away from a missile that chases it. No target is ever assigned to a
 * learned aircraft: these rules are internal to the scripted team. Whatever the tactic,
 * a pilot first stays inside the arena. One object flies one team of one game: it keeps
 * what a pilot remembers during an episode (its aim error, how long its aim has held).
 */
#pragma once

#include "flight_laws.hpp"
#include "game.hpp"

#include <array>
#include <memory>
#include <random>

namespace ppo::examples::cloudbreak {

class ScriptedPilot final
{
public:
    explicit ScriptedPilot(std::shared_ptr<GameSettings const> settings);

    /**
     * @brief Starts an episode: forgets the previous one and draws each pilot's aim error.
     * @param state The game at the start of the episode.
     * @param random Generator of the episode's draws.
     */
    void Reset(GameState const& state, Side side, std::mt19937& random);

    /**
     * @brief The commands of the team at this decision step.
     * @param commands Receives the command of every living unit of the team that has a red
     *        type (its goal, the controls of the reference pilot that fly it, its trigger);
     *        the others are left as they are.
     */
    void Decide(GameState const& state, Side side, TeamCommands& commands) noexcept;

private:
    /** @brief What one pilot keeps during an episode. */
    struct Memory final
    {
        /** @brief What a passive pilot holds: its heading at the start, then the one it took to turn back from a wall, and its altitude at the start. */
        double course = 0.0;
        double cruiseAltitude = 0.0;
        /** @brief Constant error of its aim, in radians: to the right and upwards. */
        double aimErrorRight = 0.0;
        double aimErrorUp = 0.0;
        /** @brief Time its firing conditions have held, in seconds. */
        double aimHeld = 0.0;
        /** @brief A striker flies away from the objective after a pass, until it can dive again. */
        bool breakingAway = false;
        /** @brief course and cruiseAltitude are those of its start: false for a Red until it arrives (Unit::pending). */
        bool started = false;
    };

    /** @brief What a pilot decided: where to fly, and whether its aim is good enough to fire. */
    struct Intent final
    {
        FlightGoal goal{};
        bool aimed = false;
    };

    /** @brief Remembers the course and the altitude of a unit's start (Memory::started). */
    static void RememberStart(Unit const& unit, Memory& memory) noexcept;
    Intent HoldCourse(Unit const& unit, Memory const& memory, ScriptedBehaviour const& behaviour) const noexcept;
    Intent FlyPatrol(GameState const& state, Side side, std::size_t slot, ScriptedBehaviour const& behaviour) const noexcept;
    /** @brief Flies the nose onto a target, with the lead its motion asks for; aimed when a shot would be worth it. */
    Intent AimAt(Unit const& unit, Vec3 targetPosition, Vec3 targetVelocity, double targetRadius, Memory const& memory,
        RedType const& type) const noexcept;
    /** @brief Attacks an enemy aircraft; a pincer's wingmen first come at it from the sides. */
    Intent Attack(GameState const& state, Side side, std::size_t slot, Unit const& target, Memory const& memory,
        RedType const& type) const noexcept;
    /** @brief Strikes a ground objective: approach at height, dive and fire, break away, come back. */
    Intent Strike(Unit const& unit, shared::world3d::GroundObjective const& objective, Memory& memory,
        RedType const& type) const noexcept;
    /**
     * @brief Breaks away from a missile that chases the unit: level, at cruise speed, square to
     *        the missile's line of sight, with the full bank of its aircraft.
     */
    Intent Evade(Unit const& unit, Missile const& missile, ScriptedBehaviour const& behaviour) const noexcept;
    /**
     * @brief Slot of the living enemy the unit attacks, or -1: the nearest within its pursuit
     *        range, or anywhere once provoked; a coordinated patrol measures from its leader.
     */
    int ChooseTarget(GameState const& state, Side side, std::size_t slot, ScriptedBehaviour const& behaviour) const noexcept;
    /**
     * @brief Parts two teammates that fly too close: the one of lower slot climbs, the other
     *        descends. Wingmen in their wedge are farther apart than that distance.
     */
    void AvoidMates(Team const& team, std::size_t slot, FlightGoal& goal) const noexcept;

    /** @brief What KeepInside changed in a goal. */
    struct Correction final
    {
        /** @brief The heading was replaced by the way back to the centre of the arena. */
        bool turnedBack = false;
        /** @brief The climb angle was raised to move away from the floor. */
        bool pulledUp = false;
    };

    /** @brief Replaces a goal that would take the aircraft out of the arena. */
    Correction KeepInside(GameState const& state, Unit const& unit, FlightGoal& goal) const noexcept;

    std::shared_ptr<GameSettings const> settings_;
    std::array<Memory, TeamCapacity> memory_{};
    /** @brief An enemy has fired during this episode: fighters attack wherever the enemy is. */
    bool provoked_ = false;
    /** @brief Game time of the previous decision of this episode, in seconds; negative before the first. */
    double lastDecision_ = -1.0;
};

} // namespace ppo::examples::cloudbreak
