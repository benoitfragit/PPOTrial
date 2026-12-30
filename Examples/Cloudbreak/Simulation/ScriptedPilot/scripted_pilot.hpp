// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/ScriptedPilot/scripted_pilot.hpp
 * @brief The scripted pilots of a team: a tactic chooses what each aircraft does, the flight
 *        laws turn it into the commands of the game.
 * @details A pilot reads the game state and never changes it. Its tactic comes from its
 * unit's red type (`config/red_types/<name>.json`): passive, patrol, fighter or striker, with or
 * without a coordination of its patrol (pincer, cover). A hunter launches its missiles, when
 * it carries some, by the reference rule (ReadyToLaunch), and every pilot but a passive one
 * breaks away from a missile that chases it. No target is ever assigned to a
 * learned aircraft: these rules are internal to the scripted team. Whatever the tactic,
 * a pilot first stays inside the arena. One object flies one team of one game: it keeps
 * what a pilot remembers during an episode (its aim error, how long its aim has held).
 *
 * What it is for:
 *
 * - it is the opponent of the curriculum before self-play. Its types go from a drone that only
 *   flies straight to coordinated fighters, which lets the stages grow harder step by step; its
 *   rules are fixed, so a success rate means the same from one run to the next;
 * - it is the yardstick of the learned copilot: Tools/cloudbreak_reward_audit.cpp flies the
 *   Blues with these rules, through the same goals a policy gives, to see what the rewards and
 *   the stages are worth in the hands of a pilot that knows what it is doing.
 *
 * Tactics (settings.hpp, Tactic):
 *
 * | Tactic  | No target                      | Target                                             |
 * |---------|--------------------------------|----------------------------------------------------|
 * | Passive | Holds its heading and altitude | Never attacks, never evades                        |
 * | Patrol  | Flies its racetrack or wedge   | Never attacks, evades                              |
 * | Fighter | Flies its racetrack or wedge   | Attacks within its pursuit range, evades           |
 * | Striker | (as a fighter)                 | Strikes the objective while it stands, evades      |
 *
 * The gun branches (AimAt, Memory::aimHeld, the trigger) serve no type of the project since the
 * missile became its only weapon (decision 145); the tests fly them with a type of their own.
 *
 * Read next: scripted_pilot.cpp (Decide gives the order of the rules), flight_laws.hpp (how a
 * goal is flown), missile_rules.hpp (ReadyToLaunch, LockTarget).
 */
#pragma once

#include "flight_laws.hpp"
#include "game.hpp"

#include <array>
#include <memory>
#include <random>

namespace ppo::examples::cloudbreak {

/** @brief The pilots of one scripted team, and what they remember of the episode. */
class ScriptedPilot final
{
public:
    /** @brief A team that flies by the settings of the game (red types, scripted pilot, patrol). */
    explicit ScriptedPilot(std::shared_ptr<GameSettings const> settings);

    /**
     * @brief Starts an episode: forgets the previous one and draws each pilot's aim error.
     * @param state The game at the start of the episode.
     * @param side The camp this object flies.
     * @param random Generator of the episode's draws; Decide draws nothing.
     */
    void Reset(GameState const& state, Side side, std::mt19937& random);

    /**
     * @brief The commands of the team at this decision step.
     * @details It may be called at every step of the game (the Reds) or less often (a reference
     *          copilot): what is counted in time is counted in game seconds, not in calls.
     * @param state The game at this step.
     * @param side The camp this object flies.
     * @param commands Receives the command of every living unit of the team that has a red
     *        type (its goal, the controls of the reference pilot that fly it, its trigger);
     *        the others are left as they are.
     */
    void Decide(GameState const& state, Side side, TeamCommands& commands) noexcept;

private:
    /** @brief What one pilot keeps during an episode. */
    struct Memory final
    {
        /**
         * @brief Heading a passive pilot holds, in radians: that of its start, then the one it
         *        took to turn back from a wall.
         */
        double course = 0.0;
        /** @brief Altitude a passive pilot holds, in metres: that of its start. */
        double cruiseAltitude = 0.0;
        /** @brief Constant error of its gun's aim to the right, in radians, drawn at the start of the episode. */
        double aimErrorRight = 0.0;
        /** @brief The same upwards, in radians. */
        double aimErrorUp = 0.0;
        /** @brief Time its firing conditions have held, in seconds. */
        double aimHeld = 0.0;
        /** @brief A striker flies away from the objective after a pass, until it can dive again. */
        bool breakingAway = false;
        /** @brief course and cruiseAltitude are set: false for a Red until it arrives (Unit::pending). */
        bool started = false;
    };

    /** @brief What a pilot decided: where to fly, and whether its aim is good enough to fire. */
    struct Intent final
    {
        /** @brief Where to fly: the same goal a copilot gives. */
        FlightGoal goal{};
        /** @brief The gun would hit from here; always false without a gun. */
        bool aimed = false;
    };

    /** @brief Remembers the course and the altitude of a unit's start (Memory::started). */
    static void RememberStart(Unit const& unit, Memory& memory) noexcept;
    /** @brief A passive pilot: its remembered heading and altitude, at cruise speed. */
    Intent HoldCourse(Unit const& unit, Memory const& memory, ScriptedBehaviour const& behaviour) const noexcept;
    /** @brief The patrol: a leader follows its racetrack, a wingman its place in the wedge. */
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
     * @details Chosen again at every decision, with no memory of the last choice. It is where to
     *          fly, not whom the missile takes: the missile locks what is nearest the nose.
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

    /** @brief The rules of the game and the red types. */
    std::shared_ptr<GameSettings const> settings_;
    /** @brief What each pilot remembers, by slot. */
    std::array<Memory, TeamCapacity> memory_{};
    /** @brief An enemy has fired or launched during this episode: fighters attack wherever the enemy is. */
    bool provoked_ = false;
    /** @brief Game time of the previous decision of this episode, in seconds; negative before the first. */
    double lastDecision_ = -1.0;
};

} // namespace ppo::examples::cloudbreak
