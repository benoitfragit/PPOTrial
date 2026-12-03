/**
 * @file Examples/Cloudbreak/Pilots/ScriptedPilot/scripted_pilot.hpp
 * @brief The scripted pilots of a team: a tactic chooses what each aircraft does, the flight
 *        laws turn it into the commands of the game.
 * @details A pilot reads the game state and never changes it. Its tactic comes from its
 * unit's red type (red_types/<name>.json): passive, patrol or fighter. Whatever the tactic,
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
     *        type; the others are left as they are.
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
    };

    /** @brief What a pilot decided: where to fly, and whether its aim is good enough to fire. */
    struct Intent final
    {
        FlightGoal goal{};
        bool aimed = false;
    };

    Intent HoldCourse(Unit const& unit, Memory const& memory, ScriptedBehaviour const& behaviour) const noexcept;
    Intent FlyPatrol(GameState const& state, Side side, std::size_t slot, ScriptedBehaviour const& behaviour) const noexcept;
    Intent Attack(Unit const& unit, Unit const& target, Memory const& memory, RedType const& type) const noexcept;
    /** @brief Slot of the living enemy the unit attacks, or -1: the nearest within its pursuit range, or anywhere once provoked. */
    int ChooseTarget(GameState const& state, Side side, Unit const& unit, ScriptedBehaviour const& behaviour) const noexcept;
    /**
     * @brief Replaces a goal that would take the aircraft out of the arena.
     * @return True when the goal's heading was replaced by the way back to the centre.
     */
    bool KeepInside(GameState const& state, Unit const& unit, FlightGoal& goal) const noexcept;

    std::shared_ptr<GameSettings const> settings_;
    std::array<Memory, TeamCapacity> memory_{};
    /** @brief An enemy has fired during this episode: fighters attack wherever the enemy is. */
    bool provoked_ = false;
};

} // namespace ppo::examples::cloudbreak
