// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Game/state.hpp
 * @brief The state of a Cloudbreak game: plain data, copied to make a snapshot.
 * @details Everything the observation and the rewards read is here, and nothing else: the
 * JSBSim executives stay in the Game. A GameState is copied before a step and compared with
 * the state after it (rewards are functions of the two). Storage is fixed-capacity.
 *
 * Teams are indexed by camp (TeamIndex); units by their slot in the team, which is also the
 * agent row of a learned team. Patrols follow the slots: patrol p holds slots 3p, 3p+1, 3p+2.
 */
#pragma once

#include "aircraft3d.hpp"
#include "ballistics.hpp"
#include "capacities.hpp"
#include "racetrack.hpp"
#include "world3d.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ppo::examples::cloudbreak {

using shared::world3d::Side;

/** @brief What a stage asks of the learned team. */
enum class Mission : std::uint8_t
{
    /** @brief Fly: no task, the episode is judged on a flight held without loss. */
    Fly,
    /** @brief Patrol: every living leader validates its laps. */
    Patrol,
    /** @brief Combat: the learned team wins by putting every Red out of the game. */
    Combat,
};

/** @brief How an episode stands or ended. */
enum class Outcome : std::uint8_t
{
    Running,
    /** @brief A patrol mission was accomplished. */
    MissionSuccess,
    /** @brief The learned team won: every Red is out of the game, or the Reds' objective is destroyed. */
    Victory,
    /** @brief Every aircraft of the learned team was lost, or its objective was destroyed. */
    Defeat,
    /** @brief The time limit was reached: a draw, an end of the mission like the others for the learner. */
    TimeLimit,
};

/** @brief Why an aircraft left the game. */
enum class LossCause : std::uint8_t
{
    None,
    Collision,
    /** @brief Its last hit point was taken by a bullet. */
    Shot,
    /** @brief Its last hit point was worn away in a hostile zone. */
    Zone,
    /** @brief Crossed a limit of the arena, or its flight model left its valid domain. */
    Boundary,
};

enum class Role : std::uint8_t
{
    Leader,
    Wingman,
};

/** @brief Number of control actions of a pilot: pitch, roll, yaw, power. */
inline constexpr std::size_t ControlActions = 4;

/** @brief What happened to a unit during the last step (cleared at the start of each step). */
struct UnitStepEvents final
{
    /** @brief The unit was lost during this step (see Unit::loss). */
    bool lost = false;
    /**
     * @brief Gates of its racetrack the unit, a leader in patrol mode, crossed in order during
     *        this step, the gate that closes a lap included; the gate that opens a lap is not one.
     */
    int gatesValidated = 0;
    /**
     * @brief Gates of a lap in progress the unit lost during this step: the lap was broken
     *        (corridor left, track flown backwards, a gate missed). They had been validated.
     */
    int gatesForfeited = 0;
    /** @brief A round left the unit's gun at this step. */
    bool fired = false;
    /**
     * @brief The round that left at this step was fired by an assisted gun
     *        (StageSettings::gunAssist), not at the pilot's request.
     */
    bool assistedShot = false;
    /** @brief A missile left the unit at this step. */
    bool launched = false;
    /**
     * @brief The missile that left at this step was launched by an assisted launcher
     *        (StageSettings::missileAssist), not at the copilot's request.
     */
    bool assistedLaunch = false;
    /** @brief Hits of the unit's bullets and missiles on enemy aircraft, and on its teammates, during this step. */
    int hitsDealt = 0;
    int friendlyHits = 0;
    /** @brief Hits of the unit's missiles during this step; each also counts in hitsDealt. */
    int missileHits = 0;
    /** @brief Hits the unit received during this step, whoever fired. */
    int hitsTaken = 0;
    /** @brief Hits of the unit's missiles (or bullets) on the enemy's ground objective during this step. */
    int objectiveHits = 0;
    /**
     * @brief Quality of the round that left the unit's gun at this step, in [0, 1], 0 without
     *        one: 2^(-miss / near-miss radius), where miss is how near the round will pass to
     *        the nearest living enemy aircraft if that one keeps its velocity (the real bullet,
     *        with drag and gravity). 1 on the enemy, one half at the radius.
     */
    double shotQuality = 0.0;
};

/**
 * @brief What a pilot is asked to fly: the setpoints of the interface between a copilot
 *        (MissionControl) and a pilot (FlightControl). Absolute values, in SI units.
 */
struct FlightGoal final
{
    /** @brief True heading to take, in radians. */
    double heading{};
    /** @brief Angle of the flight path above the horizon to take, in radians. */
    double climbAngle{};
    /** @brief Airspeed to hold, in m/s. */
    double airspeed{};
};

/**
 * @brief One aircraft of a team. A slot below Team::count is in one of three states: pending
 *        (a scripted Red waiting for its arrival: neither present nor alive, never lost),
 *        active (present and alive) or out of the game (present, not alive, with a loss).
 *        Slots from Team::count on are unused.
 */
struct Unit final
{
    /** @brief The slot holds an aircraft of this episode that has arrived. */
    bool present = false;
    /**
     * @brief A Red that arrives later in the episode (StageSettings::redArrival). It is in no
     *        rule, observation, mask, metric or picture until it arrives: only its red type,
     *        its arrival instant and its placement seed are known, to the game alone.
     */
    bool pending = false;
    /** @brief Instant of a pending Red's arrival, in seconds after the episode's start. */
    double arrivalSeconds = 0.0;
    /** @brief Seed of the draws that place a pending Red at its arrival, drawn at the episode's start. */
    std::uint32_t arrivalSeed = 0;
    /** @brief Still in the game; a lost aircraft never comes back during the episode. */
    bool alive = false;
    LossCause loss = LossCause::None;
    /** @brief Measured flight state (the last one before a loss). */
    shared::aircraft3d::AircraftState flight{};
    /** @brief Filtered controls applied to the flight model. */
    shared::aircraft3d::FlightControls controls{};
    /** @brief Control actions of the pilot at the last step and at the one before, in [-1, 1]. */
    std::array<double, ControlActions> action{};
    std::array<double, ControlActions> previousAction{};
    /** @brief The flight goal its pilot flew at the last step (what its copilot asked for). */
    FlightGoal goal{};
    int hitPoints = 0;
    int maximumHitPoints = 0;
    /** @brief Patrol of the unit (slot / Team::patrolSize). */
    std::uint8_t patrol = 0;
    Role role = Role::Wingman;
    UnitStepEvents events{};
    /** @brief Scripted red type of the unit (index in GameSettings::redTypes), or -1: the learned team's loadout. */
    int redType = -1;
    shared::ballistics::TracerGun gun{};
    /** @brief Missiles the unit still carries. */
    int missiles = 0;
    /** @brief Time spent in a hostile zone since it last cost a hit point, in seconds; 0 outside. */
    double zoneSeconds = 0.0;
};

/** @brief The ground objective of a camp, when the stage has one. */
struct Objective final
{
    bool present = false;
    shared::world3d::GroundObjective target{};
};

/** @brief A bullet in flight, and who fired it. */
struct Tracer final
{
    bool active = false;
    shared::ballistics::Bullet bullet{};
    Side side = Side::Blue;
    std::uint8_t slot = 0;
};

/**
 * @brief A missile in flight (MissileType): who launched it, the enemy it locked at launch,
 *        and whether it still sees that enemy.
 */
struct Missile final
{
    bool active = false;
    Side side = Side::Blue;
    /** @brief Slot of the aircraft that launched it, in its camp. */
    std::uint8_t slot = 0;
    /** @brief Slot of the enemy it locked at launch, in the other camp, or MissileObjectiveTarget for that camp's ground objective. */
    std::uint8_t target = 0;
    /** @brief It still sees its target; once lost, it flies straight on until its lifetime ends. */
    bool locked = false;
    shared::math3d::Vec3 position{};
    shared::math3d::Vec3 velocity{};
    /** @brief Time since its launch, in seconds. */
    double age = 0.0;
};

/** @brief One patrol of a team. */
struct Patrol final
{
    /** @brief The patrol has at least one aircraft of this episode. */
    bool present = false;
    /** @brief Slot of the leader, or -1 when every aircraft of the patrol is lost. */
    int leader = -1;
    Racetrack track{};
    LapProgress lap{};
    /** @brief Laps validated by the patrol's leaders in this episode. */
    int laps = 0;
};

/** @brief One camp. */
struct Team final
{
    /** @brief Aircraft of this episode: slots 0 .. count - 1. */
    std::size_t count = 0;
    /** @brief Aircraft of one of its patrols: BluePatrolSize for the Blues and a frozen copy of them, PatrolSize for scripted Reds (Game sets it). */
    std::size_t patrolSize = PatrolSize;
    std::array<Unit, TeamCapacity> units{};
    std::array<Patrol, MaximumPatrols> patrols{};
    /** @brief Aircraft of the team lost during the last step. */
    int lossesThisStep = 0;
};

/** @brief Index of a camp's team in GameState::teams. */
constexpr std::size_t TeamIndex(Side side) noexcept
{
    return static_cast<std::size_t>(side);
}

/** @brief The whole game. */
struct GameState final
{
    shared::world3d::Arena arena{};
    Mission mission = Mission::Fly;
    /**
     * @brief The guns of the learned team's loadout are assisted in this episode
     *        (StageSettings::gunAssist): they fire by themselves, their pilots' requests are not read.
     */
    bool assistedGuns = false;
    /**
     * @brief The missiles of the learned team's loadout are launched by an assisted launcher in
     *        this episode (StageSettings::missileAssist): the copilots' requests are not read.
     */
    bool assistedMissiles = false;
    /** @brief Decision steps played since the start of the episode. */
    std::uint32_t steps = 0;
    /** @brief Time since the start of the episode (steps times the decision step) and its limit, in seconds. */
    double seconds = 0.0;
    double limitSeconds = 0.0;
    Outcome outcome = Outcome::Running;
    /** @brief The Reds of this episode are flown by a frozen policy of the learned team (self-play). */
    bool frozenOpponent = false;
    /** @brief Quarter turns (0 to 3) of this episode's layout about the arena's centre (StageSettings::rotateLayout). */
    std::uint8_t layoutTurns = 0;
    std::array<Team, 2> teams{};
    std::array<Tracer, MaximumBullets> tracers{};
    std::array<Missile, MaximumMissiles> missiles{};
    /** @brief Ground objectives, by camp. */
    std::array<Objective, 2> objectives{};
    /** @brief Hostile zones of the episode: the first zoneCount. */
    std::array<shared::world3d::CylinderZone, MaximumZones> zones{};
    std::size_t zoneCount = 0;

    Team const& TeamOf(Side side) const noexcept { return teams[TeamIndex(side)]; }
    Team& TeamOf(Side side) noexcept { return teams[TeamIndex(side)]; }
};

/** @brief Number of aircraft of a team still in the game. */
std::size_t LivingCount(Team const& team) noexcept;

/** @brief Number of a team's Reds still waiting for their arrival (Unit::pending). */
std::size_t PendingCount(Team const& team) noexcept;

/** @brief Number of aircraft of a team lost in this episode (those with a LossCause). */
std::size_t LostCount(Team const& team) noexcept;

/** @brief Number of patrols a team of `count` aircraft forms: ceil(count / PatrolSize). */
constexpr std::size_t PatrolCount(std::size_t count) noexcept
{
    return (count + PatrolSize - 1) / PatrolSize;
}

} // namespace ppo::examples::cloudbreak
