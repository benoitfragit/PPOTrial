// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Game/game.hpp
 * @brief A Cloudbreak game: the aircraft, the rules applied in order, the state they produce.
 * @details The Game owns the JSBSim aircraft of its teams and a GameState. It knows no
 * learner, no observation and no reward: a pilot (a learned policy, a script, a frozen
 * policy) gives a PilotCommand per aircraft, and the Game advances one decision step.
 *
 * One Game is one environment: games share only the immutable GameSettings. A game is
 * deterministic: the same settings, stage, random generator state and commands give the same
 * states, bit for bit. Nothing is allocated by Step.
 */
#pragma once

#include "settings.hpp"
#include "stage.hpp"
#include "state.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ppo::examples::cloudbreak {

/**
 * @brief What a pilot asks of its aircraft at one decision step. The learned policy, a
 *        scripted pilot and a frozen policy all speak to the game with it, whatever the camp.
 */
struct AircraftCommand final
{
    /** @brief Pitch, roll, yaw and power actions, in [-1, 1]; 0 holds the trimmed level flight. */
    std::array<double, ControlActions> controls{};
    /** @brief Asks for a shot; the gun fires only when its rate and its rounds allow. */
    bool fire = false;
    /** @brief Asks for a missile launch; one leaves only when a missile is left, none is in flight and an enemy is locked. */
    bool launch = false;
    /** @brief The flight goal the controls fly, recorded on the unit (Unit::goal); the game never steers by it. */
    FlightGoal goal{};
};

/** @brief Commands of a team, by slot. */
using TeamCommands = std::array<AircraftCommand, TeamCapacity>;

/**
 * @brief Flight controls an action commands on an aircraft type at an altitude: the zero
 *        action is the level-flight trim of that altitude (pitch control, roll control and
 *        throttle), a full action is a full deflection (yaw: the settings' authority).
 */
shared::aircraft3d::FlightControls ControlsOfAction(std::array<double, ControlActions> const& action,
    AircraftType const& type, ControlSettings const& settings, double altitude) noexcept;

/** @brief A uniform draw in [low, high), the same on every platform for a given generator state. */
double UniformDraw(std::mt19937& random, double low, double high) noexcept;

/** @brief How many starts a game drew and how many draws they took: a draw beyond one per start was redrawn. */
struct StartDrawCounts final
{
    std::uint64_t starts = 0;
    std::uint64_t draws = 0;
};

class Game final
{
public:
    /**
     * @param settings Settings shared with the other games.
     * @param jsbsimDataRoot Directory of the JSBSim data (aircraft/, engine/, systems/).
     */
    Game(std::shared_ptr<GameSettings const> settings, std::filesystem::path jsbsimDataRoot);
    ~Game();
    Game(Game const&) = delete;
    Game& operator=(Game const&) = delete;

    /**
     * @brief Sets the stage of the following episodes.
     * @throws ConfigError when the stage's arena cannot hold the layout, or when the stage
     *         names a red type the project does not have.
     */
    void Configure(StageSettings const& stage);

    /**
     * @brief Starts an episode of the configured stage; every draw comes from `random`.
     * @param frozenReds Self-play: the Reds get the learned team's loadout, each camp has its
     *        objective and every hostile zone has its image, hostile to the other camp.
     *        Otherwise the Reds are scripted: drawn among the stage's red types, with the
     *        objective and the zones on the Blues' side only.
     */
    void Reset(std::mt19937& random, bool frozenReds = false);

    /**
     * @brief Advances one decision step with the commands of both teams.
     * @details Order: the shots and the launches, then for each physics step the
     * controls, the flight models, the bullets and the missiles and their hits, the collisions and the arena
     * limits, then the leader succession, the laps, the arrival of the pending Reds whose
     * instant has come and the outcome. Commands of lost or
     * absent slots are ignored. Both camps go through the same rules.
     */
    void Step(TeamCommands const& blue, TeamCommands const& red);
    GameState const& State() const noexcept { return state_; }
    GameSettings const& Settings() const noexcept { return *settings_; }
    StageSettings const& Stage() const noexcept { return stage_; }
    /** @brief The starts drawn since the game was built, and their draws (cloudbreak_start_audit). */
    StartDrawCounts const& DrawCounts() const noexcept { return drawCounts_; }

private:
    /** @brief A JSBSim aircraft of one model, kept for the slot that flew it. */
    struct ModelAircraft final
    {
        std::string model;
        std::unique_ptr<shared::aircraft3d::Aircraft> aircraft;
    };

    /**
     * @brief Whether the stage draws the spread starts (red start mix, turned layout or
     *        delayed arrival): separation from every aircraft and an error when none fits.
     */
    bool DrawsSpreadStarts() const noexcept;
    /**
     * @brief Whether a start of slot `slot` of camp `side` keeps the minimum separation from the
     *        living aircraft of its camp, and of both camps with the spread starts.
     */
    bool Separated(Side side, std::size_t slot, Vec3 position) const noexcept;
    /** @brief Whether a start is at least the stage's enemy clearance (CampStart) from every living enemy. */
    bool ClearOfEnemies(Side side, Vec3 position) const noexcept;
    /** @brief Whether a start is at least StartSettings::objectiveClearance (horizontally) from the opposing camp's objective, if it has one. */
    bool ClearOfObjective(Side side, Vec3 position) const noexcept;
    /**
     * @brief Draws a start in the camp's half of the (turned) layout that keeps its separation.
     * @throws std::runtime_error with the spread starts when no draw keeps it (StartAttempts);
     *         otherwise the last draw is kept.
     */
    shared::aircraft3d::StartCondition DrawStart(std::mt19937& random, Side side, std::size_t slot) const;
    /** @brief Draws the start of a Red near a Blue, in one of the engagement cases (StageSettings::startAround). */
    shared::aircraft3d::StartCondition DrawStartAround(std::mt19937& random, Unit const& blue) const;
    /**
     * @brief Draws the around start of a spread Red (RedStartMix): a living Blue drawn among
     *        them, a horizontal engagement case, a vertical family; drawn again until the start
     *        keeps its margins and its separation.
     * @throws std::runtime_error when no draw fits (StartAttempts), or without a living Blue.
     */
    shared::aircraft3d::StartCondition DrawSpreadAround(std::mt19937& random, std::size_t slot) const;
    /** @brief Draws the start of the Red of a slot by the stage's start rule. */
    shared::aircraft3d::StartCondition DrawRedStart(std::mt19937& random, std::size_t slot) const;
    /** @brief The objective turned with the episode's layout (GameState::layoutTurns). */
    shared::world3d::GroundObjective TurnedObjective(shared::world3d::GroundObjective objective) const noexcept;
    /** @brief A hostile zone turned with the episode's layout. */
    shared::world3d::CylinderZone TurnedZone(shared::world3d::CylinderZone zone) const noexcept;
    /** @brief Gives a unit its loadout and its aircraft, flying level at `start`. */
    void Equip(Side side, std::size_t slot, shared::aircraft3d::StartCondition const& start);
    /** @brief The pending Reds whose instant has come arrive (AdmitArrival), placed by their own seed. */
    void AdmitArrivals();
    /** @brief Draws the red type of one Red of the stage, by the stage's weights. */
    int DrawRedType(std::mt19937& random) const;
    void StartTeam(std::mt19937& random, Side side, std::size_t count, bool typed);
    /** @brief The JSBSim aircraft of a slot for an aircraft type; built at its first use, then kept. */
    shared::aircraft3d::Aircraft& AircraftOf(Side side, std::size_t slot, AircraftType const& type);
    /** @brief Takes the commands of a team: actions, mode choices and shots. */
    void TakeCommands(Side side, TeamCommands const& commands);
    /** @brief Takes a unit's launch request, or the assisted launcher's decision. */
    void TakeLaunch(Side side, std::size_t slot, bool requested);
    /** @brief One physics step of every living aircraft, then the rules that hold at every instant. */
    void AdvancePhysics();
    /** @brief What a decision step adds to a team once the physics has run: clocks, succession, laps. */
    void CloseStep(Side side);

    std::shared_ptr<GameSettings const> settings_;
    std::filesystem::path dataRoot_;
    StageSettings stage_{};
    GameState state_{};
    /** @brief JSBSim aircraft by camp and slot; a slot keeps one aircraft per model it has flown. */
    std::array<std::array<std::vector<ModelAircraft>, TeamCapacity>, 2> aircraft_;
    /** @brief The aircraft each present unit flies in this episode (points into aircraft_). */
    std::array<std::array<shared::aircraft3d::Aircraft*, TeamCapacity>, 2> flying_{};
    /** @brief Counted by the draws of a start, which are otherwise const. */
    mutable StartDrawCounts drawCounts_{};
};

} // namespace ppo::examples::cloudbreak
