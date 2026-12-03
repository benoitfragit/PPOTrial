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
#include <filesystem>
#include <memory>
#include <random>

namespace ppo::examples::cloudbreak {

/** @brief Everything a game needs that no step changes; shared between games. */
struct GameSettings final
{
    ArenaSettings arena{};
    /** @brief Aircraft type of the learned team. */
    AircraftType blueAircraft{};
};

/**
 * @brief Reads the settings of a project (config/arena.json and the aircraft it names).
 * @throws ConfigError naming the file and the field.
 */
GameSettings LoadGameSettings(std::filesystem::path const& project);

/** @brief What a pilot asks of its aircraft at one decision step. */
struct PilotCommand final
{
    /** @brief Pitch, roll, yaw and power actions, in [-1, 1]; 0 holds the trimmed level flight. */
    std::array<double, ControlActions> controls{};
    /** @brief The patrol mode the pilot wants (true: engaged); only a leader allowed to choose is heard. */
    bool engage = false;
};

/** @brief Commands of a team, by slot. */
using TeamCommands = std::array<PilotCommand, TeamCapacity>;

/**
 * @brief Flight controls an action commands on an aircraft type: the zero action is the
 *        trim, a full action is a full deflection (yaw: the settings' authority).
 */
shared::aircraft3d::FlightControls ControlsOfAction(std::array<double, ControlActions> const& action,
    AircraftType const& type, ControlSettings const& settings) noexcept;

/** @brief A uniform draw in [low, high), the same on every platform for a given generator state. */
double UniformDraw(std::mt19937& random, double low, double high) noexcept;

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
     * @brief Sets the stage of the following episodes and builds the aircraft it needs.
     * @throws ConfigError when the stage's arena cannot hold the layout.
     */
    void Configure(StageSettings const& stage);

    /** @brief Starts an episode of the configured stage; every draw comes from `random`. */
    void Reset(std::mt19937& random);

    /**
     * @brief Advances one decision step with the blue team's commands.
     * @details Order: the leaders' mode choices, then for each physics step the controls,
     * the flight models, the collisions and the arena limits, then the leader succession, the
     * laps and the outcome. Commands of lost or absent slots are ignored.
     */
    void Step(TeamCommands const& blue);

    GameState const& State() const noexcept { return state_; }
    GameSettings const& Settings() const noexcept { return *settings_; }
    StageSettings const& Stage() const noexcept { return stage_; }

private:
    /** @brief Draws a start that keeps the minimum separation from the starts already drawn. */
    shared::aircraft3d::StartCondition DrawStart(std::mt19937& random, Side side, std::size_t placed) const;
    void StartTeam(std::mt19937& random, Side side, std::size_t count);
    /** @brief One physics step of every living aircraft, then the rules that hold at every instant. */
    void AdvancePhysics();

    std::shared_ptr<GameSettings const> settings_;
    std::filesystem::path dataRoot_;
    StageSettings stage_{};
    GameState state_{};
    /** @brief JSBSim aircraft of the blue slots; built by Configure, kept between stages. */
    std::array<std::unique_ptr<shared::aircraft3d::Aircraft>, TeamCapacity> blueAircraft_;
};

} // namespace ppo::examples::cloudbreak
