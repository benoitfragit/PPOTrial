// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/goal_pilot.hpp
 * @brief The pilot of a camp in a match: it turns each aircraft's flight goal (set by its
 *        copilot) into the control actions of the game, at every decision step of the game.
 * @details Two pilots speak the same interface (FlightGoal):
 * - reference: the flight laws (flight_laws.hpp), those of the scripted pilots;
 * - neural: a frozen policy of a CloudbreakPilot project, loaded once, in inference only
 *   (deterministic), never trained by the match. It flies the aircraft of the type it was
 *   trained on; another type is flown by the reference laws.
 * The pilot never changes the goal, the trigger or the patrol mode of a command.
 */
#pragma once

#include "game.hpp"

#include <filesystem>
#include <memory>
#include <string>

namespace ppo::examples::cloudbreak {

/** @brief Which pilot flies the goals (config/mission_control.json "pilot"). */
struct PilotChoice final
{
    bool neural = false;
    /** @brief The CloudbreakPilot project, and the policy file to freeze (absolute paths). */
    std::filesystem::path project;
    std::filesystem::path policy;
    /**
     * @brief The pilot a checkpoint may have been trained with besides this one ("reference"
     *        or a policy's SHA-256), empty for none: the explicit choice of flying a trained
     *        copilot with another pilot.
     */
    std::string replaces;
};

/** @brief Name of the reference pilot in a checkpoint's state, where a neural pilot has its SHA-256. */
inline constexpr char ReferencePilotName[] = "reference";

/**
 * @brief Refuses a checkpoint trained with another pilot than the one that will fly.
 * @param trained The pilot written in the checkpoint's state (empty: an unknown pilot).
 * @param flying The pilot of this run: "reference" or its policy's SHA-256.
 * @param replaces PilotChoice::replaces.
 * @throws std::runtime_error naming both pilots and the way to accept the change.
 */
void RequireTrainedPilot(std::string const& trained, std::string const& flying, std::string const& replaces);

class GoalPilot final
{
public:
    /**
     * @param programRegistry File listing the built libraries, where a neural pilot's network
     *        library is looked up.
     * @throws std::runtime_error when a neural pilot cannot be loaded (missing policy, another
     *         contract, network library not built).
     */
    GoalPilot(std::shared_ptr<GameSettings const> settings, PilotChoice const& choice,
        std::filesystem::path const& programRegistry);
    ~GoalPilot();
    GoalPilot(GoalPilot const&) = delete;
    GoalPilot& operator=(GoalPilot const&) = delete;

    bool Neural() const noexcept;
    /** @brief SHA-256 of the neural pilot's policy file, in hexadecimal; empty for the reference pilot. */
    std::string const& Digest() const noexcept;

    /**
     * @brief Writes the control actions of every living aircraft of the camp from its command's goal.
     * @throws std::runtime_error when a neural pilot answers a value that is not finite.
     */
    void Fly(GameState const& state, Side side, TeamCommands& commands);

private:
    class NeuralPilot;
    std::shared_ptr<GameSettings const> settings_;
    std::unique_ptr<NeuralPilot> neural_;
    std::string digest_;
};

} // namespace ppo::examples::cloudbreak
