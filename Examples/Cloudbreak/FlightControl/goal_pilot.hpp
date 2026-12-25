// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/goal_pilot.hpp
 * @brief The pilot of a camp in a match: it turns each aircraft's flight goal (set by its
 *        copilot) into the control actions of the game, at every decision step of the game.
 * @details Chain of a match: copilot (policy or script) -> FlightGoal -> GoalPilot -> control
 * actions -> Game::Step -> JSBSim. Two pilots speak the same interface (FlightGoal):
 * - reference: the flight laws (flight_laws.hpp), those of the scripted pilots;
 * - neural: a frozen policy of a CloudbreakPilot project, loaded once, in inference only
 *   (deterministic), never trained by the match. It flies the aircraft of the type it was
 *   trained on; another type is flown by the reference laws.
 * The pilot never changes the goal or the launch request of a command, and it does not know
 * the mission: it sees one aircraft and one goal.
 *
 * Why the pilot is frozen and its identity checked: a copilot learns what its pilot does with a
 * goal. One learned over the reference laws passed none of 26 validation episodes when the
 * trained pilot flew instead, though that pilot flew the goals of the scripted leader well
 * (decision 144). So the pilot does not change while the copilot learns, no gradient passes between the
 * two networks (decision 120), and a checkpoint names the pilot it was trained with
 * (RequireTrainedPilot, decision 132).
 *
 * Read next: pilot_course.hpp (how the neural pilot is trained), mission_control.hpp (who sets
 * the goals and how long each is held).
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
    /** @brief True for the frozen policy, false for the reference laws; the two paths serve only the first. */
    bool neural = false;
    /** @brief Folder of the CloudbreakPilot project the policy comes from (absolute path). */
    std::filesystem::path project;
    /** @brief The policy file to freeze (absolute path). */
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

/**
 * @brief The pilot of the aircraft of a match, reference or neural, behind one call.
 * @details One object serves both camps. It holds no state between two decisions, but the
 *          neural pilot writes in its own buffers: not thread-safe.
 */
class GoalPilot final
{
public:
    /**
     * @brief Loads the pilot of the choice.
     * @param settings The game's settings: the aircraft types and their flight laws.
     * @param choice Which pilot, and where its policy is.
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

    /** @brief Whether a frozen policy flies (at least the aircraft of the type it knows). */
    bool Neural() const noexcept;
    /** @brief SHA-256 of the neural pilot's policy file, in hexadecimal; empty for the reference pilot. */
    std::string const& Digest() const noexcept;

    /**
     * @brief Writes the control actions of every living aircraft of the camp from its command's goal.
     * @param state The game at this decision step.
     * @param side The camp to fly.
     * @param commands Commands of the camp, by slot: the goal is read, `controls` is written.
     * @throws std::runtime_error when a neural pilot answers a value that is not finite.
     */
    void Fly(GameState const& state, Side side, TeamCommands& commands);

private:
    class NeuralPilot;
    /** @brief The game's settings, for the aircraft type of each unit. */
    std::shared_ptr<GameSettings const> settings_;
    /** @brief The frozen policy; null for the reference pilot. */
    std::unique_ptr<NeuralPilot> neural_;
    /** @brief SHA-256 of the policy file; empty for the reference pilot. */
    std::string digest_;
};

} // namespace ppo::examples::cloudbreak
