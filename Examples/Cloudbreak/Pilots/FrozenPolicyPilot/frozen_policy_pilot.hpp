// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Pilots/FrozenPolicyPilot/frozen_policy_pilot.hpp
 * @brief Self-play: a frozen policy of the learned team flies the other camp.
 * @details The pilot observes the game from its own camp (the observation of a Red is the
 * observation of a Blue in the half-turned game) and answers with the same commands a
 * learned Blue gives. Its policy is the project's BEST, checked against its manifest; a
 * project without a BEST lends its LATEST. Either is copied first under
 * checkpoints/opponent/<SHA-256>.ppokit: training rewrites the LATEST and promotes other
 * BEST, nobody rewrites that copy, and its SHA-256 names the opponent in the environment's
 * saved state. The policy must be of the project's contract: the network library refuses
 * any other. The opponent decides deterministically (the inference API of PPOKit).
 *
 * Why self-play: the scripted Reds have fixed rules, and a team that has learned to beat them has
 * little left to learn from them. A copy of itself is nearly as strong as it is, and grows with it.
 *
 * Why a frozen copy, and the BEST first: against a policy that changes at every update, the same
 * action would be worth something else each time. The opponent therefore changes only when a
 * stage of the curriculum is applied (decision 65), and it is a policy that passed an evaluation
 * rather than the last one written (decision 63). A project without any policy keeps its scripted
 * Reds (decision 64); Environment/environment.cpp makes that choice.
 *
 * It gives goals and launches only, like the learned team; the pilot of the match flies them
 * (GoalPilot), for both camps alike.
 */
#pragma once

#include "game.hpp"
#include "mission_control.hpp"
#include "observation.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::network {
class NetworkLibrary;
class TeamPolicy;
} // namespace ppokit::network

namespace ppo::examples::cloudbreak {

/**
 * @brief The command of an aircraft, read from its action row of a policy (task.json
 *        "actions"): its goal (taken from its current flight) and its missile launch.
 *        The controls are left at 0: the camp's pilot flies the goal.
 * @details The learned Blues and the frozen Reds are read by this same function: an action
 *          means the same thing in both camps.
 * @param row The action row of the aircraft.
 * @param unit The aircraft, for its heading and the climb limits of its type.
 * @param game The game's settings.
 * @param mission The heading offset and the airspeed range of a goal.
 */
AircraftCommand ReadCommand(float const* row, Unit const& unit, GameSettings const& game,
    MissionControlSettings const& mission) noexcept;
/** @brief The commands of the living aircraft of a camp, read from the action rows of a policy, one per slot. */
void ReadCommands(float const* actions, GameState const& state, Side side, GameSettings const& game,
    MissionControlSettings const& mission, TeamCommands& commands) noexcept;

/** @brief The policy a project offers as the opponent, before it is frozen. */
struct OpponentSource final
{
    /** @brief The policy file in the project's checkpoints; training may rewrite it. */
    std::filesystem::path file;
    /** @brief True for the project's BEST, false for its LATEST. */
    bool best = false;
    /** @brief SHA-256 the BEST's manifest records for it; empty for a LATEST. */
    std::string recordedDigest;
    /** @brief Self-play generation the BEST reached when it was promoted; 0 for a LATEST. */
    int generation = 0;
};

/**
 * @brief The opponent a project offers now: its BEST, else its LATEST, else nothing.
 * @throws std::runtime_error for a BEST without a manifest: its bytes could not be checked.
 */
std::optional<OpponentSource> FindOpponent(std::filesystem::path const& project);

/** @brief A frozen copy of an opponent: checkpoints/opponent/<SHA-256>.ppokit. */
struct FrozenOpponent final
{
    /** @brief The copy, which nobody rewrites. */
    std::filesystem::path file;
    /** @brief SHA-256 of the copy, in hexadecimal: the opponent's fingerprint. */
    std::string digest;
    /** @brief True for a copy of the BEST, false for one of the LATEST. */
    bool best = false;
    /** @brief Self-play generation of the copied policy (OpponentSource::generation). */
    int generation = 0;
};

/**
 * @brief Copies an opponent where nobody rewrites it, named by the SHA-256 of the copy. One
 *        call at a time for a project: FrozenPolicyPilot::Adopt sees to it.
 * @throws std::runtime_error when the copy of a BEST does not have the SHA-256 of its manifest.
 */
FrozenOpponent FreezeOpponent(std::filesystem::path const& project, OpponentSource const& source);

/**
 * @brief The frozen policy that flies a camp, and the files it comes from.
 * @details Use: Adopt when a stage is applied, StartEpisode at each episode, Decide at each
 *          decision of the camp. Several environments of one process may adopt at once.
 */
class FrozenPolicyPilot final
{
public:
    /**
     * @brief Remembers where to look; nothing is read or loaded before Adopt.
     * @param project The Cloudbreak project: its task, its network library, its checkpoints.
     * @param programRegistry File listing the built libraries, where the project's network
     *        library is looked up by name.
     */
    FrozenPolicyPilot(std::filesystem::path project, std::filesystem::path programRegistry);
    ~FrozenPolicyPilot();
    FrozenPolicyPilot(FrozenPolicyPilot const&) = delete;
    FrozenPolicyPilot& operator=(FrozenPolicyPilot const&) = delete;

    /**
     * @brief Takes the opponent the project offers now, frozen; the other frozen copies are
     *        removed, since no one reads a copy again once it is loaded.
     * @return False when the project offers none: no opponent is loaded then.
     * @throws std::runtime_error when the BEST does not match its manifest, or the file is
     *         not a policy of the project's contract.
     */
    bool Adopt();
    /** @brief Forgets the opponent. */
    void Unload() noexcept;
    /** @brief Whether an opponent is loaded. */
    bool Loaded() const noexcept { return policy_ != nullptr; }
    /** @brief The loaded opponent; its digest is empty without one. */
    FrozenOpponent const& Opponent() const noexcept { return opponent_; }

    /** @brief An episode starts. */
    void StartEpisode();
    /**
     * @brief The commands (goals, missile launches) of the living aircraft of the team
     *        `side`, decided deterministically from its observation; the slots of the others
     *        are left as they are.
     * @param state The game.
     * @param side The camp the policy flies.
     * @param observer Writes what each aircraft of that camp sees.
     * @param mission The heading offset and the airspeed range of a goal.
     * @param commands Receives the commands of the living aircraft, by slot.
     * @throws std::runtime_error when the policy fails or answers a value that is not finite.
     */
    void Decide(GameState const& state, Side side, Observer const& observer, MissionControlSettings const& mission,
        TeamCommands& commands);

private:
    /** @brief Folder of the Cloudbreak project. */
    std::filesystem::path project_;
    /** @brief File listing the built network libraries. */
    std::filesystem::path programRegistry_;
    /** @brief The project's network library, opened by the first Adopt that finds a policy. */
    std::shared_ptr<ppokit::network::NetworkLibrary const> library_;
    /** @brief The frozen policy; null without an opponent. */
    std::unique_ptr<ppokit::network::TeamPolicy> policy_;
    /** @brief Which copy is loaded. */
    FrozenOpponent opponent_;
    /** @brief Observations, one row per agent the network can hold. */
    std::vector<float> observations_;
    /** @brief 1 for an agent that is there and living, 0 for an empty row. */
    std::vector<std::uint8_t> available_;
    /** @brief Actions, one row per agent. */
    std::vector<float> actions_;
};

} // namespace ppo::examples::cloudbreak
