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
 */
AircraftCommand ReadCommand(float const* row, Unit const& unit, GameSettings const& game,
    MissionControlSettings const& mission) noexcept;
/** @brief The commands of the living aircraft of a camp, read from the action rows of a policy. */
void ReadCommands(float const* actions, GameState const& state, Side side, GameSettings const& game,
    MissionControlSettings const& mission, TeamCommands& commands) noexcept;

/** @brief The policy a project offers as the opponent, before it is frozen. */
struct OpponentSource final
{
    std::filesystem::path file;
    /** @brief True for the project's BEST, false for its LATEST. */
    bool best = false;
    /** @brief SHA-256 the BEST's manifest records for it; empty for a LATEST. */
    std::string recordedDigest;
    /** @brief Self-play generation the BEST reached when it was promoted; 0 for a LATEST. */
    int generation = 0;
};

/** @brief The opponent a project offers now: its BEST, else its LATEST, else nothing. */
std::optional<OpponentSource> FindOpponent(std::filesystem::path const& project);

/** @brief A frozen copy of an opponent: checkpoints/opponent/<SHA-256>.ppokit. */
struct FrozenOpponent final
{
    std::filesystem::path file;
    /** @brief SHA-256 of the copy, in hexadecimal: the opponent's fingerprint. */
    std::string digest;
    bool best = false;
    int generation = 0;
};

/**
 * @brief Copies an opponent where nobody rewrites it, named by the SHA-256 of the copy. One
 *        call at a time for a project: FrozenPolicyPilot::Adopt sees to it.
 * @throws std::runtime_error when the copy of a BEST does not have the SHA-256 of its manifest.
 */
FrozenOpponent FreezeOpponent(std::filesystem::path const& project, OpponentSource const& source);

class FrozenPolicyPilot final
{
public:
    /**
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
    bool Loaded() const noexcept { return policy_ != nullptr; }
    /** @brief The loaded opponent; its digest is empty without one. */
    FrozenOpponent const& Opponent() const noexcept { return opponent_; }

    /** @brief An episode starts. */
    void StartEpisode();
    /**
     * @brief The commands (goals, missile launches) of the living aircraft of the team
     *        `side`, decided deterministically from its observation; the slots of the others
     *        are left as they are.
     * @throws std::runtime_error when the policy fails or answers a value that is not finite.
     */
    void Decide(GameState const& state, Side side, Observer const& observer, MissionControlSettings const& mission,
        TeamCommands& commands);

private:
    std::filesystem::path project_;
    std::filesystem::path programRegistry_;
    std::shared_ptr<ppokit::network::NetworkLibrary const> library_;
    std::unique_ptr<ppokit::network::TeamPolicy> policy_;
    FrozenOpponent opponent_;
    /** @brief Rows of the policy's agents: observations, availability and actions. */
    std::vector<float> observations_;
    std::vector<std::uint8_t> available_;
    std::vector<float> actions_;
};

} // namespace ppo::examples::cloudbreak
