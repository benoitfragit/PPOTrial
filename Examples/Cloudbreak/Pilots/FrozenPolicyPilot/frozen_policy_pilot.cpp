// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Pilots/FrozenPolicyPilot/frozen_policy_pilot.cpp
 * @brief Choice, freezing and inference of the frozen opponent.
 * @details The files are the delicate part: while an environment adopts an opponent, the trainer
 * may be writing a new LATEST or promoting a new BEST, and other environments of the process
 * adopt too. Hence the order: choose, copy under a temporary name, hash the copy, check it,
 * rename it, load it, and only then remove the other copies.
 */
#include "frozen_policy_pilot.hpp"

#include "cloudbreak_layout.hpp"
#include "combat_rules.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <mutex>
#include <stdexcept>

namespace ppo::examples::cloudbreak {
namespace {

namespace fs = std::filesystem;
/** @brief Offsets and sizes generated from task.json. */
using Layout = task::TaskLayout;

/** @brief Folder of the BEST in the project's checkpoints. */
constexpr char BestFolder[] = "best";
/** @brief Folder of the frozen copies in the project's checkpoints. */
constexpr char OpponentFolder[] = "opponent";
/** @brief Name of the policy file in the BEST's folder, which its manifest must name too. */
constexpr char PolicyFile[] = "policy.ppokit";
/** @brief A Bernoulli decision of the policy is 1 above this value. */
constexpr float DecisionThreshold = 0.5F;

/** @brief Aggregate of a promotion report that tells the self-play generation a BEST reached. */
constexpr char GenerationAggregate[] = "selfplay_generation.mean";
/** @brief Extension of a copy being written, renamed once complete. */
constexpr char PartialExtension[] = ".partial";

/** @brief What the manifest of a BEST folder records about its policy. */
struct BestRecord final
{
    /** @brief SHA-256 of the policy, in hexadecimal. */
    std::string digest;
    /** @brief Self-play generation it had reached; 0 when its report does not tell. */
    int generation = 0;
};

/** @brief The manifest of a BEST folder, or nothing when the folder has none. */
std::optional<BestRecord> ReadBestRecord(fs::path const& best)
{
    for (fs::directory_entry const& entry : fs::directory_iterator(best))
    {
        if (entry.path().extension() != ".json")
        {
            continue;
        }
        std::ifstream input(entry.path());
        nlohmann::json const manifest = nlohmann::json::parse(input, nullptr, false);
        if (!manifest.is_object() || manifest.value("policy", std::string()) != PolicyFile || !manifest.contains("sha256"))
        {
            continue;
        }
        BestRecord record{manifest.at("sha256").get<std::string>(), 0};
        // The generation the BEST reached is in the evaluation report that promoted it.
        nlohmann::json const aggregates = manifest.value("report", nlohmann::json::object()).value("aggregates", nlohmann::json::object());
        if (aggregates.contains(GenerationAggregate) && aggregates.at(GenerationAggregate).is_number())
        {
            record.generation = static_cast<int>(std::lround(aggregates.at(GenerationAggregate).get<double>()));
        }
        return record;
    }
    return std::nullopt;
}

/** @brief One freeze at a time in the process: a copy is written, loaded, and the others removed. */
std::mutex& FreezeMutex()
{
    static std::mutex mutex;
    return mutex;
}

} // namespace

AircraftCommand ReadCommand(float const* row, Unit const& unit, GameSettings const& game,
    MissionControlSettings const& mission) noexcept
{
    AircraftCommand command{};
    GoalAction action{};
    for (std::size_t axis = 0; axis < GoalActions; ++axis)
    {
        action[axis] = row[Layout::Action::Goal::Offset + axis];
    }
    command.goal = GoalOfAction(action, unit.flight, LoadoutOf(game, unit).aircraft.laws, mission);
    // The goal of the action is taken from the current heading, so it is computed at the decision
    // and then held: read again later, the same action would ask another heading.
    // No gun for the copilot: its only weapon is the missile.
    command.launch = row[static_cast<std::size_t>(Layout::Action::Component::Missile)] > DecisionThreshold;
    return command;
}

void ReadCommands(float const* actions, GameState const& state, Side side, GameSettings const& game,
    MissionControlSettings const& mission, TeamCommands& commands) noexcept
{
    Team const& team = state.TeamOf(side);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        if (team.units[slot].alive)
        {
            commands[slot] = ReadCommand(actions + slot * Layout::Action::Size, team.units[slot], game, mission);
        }
    }
}

/** @brief The BEST with its manifest's fingerprint, else the LATEST, else nothing. */
std::optional<OpponentSource> FindOpponent(fs::path const& project)
{
    ppokit::schema::Project const files = ppokit::schema::LoadProject(project);
    fs::path const best = files.Checkpoints() / BestFolder;
    if (fs::is_regular_file(best / PolicyFile))
    {
        std::optional<BestRecord> const record = ReadBestRecord(best);
        if (!record)
        {
            throw std::runtime_error("Cloudbreak: the BEST policy " + (best / PolicyFile).string() + " has no manifest");
        }
        return OpponentSource{best / PolicyFile, true, record->digest, record->generation};
    }
    fs::path const latest = files.TrainingPolicy();
    if (fs::is_regular_file(latest))
    {
        return OpponentSource{latest, false, {}, 0};
    }
    return std::nullopt;
}

/** @brief Copies the policy, then names the copy by its own SHA-256. */
FrozenOpponent FreezeOpponent(fs::path const& project, OpponentSource const& source)
{
    fs::path const folder = ppokit::schema::LoadProject(project).Checkpoints() / OpponentFolder;
    fs::create_directories(folder);
    // Copied first, read afterwards: the SHA-256 is the one of the bytes the opponent will fly with.
    fs::path const partial = folder / (std::string("incoming") + PartialExtension);
    fs::copy_file(source.file, partial, fs::copy_options::overwrite_existing);
    std::string const digest = ppokit::artifacts::Sha256OfFile(partial);
    if (source.best && digest != source.recordedDigest)
    {
        fs::remove(partial);
        throw std::runtime_error("Cloudbreak: the BEST policy " + source.file.string()
            + " does not have the SHA-256 of its manifest");
    }
    fs::path const copy = folder / (digest + ".ppokit");
    fs::rename(partial, copy);
    return FrozenOpponent{copy, digest, source.best, source.generation};
}

FrozenPolicyPilot::FrozenPolicyPilot(fs::path project, fs::path programRegistry)
    : project_(std::move(project)), programRegistry_(std::move(programRegistry))
{
}

FrozenPolicyPilot::~FrozenPolicyPilot() = default;

bool FrozenPolicyPilot::Adopt()
{
    std::lock_guard<std::mutex> const lock(FreezeMutex());
    std::optional<OpponentSource> const source = FindOpponent(project_);
    if (!source)
    {
        Unload();
        return false;
    }
    // The SHA-256 tells whether the opponent really changed: the same policy is not loaded twice.
    FrozenOpponent const frozen = FreezeOpponent(project_, *source);
    if (frozen.digest != opponent_.digest)
    {
        ppokit::schema::Project const files = ppokit::schema::LoadProject(project_);
        if (!library_)
        {
            // The project's own network library, bound to its task: it refuses a policy of another contract.
            ppokit::schema::TaskSchema const taskSchema = ppokit::schema::LoadTaskSchema(files.Task());
            fs::path const library = ppokit::schema::FindLibrary(files, files.networkLibrary,
                ppokit::schema::ReadProgramRegistry(programRegistry_));
            if (library.empty())
            {
                throw std::runtime_error("Cloudbreak: the network library '" + files.networkLibrary + "' of the project is not built");
            }
            std::shared_ptr<ppokit::network::NetworkLibrary const> opened =
                ppokit::network::NetworkLibrary::Open(library.string(), {}, &taskSchema);
            if (opened->Info().observationSize != ObservationSize() || opened->Info().actionSize != Layout::Action::Size)
            {
                throw std::runtime_error("Cloudbreak: the network library does not have the sizes of task.json");
            }
            std::size_t const agents = opened->Info().agentCapacity;
            observations_.assign(agents * ObservationSize(), 0.0F);
            available_.assign(agents, 0);
            actions_.assign(agents * Layout::Action::Size, 0.0F);
            library_ = std::move(opened);
        }
        try
        {
            policy_ = std::make_unique<ppokit::network::TeamPolicy>(library_, files.root, frozen.file);
        }
        catch (...)
        {
            // A refused file does not stay among the frozen copies; the previous opponent stays loaded.
            fs::remove(frozen.file);
            throw;
        }
    }
    opponent_ = frozen;
    // A loaded copy is never read again: only the current one stays on disk.
    for (fs::directory_entry const& entry : fs::directory_iterator(frozen.file.parent_path()))
    {
        if (entry.path() != frozen.file)
        {
            fs::remove(entry.path());
        }
    }
    return true;
}

void FrozenPolicyPilot::Unload() noexcept
{
    policy_.reset();
    opponent_ = FrozenOpponent{};
}

void FrozenPolicyPilot::StartEpisode()
{
    if (policy_)
    {
        policy_->StartEpisode();
    }
}

void FrozenPolicyPilot::Decide(GameState const& state, Side side, Observer const& observer,
    MissionControlSettings const& mission, TeamCommands& commands)
{
    if (!policy_)
    {
        throw std::runtime_error("Cloudbreak: no frozen opponent is loaded");
    }
    // One row per agent the network can hold: the rows of lost aircraft, and those past the end
    // of the team, are zeros marked absent, as they were in training.
    Team const& team = state.TeamOf(side);
    std::size_t const rows = available_.size();
    for (std::size_t slot = 0; slot < rows; ++slot)
    {
        observer.Observe(state, side, slot, observations_.data() + slot * ObservationSize());
        available_[slot] = slot < team.count && team.units[slot].alive ? 1 : 0;
    }
    policy_->Act(observations_.data(), available_.data(), actions_.data());
    for (std::size_t slot = 0; slot < std::min(rows, team.count); ++slot)
    {
        // The policy only answers for the agents present.
        if (available_[slot] == 0)
        {
            continue;
        }
        float const* const row = actions_.data() + slot * Layout::Action::Size;
        if (!std::all_of(row, row + Layout::Action::Size, [](float value) { return std::isfinite(value); }))
        {
            throw std::runtime_error("Cloudbreak: the frozen opponent answered a value that is not finite");
        }
        commands[slot] = ReadCommand(row, team.units[slot], observer.Settings(), mission);
    }
}

} // namespace ppo::examples::cloudbreak
