// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/goal_pilot.cpp
 * @brief The reference pilot and the frozen neural pilot of a match.
 */
#include "goal_pilot.hpp"

#include "combat_rules.hpp"
#include "flight_laws.hpp"
#include "pilot_course.hpp"
#include "pilot_observation.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ppo::examples::cloudbreak {

/** @brief A frozen policy of a CloudbreakPilot project, and the buffers of one decision. */
class GoalPilot::NeuralPilot final
{
public:
    /**
     * @brief Loads the pilot project's settings, its network library and the policy.
     * @details Everything that could make the policy read or answer something else than it
     *          learned is refused here, before the match: a library that is not built, sizes
     *          that differ from the task's, a policy file that is missing.
     * @param choice The project and the policy file.
     * @param programRegistry File listing the built network libraries.
     * @throws std::runtime_error naming what is missing or does not fit.
     */
    NeuralPilot(PilotChoice const& choice, std::filesystem::path const& programRegistry)
        : settings_(LoadPilotSettings(choice.project)),
          aircraft_(LoadGameSettings(settings_.game).blue.aircraft.name)
    {
        ppokit::schema::Project const files = ppokit::schema::LoadProject(choice.project);
        ppokit::schema::TaskSchema const taskSchema = ppokit::schema::LoadTaskSchema(files.Task());
        std::filesystem::path const library = ppokit::schema::FindLibrary(files, files.networkLibrary,
            ppokit::schema::ReadProgramRegistry(programRegistry));
        if (library.empty())
        {
            throw std::runtime_error("Cloudbreak: the network library '" + files.networkLibrary
                + "' of the pilot project is not built");
        }
        std::shared_ptr<ppokit::network::NetworkLibrary const> opened =
            ppokit::network::NetworkLibrary::Open(library.string(), {}, &taskSchema);
        if (opened->Info().observationSize != PilotObservationSize() || opened->Info().actionSize != ControlActions)
        {
            throw std::runtime_error("Cloudbreak: the pilot's network library does not have the sizes of its task.json");
        }
        if (!std::filesystem::is_regular_file(choice.policy))
        {
            throw std::runtime_error("Cloudbreak: the pilot policy " + choice.policy.string() + " does not exist");
        }
        policy_ = std::make_unique<ppokit::network::Policy>(opened, files.root, choice.policy);
        observation_.assign(PilotObservationSize(), 0.0F);
        action_.assign(ControlActions, 0.0F);
    }

    /** @brief Whether the policy was trained on this aircraft type. */
    bool Flies(AircraftType const& type) const noexcept { return type.name == aircraft_; }

    /** @brief The control actions of the policy for one aircraft and its goal. */
    std::array<double, ControlActions> Act(Unit const& unit, FlightGoal const& goal, AircraftType const& type,
        shared::world3d::Arena const& arena)
    {
        // Deterministic: the mean of the policy, without the noise it explored with. The same
        // state then always gives the same flight, and a copilot learns over a pilot that does
        // not change by chance.
        WritePilotObservation(unit, goal, type.domains, arena, settings_, observation_.data());
        policy_->Act(observation_.data(), action_.data(), true);
        std::array<double, ControlActions> controls{};
        for (std::size_t axis = 0; axis < ControlActions; ++axis)
        {
            if (!std::isfinite(action_[axis]))
            {
                throw std::runtime_error("Cloudbreak: the neural pilot answered a value that is not finite");
            }
            controls[axis] = std::clamp(static_cast<double>(action_[axis]), -1.0, 1.0);
        }
        // The same rudder authority and bank limit as on the course the pilot learned on.
        return PilotControls(controls, settings_, unit.flight, type.laws);
    }

private:
    /** @brief Settings of the pilot project: the scales its observation was learned with. */
    PilotSettings settings_;
    /** @brief Name of the aircraft type the policy was trained on (the Blue type of its game project). */
    std::string aircraft_;
    /** @brief The frozen policy. */
    std::unique_ptr<ppokit::network::Policy> policy_;
    /** @brief Buffer of one observation, allocated once. */
    std::vector<float> observation_;
    /** @brief Buffer of one answer, allocated once. */
    std::vector<float> action_;
};

GoalPilot::GoalPilot(std::shared_ptr<GameSettings const> settings, PilotChoice const& choice,
    std::filesystem::path const& programRegistry)
    : settings_(std::move(settings))
{
    if (choice.neural)
    {
        neural_ = std::make_unique<NeuralPilot>(choice, programRegistry);
        digest_ = ppokit::artifacts::Sha256OfFile(choice.policy);
    }
}

GoalPilot::~GoalPilot() = default;

void RequireTrainedPilot(std::string const& trained, std::string const& flying, std::string const& replaces)
{
    // A checkpoint that names no pilot is refused too: `replaces` accepts a named pilot only.
    if (trained == flying || (!trained.empty() && trained == replaces))
    {
        return;
    }
    throw std::runtime_error("Cloudbreak: this checkpoint was trained with the pilot '" + (trained.empty() ? "unknown" : trained)
        + "' and config/mission_control.json flies '" + flying
        + "'. Restore that pilot, or accept the change with \"replaces\": \"<that pilot>\" in the \"pilot\" object.");
}

bool GoalPilot::Neural() const noexcept
{
    return neural_ != nullptr;
}

std::string const& GoalPilot::Digest() const noexcept
{
    return digest_;
}

void GoalPilot::Fly(GameState const& state, Side side, TeamCommands& commands)
{
    Team const& team = state.TeamOf(side);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit const& unit = team.units[slot];
        if (!unit.alive)
        {
            continue;
        }
        // Aircraft by aircraft: a camp may mix types, and the policy only knows how one of them
        // answers its controls.
        AircraftType const& type = LoadoutOf(*settings_, unit).aircraft;
        AircraftCommand& command = commands[slot];
        if (neural_ && neural_->Flies(type))
        {
            command.controls = neural_->Act(unit, command.goal, type, state.arena);
        }
        else
        {
            command.controls = FlyTowards(command.goal, unit.flight, type.laws);
        }
    }
}

} // namespace ppo::examples::cloudbreak
