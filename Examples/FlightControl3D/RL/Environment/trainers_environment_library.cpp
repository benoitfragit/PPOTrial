// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/RL/Environment/trainers_environment_library.cpp
 * @brief The environment DLL of the trainers project: one network learns to land the T-6 and the PC-7.
 * @details Each aircraft is the environment of its own project (flight_environment_library.hpp), with its own scenario:
 * same start geometry, same rewards, its own trim. Only three things are added:
 *
 * - who flies: training episodes alternate between the aircraft; an evaluation campaign gives each of them the same
 *   starts, one episode after the other;
 * - what is seen: after the 35 values of FlightControl3D, the airspeed and its two limits in m/s (AirspeedRangeOf);
 * - two metrics after those of FlightControl3D: t6_stopped and pc7_stopped, each NaN for the other aircraft.
 *
 * The scenario of project.json "settings" is a list: {"formatVersion": 1, "scenarios": [<T-6>, <PC-7>]}, file names
 * relative to it. The seeds and the run budget are those of the first one.
 */
#include "flight_airspeed_range.hpp"
#include "flight_environment_library.hpp"

#include "ppokit/environment/run_profile.h"

#include <fstream>
#include <memory>
#include <string_view>
#include <vector>

namespace {

using namespace ppo::examples::flight_library;

/** @brief The aircraft of the project, in the order of its scenarios and of their metrics. */
constexpr std::array<std::string_view, 2> Trainers{"t6texan2", "pc7"};
/** @brief The raw airspeed, its minimum and its maximum. */
constexpr std::size_t RangeSize = 3;
constexpr std::size_t TrainersObservationSize = flight::ObservationSize + RangeSize;
constexpr char const* TrainersStateSchema = "flight.trainers_state/1";

/**
 * @brief Loads the scenario of every aircraft and checks them against task.json.
 * @throws std::exception naming the file at fault.
 */
std::vector<flight::Config> LoadTrainers(std::filesystem::path const& project)
{
    std::filesystem::path const list = SettingsOf(project);
    std::ifstream input(list);
    nlohmann::json const document = nlohmann::json::parse(input, nullptr, false);
    if (!document.is_object() || document.size() != 2 || document.value("formatVersion", 0) != 1
        || !document.contains("scenarios") || !document.at("scenarios").is_array()
        || document.at("scenarios").size() != Trainers.size())
    {
        throw std::runtime_error(list.string() + ": expected {\"formatVersion\": 1, \"scenarios\": [<T-6 file>, <PC-7 file>]}");
    }
    std::vector<flight::Config> configs;
    std::string contract;
    for (std::size_t index = 0; index < Trainers.size(); ++index)
    {
        std::filesystem::path const file =
            list.parent_path() / document.at("scenarios").at(index).get<std::string>();
        configs.push_back(flight::LoadConfig(project, file));
        flight::Config const& config = configs.back();
        if (config.aircraft != Trainers[index])
        {
            throw std::runtime_error(file.string() + ": \"aircraft\" is '" + config.aircraft + "', expected '"
                + std::string(Trainers[index]) + "' at this place of the list");
        }
        if (flight::StartLevels(config.training.startScale) != flight::StartLevels(configs.front().training.startScale))
        {
            throw std::runtime_error(file.string() + ": its start scale has not the levels of the first scenario");
        }
        contract += (index == 0 ? "" : "+") + flight::EnvironmentContract(config);
    }
    ppokit::schema::TaskSchema const task = ppokit::schema::LoadTaskSchema(project / "task.json");
    if (task.contract != contract)
    {
        throw std::runtime_error(project.string() + ": task.json \"contract\" is '" + task.contract
            + "', the scenarios are '" + contract + "'");
    }
    return configs;
}

/** @brief The environments of the two aircraft behind the C API of the DLL: one episode flies one of them. */
class TrainersEnvironmentLibrary final
{
public:
    static constexpr std::size_t MetricCount = MetricTotal + Trainers.size();
    /** @brief As each of its two environments (FlightEnvironmentLibrary::ParallelInstances). */
    static constexpr bool ParallelInstances = FlightEnvironmentLibrary::ParallelInstances;

    TrainersEnvironmentLibrary(std::filesystem::path const& project, std::uint64_t seed)
    {
        for (flight::Config const& config : LoadTrainers(project))
        {
            performances_.push_back(config.performance);
            trainers_.push_back(std::make_unique<FlightEnvironmentLibrary>(config, seed));
        }
    }

    void Reset(float* observation, float* world)
    {
        flying_ = next_;
        next_ = (next_ + 1) % Trainers.size();
        Flying().Reset(observation, world);
        WriteRange(observation);
    }

    void SetLearning(bool learning)
    {
        for (auto const& trainer : trainers_) trainer->SetLearning(learning);
    }

    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        for (auto const& trainer : trainers_) trainer->ApplyCurriculumStage(name, payload);
    }

    /** @brief The state of each aircraft, and who flies next. */
    std::string TrainingState() const
    {
        nlohmann::json state{{"schema", TrainersStateSchema}, {"next", next_}, {"trainers", nlohmann::json::array()}};
        for (auto const& trainer : trainers_) state["trainers"].push_back(trainer->TrainingState());
        return state.dump();
    }

    /** @throws std::runtime_error for the state of another environment. */
    void RestoreTrainingState(std::string const& text)
    {
        if (text.empty())
        {
            next_ = 0;
            for (auto const& trainer : trainers_) trainer->RestoreTrainingState(text);
            return;
        }
        nlohmann::json const state = nlohmann::json::parse(text, nullptr, false);
        if (!state.is_object() || state.value("schema", std::string()) != TrainersStateSchema
            || !state.contains("next") || !state.at("next").is_number_unsigned()
            || state.at("next").get<std::size_t>() >= Trainers.size() || !state.contains("trainers")
            || !state.at("trainers").is_array() || state.at("trainers").size() != Trainers.size())
        {
            throw std::runtime_error("FlightControl3D training state: not a " + std::string(TrainersStateSchema));
        }
        for (std::size_t index = 0; index < Trainers.size(); ++index)
        {
            trainers_[index]->RestoreTrainingState(state.at("trainers").at(index).get<std::string>());
        }
        next_ = state.at("next").get<std::size_t>();
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        flying_ = episode % Trainers.size();
        Flying().ResetEvaluation(seed, EpisodeOf(episode), EpisodesOf(episodes), observation, world);
        WriteRange(observation);
    }

    void ResetInference(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        flying_ = episode % Trainers.size();
        Flying().ResetInference(seed, EpisodeOf(episode), EpisodesOf(episodes), observation, world);
        WriteRange(observation);
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world, double* rewardChannels)
    {
        ppokit::runtime::StepEnd const end = Flying().Step(action, observation, world, rewardChannels);
        WriteRange(observation);
        return end;
    }

    void EpisodeMetrics(double* metrics) const
    {
        trainers_[flying_]->EpisodeMetrics(metrics);
        for (std::size_t index = 0; index < Trainers.size(); ++index)
        {
            metrics[MetricTotal + index] = ValueIf(index == flying_, metrics[StoppedMetric]);
        }
    }

    void SetWeights(double const* weights)
    {
        for (auto const& trainer : trainers_) trainer->SetWeights(weights);
    }

    void Weights(double* weights) const { trainers_.front()->Weights(weights); }

private:
    FlightEnvironmentLibrary& Flying() { return *trainers_[flying_]; }

    /** @brief Place of a campaign's episode among those of its aircraft. */
    static std::uint32_t EpisodeOf(std::uint32_t episode) noexcept
    {
        return episode / static_cast<std::uint32_t>(Trainers.size());
    }

    /** @brief Episodes of the aircraft that flies, out of a campaign of `episodes`. */
    std::uint32_t EpisodesOf(std::uint32_t episodes) const noexcept
    {
        auto const count = static_cast<std::uint32_t>(Trainers.size());
        return std::max<std::uint32_t>((episodes + count - 1 - static_cast<std::uint32_t>(flying_)) / count, 1);
    }

    void WriteRange(float* observation) const noexcept
    {
        flight::AirspeedRange const range =
            flight::AirspeedRangeOf(performances_[flying_], trainers_[flying_]->Aircraft());
        observation[flight::ObservationSize] = Value(range.speed);
        observation[flight::ObservationSize + 1] = Value(range.minimum);
        observation[flight::ObservationSize + 2] = Value(range.maximum);
    }

    std::vector<flight::AircraftPerformance> performances_;
    std::vector<std::unique_ptr<FlightEnvironmentLibrary>> trainers_;
    /** @brief The aircraft of this episode, and that of the next training one. */
    std::size_t flying_ = 0;
    std::size_t next_ = 0;
};

} // namespace

PPOKIT_ENVIRONMENT(TrainersEnvironmentLibrary, "flight_trainers", TrainersObservationSize,
    ppo::examples::flight::PolicyOutputs, ppo::examples::flight::RewardCount, ppo::examples::flight::world::Size)

/** @brief The run profile of the first scenario (see ppokit_environment_run_profile_v1 of flight_environment_library.cpp). */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_run_profile_v1(char const* project, std::uint64_t update,
    PpokitRunProfileV1* profile, char* error, std::size_t errorSize)
{
    try
    {
        flight::Config const config = LoadTrainers(project).front();
        auto const& training = config.training;
        *profile = {training.maxUpdates, training.checkpointEvery, flight::TrainingSeed(training.seed, update),
            training.randomizeEnvironmentSeed, training.resume, config.evaluation.seed,
            static_cast<std::uint32_t>(config.evaluation.episodes)};
        return 0;
    }
    catch (std::exception const& failure)
    {
        ppokit::environment::sdk::CopyError(failure.what(), error, errorSize);
    }
    catch (...)
    {
        ppokit::environment::sdk::CopyError("unknown FlightControl3D run profile error", error, errorSize);
    }
    return 1;
}

/** @brief Plays an episode of the full task, whatever the level of the checkpoint. */
extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_reset_inference_v1(PpokitEnvironment* handle,
    std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
    std::uint8_t* available, float* world)
{
    return ppokit::environment::sdk::Guarded<TrainersEnvironmentLibrary>(handle, [&](TrainersEnvironmentLibrary& env) {
        env.ResetInference(seed, episode, episodes, observations, world);
        available[0] = 1;
    });
}
