// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file mixed_environment_library.hpp
 * @brief The environment of a project whose network flies several aircraft: one episode flies one of them.
 * @details Each aircraft is the environment of its own project (flight_environment_library.hpp), with its own scenario.
 * Only three things are added:
 *
 * - who flies: training episodes alternate between the aircraft taught; an evaluation campaign gives every aircraft
 *   the same starts, one episode after the other;
 * - what is seen: after the 35 values of FlightControl3D, the airspeed and its two limits in m/s (AirspeedRangeOf);
 * - metrics after those of FlightControl3D: one `stopped` per aircraft, NaN for the others, then one for the aircraft
 *   taught and one for those never taught, when there are some.
 *
 * The scenario of project.json "settings" is a list: {"formatVersion": 1, "scenarios": [<one file per aircraft>]},
 * file names relative to it. The seeds and the run budget are those of the first one.
 */
#pragma once

#include "flight_airspeed_range.hpp"
#include "flight_environment_library.hpp"
#include "flight_reward.hpp"

#include "ppokit/environment/run_profile.h"

#include <array>
#include <fstream>
#include <memory>
#include <string_view>
#include <vector>

namespace ppo::examples::flight_library {

/** @brief The raw airspeed, its minimum and its maximum. */
inline constexpr std::size_t RangeSize = 3;
inline constexpr std::size_t MixedObservationSize = flight::ObservationSize + RangeSize;

/**
 * @brief Loads the scenario of every aircraft and checks them against task.json.
 * @tparam Fleet The aircraft of the project (see MixedEnvironmentLibrary).
 * @param project Project folder.
 * @throws std::exception naming the file at fault.
 */
template <typename Fleet>
std::vector<flight::Config> LoadFleet(std::filesystem::path const& project)
{
    std::filesystem::path const list = SettingsOf(project);
    std::ifstream input(list);
    nlohmann::json const document = nlohmann::json::parse(input, nullptr, false);
    if (!document.is_object() || document.size() != 2 || document.value("formatVersion", 0) != 1
        || !document.contains("scenarios") || !document.at("scenarios").is_array()
        || document.at("scenarios").size() != Fleet::Aircraft.size())
    {
        throw std::runtime_error(list.string() + ": expected {\"formatVersion\": 1, \"scenarios\": [<one file per aircraft>]}");
    }
    std::vector<flight::Config> configs;
    std::string contract;
    for (std::size_t index = 0; index < Fleet::Aircraft.size(); ++index)
    {
        std::filesystem::path const file =
            list.parent_path() / document.at("scenarios").at(index).get<std::string>();
        configs.push_back(flight::LoadConfig(project, file));
        flight::Config const& config = configs.back();
        if (config.aircraft != Fleet::Aircraft[index])
        {
            throw std::runtime_error(file.string() + ": \"aircraft\" is '" + config.aircraft + "', expected '"
                + std::string(Fleet::Aircraft[index]) + "' at this place of the list");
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

/**
 * @brief The environments of several aircraft behind the C API of a DLL: one episode flies one of them.
 * @tparam Fleet What the project flies:
 *   - `Aircraft`: array of JSBSim names, in the order of the scenarios and of the metrics;
 *   - `Taught`: how many of the first ones fly in training; the others only fly in evaluation;
 *   - `StateSchema`: name of the training state;
 *   - `LimitsInFlightOnly`: on the ground the airspeed given is then the minimum one, a constant.
 */
template <typename Fleet>
class MixedEnvironmentLibrary final
{
public:
    /** @brief Whether some aircraft never fly in training: FleetMetricCount more metrics then. */
    static constexpr bool SomeNeverTaught = Fleet::Taught < Fleet::Aircraft.size();
    /** @brief Stopped for the taught ones, for the others, mean airspeed error, and inside the limits all the flight. */
    static constexpr std::size_t FleetMetricCount = 4;
    static constexpr std::size_t MetricCount =
        MetricTotal + Fleet::Aircraft.size() + (SomeNeverTaught ? FleetMetricCount : 0);
    /** @brief As each of its environments (FlightEnvironmentLibrary::ParallelInstances). */
    static constexpr bool ParallelInstances = FlightEnvironmentLibrary::ParallelInstances;

    MixedEnvironmentLibrary(std::filesystem::path const& project, std::uint64_t seed)
    {
        for (flight::Config const& config : LoadFleet<Fleet>(project))
        {
            performances_.push_back(config.performance);
            trainers_.push_back(std::make_unique<FlightEnvironmentLibrary>(config, seed));
        }
    }

    void Reset(float* observation, float* world)
    {
        flying_ = next_;
        next_ = (next_ + 1) % Fleet::Taught;
        Flying().Reset(observation, world);
        WriteRange(observation);
        StartWatch();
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
        nlohmann::json state{{"schema", Fleet::StateSchema}, {"next", next_}, {"trainers", nlohmann::json::array()}};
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
        if (!state.is_object() || state.value("schema", std::string()) != Fleet::StateSchema
            || !state.contains("next") || !state.at("next").is_number_unsigned()
            || state.at("next").get<std::size_t>() >= Fleet::Taught || !state.contains("trainers")
            || !state.at("trainers").is_array() || state.at("trainers").size() != Fleet::Aircraft.size())
        {
            throw std::runtime_error("FlightControl3D training state: not a " + std::string(Fleet::StateSchema));
        }
        for (std::size_t index = 0; index < Fleet::Aircraft.size(); ++index)
        {
            trainers_[index]->RestoreTrainingState(state.at("trainers").at(index).get<std::string>());
        }
        next_ = state.at("next").get<std::size_t>();
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        flying_ = episode % Fleet::Aircraft.size();
        Flying().ResetEvaluation(seed, EpisodeOf(episode), EpisodesOf(episodes), observation, world);
        WriteRange(observation);
        StartWatch();
    }

    void ResetInference(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        flying_ = episode % Fleet::Aircraft.size();
        Flying().ResetInference(seed, EpisodeOf(episode), EpisodesOf(episodes), observation, world);
        WriteRange(observation);
        StartWatch();
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world, double* rewardChannels)
    {
        ppokit::runtime::StepEnd const end = Flying().Step(action, observation, world, rewardChannels);
        WriteRange(observation);
        if (end == ppokit::runtime::StepEnd::Running) WatchAirspeed(observation);
        return end;
    }

    void EpisodeMetrics(double* metrics) const
    {
        trainers_[flying_]->EpisodeMetrics(metrics);
        for (std::size_t index = 0; index < Fleet::Aircraft.size(); ++index)
        {
            metrics[MetricTotal + index] = ValueIf(index == flying_, metrics[StoppedMetric]);
        }
        if constexpr (SomeNeverTaught)
        {
            std::size_t const after = MetricTotal + Fleet::Aircraft.size();
            metrics[after] = ValueIf(flying_ < Fleet::Taught, metrics[StoppedMetric]);
            metrics[after + 1] = ValueIf(flying_ >= Fleet::Taught, metrics[StoppedMetric]);
            metrics[after + 2] = ValueIf(airborneSteps_ > 0, airspeedErrorSum_ / std::max(airborneSteps_, 1.0));
            metrics[after + 3] = ValueIf(airborneSteps_ > 0, outsideLimits_ ? 0.0 : 1.0);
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
        return episode / static_cast<std::uint32_t>(Fleet::Aircraft.size());
    }

    /** @brief Episodes of the aircraft that flies, out of a campaign of `episodes`. */
    std::uint32_t EpisodesOf(std::uint32_t episodes) const noexcept
    {
        auto const count = static_cast<std::uint32_t>(Fleet::Aircraft.size());
        return std::max<std::uint32_t>((episodes + count - 1 - static_cast<std::uint32_t>(flying_)) / count, 1);
    }

    /** @brief Whether the aircraft touches the ground or has landed: its flight limits say nothing any more. */
    static bool OnTheGround(float const* observation) noexcept
    {
        return observation[static_cast<std::size_t>(flight::ObservationIndex::WeightOnWheels)] > 0.5F
            || observation[static_cast<std::size_t>(flight::ObservationIndex::Rollout)] > 0.5F;
    }

    void StartWatch() noexcept
    {
        airborneSteps_ = 0.0;
        airspeedErrorSum_ = 0.0;
        outsideLimits_ = false;
    }

    /** @brief Adds a step in flight to the airspeed metrics: its error to the reference, and whether a limit is passed. */
    void WatchAirspeed(float const* observation) noexcept
    {
        if (OnTheGround(observation)) return;
        airborneSteps_ += 1.0;
        float const error = observation[static_cast<std::size_t>(flight::ObservationIndex::AirspeedError)];
        airspeedErrorSum_ += std::abs(static_cast<double>(error)) * flight::AirspeedErrorScaleMps;
        float const* const range = observation + flight::ObservationSize;
        outsideLimits_ = outsideLimits_ || range[0] < range[1] || range[0] > range[2];
    }

    void WriteRange(float* observation) const noexcept
    {
        flight::AirspeedRange const range =
            flight::AirspeedRangeOf(performances_[flying_], trainers_[flying_]->Aircraft());
        bool const rolling = Fleet::LimitsInFlightOnly && OnTheGround(observation);
        observation[flight::ObservationSize] = Value(rolling ? range.minimum : range.speed);
        observation[flight::ObservationSize + 1] = Value(range.minimum);
        observation[flight::ObservationSize + 2] = Value(range.maximum);
    }

    std::vector<flight::AircraftPerformance> performances_;
    std::vector<std::unique_ptr<FlightEnvironmentLibrary>> trainers_;
    /** @brief The aircraft of this episode, and that of the next training one. */
    std::size_t flying_ = 0;
    std::size_t next_ = 0;
    double airborneSteps_ = 0.0;
    double airspeedErrorSum_ = 0.0;
    bool outsideLimits_ = false;
};

/**
 * @brief The run profile of the first scenario (see ppokit_environment_run_profile_v1 of flight_environment_library.cpp).
 * @tparam Fleet The aircraft of the project.
 * @return 0, or 1 with a message in `error`.
 */
template <typename Fleet>
int FleetRunProfile(char const* project, std::uint64_t update, PpokitRunProfileV1* profile, char* error,
    std::size_t errorSize)
{
    try
    {
        flight::Config const config = LoadFleet<Fleet>(project).front();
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

} // namespace ppo::examples::flight_library
