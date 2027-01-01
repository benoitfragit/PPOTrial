// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/FlightControl3D/RL/Environment/fleet_environment.hpp
 * @brief The environment of the project: one network flies several aircraft, one episode flies one of them.
 * @details The aircraft are those of SupportedAircraft (Simulation/flight_aircraft_performance.hpp), each with its own
 * scenario and its own AircraftEnvironment. This file adds three things:
 *
 * - who flies: training episodes alternate between the aircraft taught; an evaluation campaign gives every aircraft
 *   the same starts, one episode after the other;
 * - what is seen: after the ObservationSize values of an aircraft, its airspeed and its two limits in m/s (AirspeedRangeOf);
 * - metrics after those of an aircraft: one `stopped` per aircraft, NaN for the others, then one for the aircraft
 *   taught, one for those never taught, and two for the airspeed.
 *
 * The scenario of project.json "settings" is a list: {"formatVersion": 1, "scenarios": [<one file per aircraft>]},
 * file names relative to it. The seeds and the run budget are those of the first one.
 *
 * Read next: aircraft_environment.hpp (an episode), flight_environment_library.cpp (the C entry points).
 */
#pragma once

#include "aircraft_environment.hpp"
#include "flight_airspeed_range.hpp"
#include "flight_reward.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace ppo::examples::flight_library {

/** @brief Aircraft of the project, in the order of its scenarios and of their metrics. */
inline constexpr std::size_t AircraftCount = flight::SupportedAircraft.size();
/** @brief The first ones fly in training; the others only fly in evaluation. */
inline constexpr std::size_t TaughtAircraft = 4;
static_assert(TaughtAircraft < AircraftCount, "the metrics compare the aircraft taught and those never taught");
/** @brief Observation of an aircraft, then its airspeed and the two limits. */
inline constexpr std::size_t FleetObservationSize = flight::ObservationSize + flight::AirspeedRangeSize;
/** @brief Schema of the training state text. */
inline constexpr char const* FleetStateSchema = "flight.fleet_state/1";

/**
 * @brief Loads the scenario of every aircraft and checks them against task.json.
 * @param project Project folder.
 * @throws std::exception naming the file at fault.
 */
inline std::vector<flight::Config> LoadFleet(std::filesystem::path const& project)
{
    std::filesystem::path const list = SettingsOf(project);
    std::ifstream input(list);
    nlohmann::json const document = nlohmann::json::parse(input, nullptr, false);
    if (!document.is_object() || document.size() != 2 || document.value("formatVersion", 0) != 1
        || !document.contains("scenarios") || !document.at("scenarios").is_array()
        || document.at("scenarios").size() != AircraftCount)
    {
        throw std::runtime_error(list.string() + ": expected {\"formatVersion\": 1, \"scenarios\": [<one file per aircraft>]}");
    }
    std::vector<flight::Config> configs;
    std::string contract;
    for (std::size_t index = 0; index < AircraftCount; ++index)
    {
        std::filesystem::path const file =
            list.parent_path() / document.at("scenarios").at(index).get<std::string>();
        configs.push_back(flight::LoadConfig(project, file));
        flight::Config const& config = configs.back();
        if (config.aircraft != flight::SupportedAircraft[index].name)
        {
            throw std::runtime_error(file.string() + ": \"aircraft\" is '" + config.aircraft + "', expected '"
                + std::string(flight::SupportedAircraft[index].name) + "' at this place of the list");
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

/** @brief The environment class behind the C API of the DLL (PPOKIT_ENVIRONMENT). */
class FleetEnvironment final
{
public:
    /** @brief Metrics after those of an aircraft and the `stopped` of each one, in the order of task.json "metrics". */
    enum FleetMetric : std::size_t
    {
        TaughtStoppedMetric = MetricTotal + AircraftCount,
        NeverTaughtStoppedMetric,
        AirspeedErrorMetric, /**< Mean distance to the guidance speed in flight, in m/s. */
        InsideLimitsMetric, /**< 1 when the airspeed stayed between its limits during the whole flight. */
        MetricCount,
    };
    /** @brief As each of its environments (AircraftEnvironment::ParallelInstances). */
    static constexpr bool ParallelInstances = AircraftEnvironment::ParallelInstances;

    /** @brief Loads every scenario and JSBSim once per aircraft; starts at the full task.
     * @param project Project folder (project.json, task.json).
     * @param seed Seed of the training streams.
     * @throws std::exception for a missing or invalid scenario, or one that disagrees with task.json or training.json. */
    FleetEnvironment(std::filesystem::path const& project, std::uint64_t seed)
    {
        for (flight::Config const& config : LoadFleet(project))
        {
            aircraft_.push_back(std::make_unique<AircraftEnvironment>(config, seed));
        }
    }

    void Reset(float* observation, float* world)
    {
        flying_ = next_;
        next_ = (next_ + 1) % TaughtAircraft;
        Flying().Reset(observation, world);
        WriteRange(observation);
        StartWatch();
    }

    void SetLearning(bool learning)
    {
        for (auto const& aircraft : aircraft_) aircraft->SetLearning(learning);
    }

    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        for (auto const& aircraft : aircraft_) aircraft->ApplyCurriculumStage(name, payload);
    }

    /** @brief The state of each aircraft, and who flies next. */
    std::string TrainingState() const
    {
        nlohmann::json state{{"schema", FleetStateSchema}, {"next", next_}, {"trainers", nlohmann::json::array()}};
        for (auto const& aircraft : aircraft_) state["trainers"].push_back(aircraft->TrainingState());
        return state.dump();
    }

    /** @throws std::runtime_error for the state of another environment. */
    void RestoreTrainingState(std::string const& text)
    {
        if (text.empty())
        {
            next_ = 0;
            for (auto const& aircraft : aircraft_) aircraft->RestoreTrainingState(text);
            return;
        }
        nlohmann::json const state = nlohmann::json::parse(text, nullptr, false);
        if (!state.is_object() || state.value("schema", std::string()) != FleetStateSchema
            || !state.contains("next") || !state.at("next").is_number_unsigned()
            || state.at("next").get<std::size_t>() >= TaughtAircraft || !state.contains("trainers")
            || !state.at("trainers").is_array() || state.at("trainers").size() != AircraftCount)
        {
            throw std::runtime_error("FlightControl3D training state: not a " + std::string(FleetStateSchema));
        }
        for (std::size_t index = 0; index < AircraftCount; ++index)
        {
            aircraft_[index]->RestoreTrainingState(state.at("trainers").at(index).get<std::string>());
        }
        next_ = state.at("next").get<std::size_t>();
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        flying_ = episode % AircraftCount;
        Flying().ResetEvaluation(seed, EpisodeOf(episode), EpisodesOf(episodes), observation, world);
        WriteRange(observation);
        StartWatch();
    }

    void ResetInference(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observation,
        float* world)
    {
        flying_ = episode % AircraftCount;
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
        aircraft_[flying_]->EpisodeMetrics(metrics);
        for (std::size_t index = 0; index < AircraftCount; ++index)
        {
            metrics[MetricTotal + index] = ValueIf(index == flying_, metrics[StoppedMetric]);
        }
        metrics[TaughtStoppedMetric] = ValueIf(flying_ < TaughtAircraft, metrics[StoppedMetric]);
        metrics[NeverTaughtStoppedMetric] = ValueIf(flying_ >= TaughtAircraft, metrics[StoppedMetric]);
        metrics[AirspeedErrorMetric] = ValueIf(airborneSteps_ > 0, airspeedErrorSum_ / std::max(airborneSteps_, 1.0));
        metrics[InsideLimitsMetric] = ValueIf(airborneSteps_ > 0, outsideLimits_ ? 0.0 : 1.0);
    }

    void SetWeights(double const* weights)
    {
        for (auto const& aircraft : aircraft_) aircraft->SetWeights(weights);
    }

    void Weights(double* weights) const { aircraft_.front()->Weights(weights); }

private:
    AircraftEnvironment& Flying() { return *aircraft_[flying_]; }

    /** @brief Place of a campaign's episode among those of its aircraft. */
    static std::uint32_t EpisodeOf(std::uint32_t episode) noexcept
    {
        return episode / static_cast<std::uint32_t>(AircraftCount);
    }

    /** @brief Episodes of the aircraft that flies, out of a campaign of `episodes`. */
    std::uint32_t EpisodesOf(std::uint32_t episodes) const noexcept
    {
        auto const count = static_cast<std::uint32_t>(AircraftCount);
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

    /** @brief Writes the airspeed and its limits. On the ground the airspeed given is the minimum one, a constant. */
    void WriteRange(float* observation) const noexcept
    {
        flight::AirspeedRange const range =
            flight::AirspeedRangeOf(flight::SupportedAircraft[flying_], aircraft_[flying_]->Aircraft());
        observation[flight::ObservationSize] = Value(OnTheGround(observation) ? range.minimum : range.speed);
        observation[flight::ObservationSize + 1] = Value(range.minimum);
        observation[flight::ObservationSize + 2] = Value(range.maximum);
    }

    std::vector<std::unique_ptr<AircraftEnvironment>> aircraft_; /**< In the order of SupportedAircraft. */
    /** @brief The aircraft of this episode, and that of the next training one. */
    std::size_t flying_ = 0;
    std::size_t next_ = 0;
    double airborneSteps_ = 0.0;
    double airspeedErrorSum_ = 0.0;
    bool outsideLimits_ = false;
};

} // namespace ppo::examples::flight_library
