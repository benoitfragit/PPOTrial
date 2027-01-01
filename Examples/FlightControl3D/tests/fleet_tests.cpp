// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file fleet_tests.cpp
 * @brief The fleet project: four aircraft taught, two never seen, told apart by their speed limits.
 *
 * Checks the limits of every aircraft, who flies in training and in evaluation, and the metrics of each of them.
 */
#include "check.hpp"
#include "flight_airspeed_range.hpp"
#include "flight_policy.hpp"
#include "flight_world.hpp"

#include "ppokit/environment/environment_library.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ppo::examples::flight;
using namespace ppo::shared::testing;
namespace world = ppo::examples::flight::world;
using ppokit::environment::Environment;
using ppokit::environment::EnvironmentLibrary;

/** @brief An environment and the buffers of its steps. */
struct Flight final
{
    Flight(char const* library, char const* project, std::uint64_t seed)
        : environment(EnvironmentLibrary::Open(library), project, seed), observation(environment.Info().observationSize),
          row(world::Size), channels(RewardCount), metrics(environment.Info().metricCount)
    {
    }

    ppokit::runtime::StepEnd Step(std::array<float, PolicyOutputs> const& action)
    {
        double reward = 0.0;
        return environment.Step(action.data(), observation.data(), &available, row.data(), &reward, channels.data());
    }

    Environment environment;
    std::vector<float> observation;
    std::vector<float> row;
    std::vector<double> channels;
    std::vector<double> metrics;
    std::uint8_t available = 0;
};

/** @brief The limits follow the aircraft, its flaps and its gear, and stay in order. */
void LimitsOfEachAircraft()
{
    AircraftState clean{};
    clean.airspeed = 60.0;
    AircraftState landing = clean;
    landing.flapPosition = 1.0;
    landing.gearPosition = 1.0;
    for (AircraftPerformance const& aircraft : SupportedAircraft)
    {
        AirspeedRange const up = AirspeedRangeOf(aircraft, clean);
        AirspeedRange const down = AirspeedRangeOf(aircraft, landing);
        Check(up.speed == 60.0 && down.minimum < up.minimum && down.maximum < up.maximum && down.minimum < down.maximum,
            std::string(aircraft.name) + ": flaps and gear lower both limits");
        AircraftState lost = landing;
        lost.airspeed = std::numeric_limits<double>::quiet_NaN();
        AirspeedRange const last = AirspeedRangeOf(aircraft, lost);
        Check(last.speed == last.minimum && last.minimum < last.maximum, "a lost aircraft still has limits");
    }
}

/** @brief Training episodes alternate, and a saved training state gives the same next episodes, aircraft included. */
void AResumedTrainingGoesOn()
{
    Flight first(FLIGHT_ENVIRONMENT_LIBRARY, PPO_FLIGHT_PROJECT, 7);
    auto const reset = [](Flight& flight) {
        flight.environment.Reset(flight.observation.data(), &flight.available, flight.row.data());
    };
    for (int episode = 0; episode < 3; ++episode) reset(first);
    Flight second(FLIGHT_ENVIRONMENT_LIBRARY, PPO_FLIGHT_PROJECT, 99);
    second.environment.RestoreTrainingState(first.environment.TrainingState());
    bool same = true;
    for (int episode = 0; episode < 5; ++episode)
    {
        reset(first);
        reset(second);
        same = same && first.observation == second.observation;
    }
    Check(same, "a resumed training goes on with the same episodes");
}

/** @brief The fleet: four aircraft in training, six in evaluation, told apart by their maximum speed. */
void FleetTeachesFourOfSix()
{
    constexpr std::array<double, 6> ExtendedKnots{85.0, 150.0, 135.0, 225.0, 135.0, 155.0};
    constexpr std::array<double, 6> CleanKnots{158.0, 316.0, 270.0, 575.0, 275.0, 350.0};
    constexpr std::size_t Taught = 4;
    constexpr std::size_t FirstMetric = 8;
    Flight fleet(FLIGHT_ENVIRONMENT_LIBRARY, PPO_FLIGHT_PROJECT, 7);
    auto const flies = [&](std::size_t aircraft) {
        double const knots = fleet.observation[ObservationSize + 2] / KnotsToMetersPerSecond;
        return std::abs(knots - ExtendedKnots[aircraft]) < 0.01 || std::abs(knots - CleanKnots[aircraft]) < 0.01;
    };
    for (std::size_t episode = 0; episode < 2 * Taught; ++episode)
    {
        fleet.environment.Reset(fleet.observation.data(), &fleet.available, fleet.row.data());
        Check(flies(episode % Taught), "training episodes alternate between the four aircraft taught");
    }
    for (std::uint32_t episode = 0; episode < ExtendedKnots.size(); ++episode)
    {
        fleet.environment.ResetEvaluation(4342, episode, 60, fleet.observation.data(), &fleet.available, fleet.row.data());
        Check(flies(episode) && fleet.row[world::MissionAt + world::AircraftType] == static_cast<float>(episode),
            "an evaluation flies every aircraft in turn, and the view knows which one");
        auto end = ppokit::runtime::StepEnd::Running;
        while (end == ppokit::runtime::StepEnd::Running) end = fleet.Step({1.F, 0.F, 0.F, 0.F, 0.F, 1.F});
        fleet.environment.EpisodeMetrics(fleet.metrics.data());
        for (std::size_t metric = 0; metric < ExtendedKnots.size(); ++metric)
        {
            Check(std::isnan(fleet.metrics[FirstMetric + metric]) == (metric != episode), "one metric per aircraft");
        }
        std::size_t const groups = FirstMetric + ExtendedKnots.size();
        Check(std::isnan(fleet.metrics[groups]) == (episode >= Taught)
                && std::isnan(fleet.metrics[groups + 1]) == (episode < Taught), "taught or never seen");
        float const* const range = fleet.observation.data() + ObservationSize;
        Check(range[1] < range[2], "the limits are in order, also in the last observation");
    }
}

} // namespace

int main()
{
    return Run("FlightControl3D fleet tests", [] {
        LimitsOfEachAircraft();
        FleetTeachesFourOfSix();
        AResumedTrainingGoesOn();
    });
}
