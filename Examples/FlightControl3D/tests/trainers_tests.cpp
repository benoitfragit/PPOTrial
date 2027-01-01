// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file trainers_tests.cpp
 * @brief The trainers project: two aircraft, one observation that tells them apart by their speed limits.
 *
 * Checks the limits against the configuration of each aircraft, who flies, that the 35 first values of the
 * observation and every reward are those of the project of the aircraft alone, and that a training state resumes.
 */
#include "flight_airspeed_range.hpp"
#include "flight_policy.hpp"
#include "flight_world.hpp"
#include "test_support.hpp"

#include "ppokit/environment/environment_library.hpp"

#include <array>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace world = ppo::examples::flight::world;
namespace fs = std::filesystem;
using ppokit::environment::Environment;
using ppokit::environment::EnvironmentLibrary;

constexpr std::size_t TrainersObservation = ObservationSize + 3;
constexpr std::size_t T6Metric = 8;
constexpr std::size_t Pc7Metric = 9;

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

    int Aircraft() const { return static_cast<int>(row[world::MissionAt + world::AircraftType]); }

    Environment environment;
    std::vector<float> observation;
    std::vector<float> row;
    std::vector<double> channels;
    std::vector<double> metrics;
    std::uint8_t available = 0;
};

Flight Trainers(std::uint64_t seed = 7) { return {FLIGHT_TRAINERS_LIBRARY, FLIGHT_TRAINERS_PROJECT, seed}; }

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
    AirspeedRange const t6 = AirspeedRangeOf(T6Performance, landing);
    AirspeedRange const pc7 = AirspeedRangeOf(Pc7Performance, landing);
    Check(std::abs(t6.maximum - 77.17) < 0.01 && std::abs(pc7.maximum - 69.45) < 0.01, "150 and 135 knots in m/s");
    Check(t6.minimum > pc7.minimum + 1.0, "the heavier T-6 stalls faster than the PC-7");
}

/** @brief Plays an episode of the trainers beside the same one of the aircraft's own project. */
void SameFlightAsAlone(std::uint32_t episode, char const* project, int kind)
{
    constexpr std::uint32_t Episodes = 40;
    Flight both = Trainers();
    Flight alone(FLIGHT_ENVIRONMENT_LIBRARY, project, 7);
    std::uint32_t const seed = 4342 + episode;
    both.environment.ResetEvaluation(seed, episode, Episodes, both.observation.data(), &both.available, both.row.data());
    alone.environment.ResetEvaluation(seed, episode / 2, Episodes / 2, alone.observation.data(), &alone.available, alone.row.data());
    Check(both.Aircraft() == kind, "episode " + std::to_string(episode) + " flies the expected aircraft");
    bool same = true;
    bool ordered = true;
    auto end = ppokit::runtime::StepEnd::Running;
    for (int step = 0; step < 20000 && end == ppokit::runtime::StepEnd::Running; ++step)
    {
        same = same && std::equal(alone.observation.begin(), alone.observation.end(), both.observation.begin());
        float const* const range = both.observation.data() + ObservationSize;
        ordered = ordered && std::isfinite(range[0]) && range[1] < range[2];
        float const nudge = 0.05F * static_cast<float>(step % 7 - 3);
        std::array<float, PolicyOutputs> const action{nudge, -nudge, nudge, 2.F * nudge, 0.F, 1.F};
        end = both.Step(action);
        same = same && end == alone.Step(action) && both.channels == alone.channels && both.row == alone.row;
    }
    float const* const range = both.observation.data() + ObservationSize;
    Check(end != ppokit::runtime::StepEnd::Running && same, "the trainers fly as the aircraft alone, rewards included");
    Check(ordered && std::isfinite(range[0]) && range[1] < range[2], "the limits are in order, also in the last observation");
    both.environment.EpisodeMetrics(both.metrics.data());
    Check(std::isnan(both.metrics[T6Metric]) == (kind != world::T6Texan2)
            && std::isnan(both.metrics[Pc7Metric]) == (kind != world::Pc7),
        "only the aircraft that flew has its metric");
}

/** @brief Training episodes alternate, and a saved training state gives the same next episodes. */
void TrainingAlternatesAndResumes()
{
    Flight first = Trainers();
    auto const reset = [](Flight& flight) {
        flight.environment.Reset(flight.observation.data(), &flight.available, flight.row.data());
    };
    std::vector<int> flown;
    for (int episode = 0; episode < 5; ++episode)
    {
        reset(first);
        flown.push_back(first.Aircraft());
    }
    Check(flown == std::vector<int>({world::T6Texan2, world::Pc7, world::T6Texan2, world::Pc7, world::T6Texan2}),
        "training episodes alternate between the aircraft");
    std::string const state = first.environment.TrainingState();
    Flight second = Trainers(99);
    second.environment.RestoreTrainingState(state);
    bool same = true;
    for (int episode = 0; episode < 4; ++episode)
    {
        reset(first);
        reset(second);
        same = same && first.observation == second.observation && first.Aircraft() == second.Aircraft();
    }
    Check(same, "a resumed training goes on with the same episodes");
    Flight alone(FLIGHT_ENVIRONMENT_LIBRARY, PPO_FLIGHT_T6_PROJECT, 7);
    Rejects([&] { second.environment.RestoreTrainingState(alone.environment.TrainingState()); },
        "the training state of one aircraft is refused");
}

std::string TextOf(fs::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

} // namespace

int main()
{
    return Run("FlightControl3D trainers tests", [] {
        LimitsOfEachAircraft();
        fs::path const config = fs::path(FLIGHT_TRAINERS_PROJECT) / "config";
        Check(TextOf(config / "t6texan2.json") == TextOf(T6Scenario) && TextOf(config / "pc7.json") == TextOf(Pc7Scenario),
            "the scenarios of the trainers are those of the T6 and PC7 projects");
        // A rolling start, then airborne ones, of each aircraft.
        for (std::uint32_t const pair : {0U, 5U, 19U})
        {
            SameFlightAsAlone(2 * pair, PPO_FLIGHT_T6_PROJECT, world::T6Texan2);
            SameFlightAsAlone(2 * pair + 1, PPO_FLIGHT_PC7_PROJECT, world::Pc7);
        }
        TrainingAlternatesAndResumes();
    });
}
