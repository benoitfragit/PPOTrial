// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file flight_trim_tool.cpp
 * @brief Command-line tool: prints the JSBSim trim of a scenario's nominal approach.
 *
 * Role in the chain: configuration tooling only. The approach trim is the action reference of
 * a scenario ("initial.elevatorTrim" and "initial.throttle"): run it when configuring a new
 * aircraft. It never runs during training or inference.
 *
 * @code
 * flight_trim --project Examples/FlightControl3D/projects/Fleet --scenario pc7.json
 * @endcode
 * prints one [FLIGHT_TRIM] line per method (JSBSim's FGTrim, then the simulated flight) for
 * the glide path of the scenario and for level flight.
 *
 * Read next: Simulation/flight_trim.hpp (FlyTrim), Simulation/jsbsim_aircraft.hpp (FGTrim).
 */
#include "flight_trim.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ppo::examples::flight;

/** @brief Height above the runway the trimmed conditions are flown at, in metres. */
constexpr double TrimHeightMeters = 300.0;

/** @brief Prints one trim result as a [FLIGHT_TRIM] line. */
void PrintTrimLine(Config const& config, char const* method, double pathDegrees, double speed,
    TrimResult const& trim)
{
    std::cout << "[FLIGHT_TRIM] aircraft=" << config.aircraft << " method=" << method << " path_deg="
        << pathDegrees << " speed_mps=" << speed << " elevator=" << trim.elevator << " throttle="
        << trim.throttle << " pitch_deg=" << trim.pitch / DegreesToRadians << " converged="
        << std::boolalpha << trim.converged << '\n';
}

/**
 * @brief Prints the trim of the nominal approach and of level flight, with JSBSim's FGTrim
 *        and by simulated flight.
 * @details FGTrim cannot trim a turboprop such as the PC-7; the simulated flight can.
 * @param config Validated scenario.
 */
void PrintTrim(Config const& config)
{
    JsbsimAircraft aircraft(config, DefaultDataRoot());
    TrimCondition condition{};
    condition.calibratedSpeed = config.mission.approachSpeed;
    condition.flap = config.initial.approachFlap;
    condition.heightMeters = TrimHeightMeters;
    for (double const pathDegrees : {-config.mission.glideDegrees, 0.0})
    {
        condition.flightPathRadians = pathDegrees * DegreesToRadians;
        PrintTrimLine(config, "jsbsim", pathDegrees, condition.calibratedSpeed, aircraft.Trim(condition));
        PrintTrimLine(config, "flight", pathDegrees, condition.calibratedSpeed, FlyTrim(aircraft, config,
            condition));
    }
}

/**
 * @brief Loads the scenario of the command line.
 * @throws std::invalid_argument for anything but `--project DIR --scenario FILE`.
 */
Config ScenarioConfig(int argc, char** argv)
{
    if (argc != 5 || std::string_view(argv[1]) != "--project" || std::string_view(argv[3]) != "--scenario")
    {
        throw std::invalid_argument("usage: flight_trim --project DIR --scenario FILE (a file of its config folder)");
    }
    std::filesystem::path const project = argv[2];
    return LoadConfig(project, project / "config" / argv[4]);
}

} // namespace

/** @brief Loads the scenario of the command line and prints its trims; returns 1 with a [FLIGHT_ERROR] line
 * on failure. */
int main(int argc, char** argv)
{
    try
    {
        PrintTrim(ScenarioConfig(argc, argv));
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "[FLIGHT_ERROR] " << error.what() << '\n';
        return 1;
    }
}
