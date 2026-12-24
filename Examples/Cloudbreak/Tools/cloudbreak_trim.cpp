// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_trim.cpp
 * @brief Computes the trim table of an aircraft type: the level-flight trim at its trim
 *        airspeed, at altitudes spread from the arena's floor to its ceiling.
 * @details Each point is found by flying the JSBSim model in closed loop until it holds the
 * speed, the height and its wings level (Aircraft3D FlyLevelTrim). The tool prints the "trim"
 * object to record in aircraft/<name>.json; a game never searches a trim at run time.
 *
 * @verbatim
 * cloudbreak_trim --project DIR --aircraft NAME [--points N]
 * @endverbatim
 */
#include "settings.hpp"

#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ppo::examples::cloudbreak;

struct Options final
{
    std::string project;
    std::string aircraft;
    int points = 6;
};

Options ParseOptions(int argc, char** argv)
{
    Options options;
    for (int index = 1; index + 1 < argc; index += 2)
    {
        std::string const option = argv[index];
        std::string const value = argv[index + 1];
        if (option == "--project")
        {
            options.project = value;
        }
        else if (option == "--aircraft")
        {
            options.aircraft = value;
        }
        else if (option == "--points")
        {
            options.points = std::stoi(value);
        }
        else
        {
            throw std::invalid_argument("unknown option '" + option + "'");
        }
    }
    if (options.project.empty() || options.aircraft.empty() || options.points < 2)
    {
        throw std::invalid_argument("usage: cloudbreak_trim --project DIR --aircraft NAME [--points N]");
    }
    return options;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        Options const options = ParseOptions(argc, argv);
        ArenaSettings const arena = LoadArenaSettings(options.project);
        AircraftType const type = LoadAircraftType(options.project, options.aircraft);
        ppo::shared::aircraft3d::Aircraft aircraft(type.model, CLOUDBREAK_JSBSIM_DATA_ROOT, arena.timing.physicsStep);
        std::printf("  \"trim\": {\n    \"airspeed_mps\": %g,\n    \"points\": [\n", type.trim.airspeed);
        for (int point = 0; point < options.points; ++point)
        {
            double const share = static_cast<double>(point) / static_cast<double>(options.points - 1);
            double const altitude = arena.floor + share * (arena.ceiling - arena.floor);
            ppo::shared::aircraft3d::TrimSearch const search =
                ppo::shared::aircraft3d::FlyLevelTrim(aircraft, type.trim.airspeed, altitude);
            if (!search.converged)
            {
                throw std::runtime_error(options.aircraft + " does not hold level flight at "
                    + std::to_string(type.trim.airspeed) + " m/s and " + std::to_string(altitude) + " m");
            }
            std::printf("      { \"altitude_m\": %g, \"pitch_rad\": %.4f, \"pitch_control\": %.4f, \"roll_control\": %.4f, "
                        "\"throttle\": %.4f }%s\n",
                altitude, search.trim.pitch, search.trim.pitchControl, search.trim.rollControl, search.trim.throttle,
                point + 1 < options.points ? "," : "");
        }
        std::printf("    ]\n  },\n");
        return 0;
    }
    catch (std::exception const& failure)
    {
        std::cerr << "cloudbreak_trim: " << failure.what() << '\n';
        return 1;
    }
}
