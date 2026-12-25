// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Tools/cloudbreak_start_audit.cpp
 * @brief Qualifies the start generator of a stage of the copilots' curriculum before any
 *        training: where its scripted Reds appear, seen from the Blues, over many draws.
 * @details Episodes are started with seeds 1, 2, ... until `--draws` Reds have started with
 * their episode. For each, seen from the nearest living Blue: the bearing off its nose and the
 * Red's heading off its heading (8 sectors of 45 degrees, sector 0 centred on the nose), the
 * height above it (above: more than 500 m, below: less than -500 m, level otherwise), the
 * distance; the side of the arena the Red is in (north, east, south, west: the nearest wall);
 * whether the nearest Blue is the Blue of its slot; the share of start draws drawn again. The
 * delayed episodes give the table of the arrival instants; `--flown N` flies the first N
 * delayed episodes with the zero action (level flight) up to their last arrival and adds the
 * arrivals to their own table. In a flown episode both camps take the zero command, the Reds too.
 *
 * Output: percentages of the Reds per column. Read it to check that the stage's starts are spread
 * as intended (every bearing and heading sector, the three height families, every side), and that
 * the start generator does not have to redraw often. It judges the geometry only, not how hard
 * the fight is: cloudbreak_reward_audit does that.
 *
 * @verbatim
 * cloudbreak_start_audit --project DIR --stage NAME [--draws N] [--flown N]
 * @endverbatim
 */
#include "game.hpp"
#include "rules.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ppo::examples::cloudbreak;

/** @brief Alias of the shared constant. */
constexpr double Pi = ppo::shared::math3d::Pi;
constexpr std::size_t Sectors = 8; ///< Sectors of 45 degrees.
/** @brief Height difference (m) beyond which a Red counts as above or below. */
constexpr double FamilyHeight = 500.0;
/** @brief Upper bounds of the distance bins, m; one more bin beyond the last. */
constexpr std::array<double, 5> DistanceBounds{{2000.0, 3000.0, 4000.0, 6000.0, 8000.0}};
constexpr std::size_t ArrivalBins = 5; ///< Fifths of the arrival window.

/** @brief Counts of the starts of a sample. */
struct StartTable final
{
    std::uint64_t reds = 0; ///< Reds counted.
    std::array<std::uint64_t, Sectors> bearing{}; ///< Red seen from the nearest Blue's nose.
    std::array<std::uint64_t, Sectors> heading{}; ///< Red's heading relative to that Blue's.
    /** @brief Above, level, below. */
    std::array<std::uint64_t, 3> family{};
    std::array<std::uint64_t, DistanceBounds.size() + 1> distance{}; ///< To the nearest living Blue.
    /** @brief North, east, south, west. */
    std::array<std::uint64_t, 4> side{};
    /** @brief The nearest Blue is the Blue of the Red's slot (slot modulo the Blues), or another. */
    std::array<std::uint64_t, 2> slotBlue{};
};

/** @brief Command line of the tool. */
struct Options final
{
    std::string project; ///< Project folder.
    std::string stage; ///< Stage of curriculum.json.
    std::uint64_t draws = 10000; ///< Reds present at the start to collect.
    int flown = 0; ///< Delayed episodes to fly to see the arrivals.
};

/** @brief Reads the "--name value" pairs. @throws std::invalid_argument on an unknown or missing option. */
Options ReadOptions(int argc, char** argv)
{
    Options options{};
    for (int index = 1; index + 1 < argc; index += 2)
    {
        std::string const option = argv[index];
        std::string const value = argv[index + 1];
        if (option == "--project")
        {
            options.project = value;
        }
        else if (option == "--stage")
        {
            options.stage = value;
        }
        else if (option == "--draws")
        {
            options.draws = std::stoull(value);
        }
        else if (option == "--flown")
        {
            options.flown = std::stoi(value);
        }
        else
        {
            throw std::invalid_argument("unknown option '" + option + "'");
        }
    }
    if (options.project.empty() || options.stage.empty() || options.draws == 0)
    {
        throw std::invalid_argument("usage: cloudbreak_start_audit --project DIR --stage NAME [--draws N] [--flown N]");
    }
    return options;
}

/** @brief The payload of a stage of the project's curriculum.json. */
StageSettings StageOf(std::string const& project, std::string const& name)
{
    std::ifstream file(project + "/curriculum.json");
    nlohmann::json const curriculum = nlohmann::json::parse(file);
    for (nlohmann::json const& stage : curriculum.at("stages"))
    {
        if (stage.at("name") == name)
        {
            return ParseStage(name, stage.at("payload").dump());
        }
    }
    throw std::runtime_error("no stage '" + name + "' in " + project + "/curriculum.json");
}

/** @brief Sector of an angle, 0 centred on 0, counted clockwise (to the right). */
std::size_t SectorOf(double angle) noexcept
{
    double const width = 2.0 * Pi / static_cast<double>(Sectors);
    double const wrapped = ppo::shared::math3d::WrapAngle(angle + 0.5 * width);
    double const turned = wrapped < 0.0 ? wrapped + 2.0 * Pi : wrapped;
    return std::min(static_cast<std::size_t>(turned / width), Sectors - 1);
}

/** @brief Adds one Red, as it starts or arrives, to a table. */
void Count(GameState const& state, std::size_t slot, StartTable& table) noexcept
{
    Team const& blues = state.TeamOf(Side::Blue);
    Unit const& red = state.TeamOf(Side::Red).units[slot];
    std::size_t nearest = 0;
    double nearestDistance = -1.0;
    for (std::size_t blue = 0; blue < blues.count; ++blue)
    {
        if (!blues.units[blue].alive)
        {
            continue;
        }
        double const distance = ppo::shared::math3d::Distance(blues.units[blue].flight.position, red.flight.position);
        if (nearestDistance < 0.0 || distance < nearestDistance)
        {
            nearestDistance = distance;
            nearest = blue;
        }
    }
    if (nearestDistance < 0.0)
    {
        return;
    }
    Unit const& blue = blues.units[nearest];
    Vec3 const offset = red.flight.position - blue.flight.position;
    ++table.reds;
    ++table.bearing[SectorOf(std::atan2(offset.y, offset.x) - blue.flight.attitude.heading)];
    ++table.heading[SectorOf(red.flight.attitude.heading - blue.flight.attitude.heading)];
    std::size_t const family = offset.z > FamilyHeight ? 0 : (offset.z < -FamilyHeight ? 2 : 1);
    ++table.family[family];
    std::size_t bin = 0;
    while (bin < DistanceBounds.size() && nearestDistance >= DistanceBounds[bin])
    {
        ++bin;
    }
    ++table.distance[bin];
    // The nearest wall: the larger of the two coordinates in magnitude.
    Vec3 const position = red.flight.position;
    std::size_t const side = std::abs(position.x) >= std::abs(position.y) ? (position.x >= 0.0 ? 0 : 2) : (position.y >= 0.0 ? 1 : 3);
    ++table.side[side];
    ++table.slotBlue[nearest == slot % blues.count ? 0 : 1];
}

/** @brief One line of percentages. */
template<std::size_t Size>
void PrintRow(char const* name, std::array<std::uint64_t, Size> const& counts, std::uint64_t total)
{
    std::cout << std::left << std::setw(22) << name << std::right;
    for (std::uint64_t const count : counts)
    {
        double const share = total > 0 ? 100.0 * static_cast<double>(count) / static_cast<double>(total) : 0.0;
        std::cout << std::setw(8) << std::fixed << std::setprecision(1) << share;
    }
    std::cout << '\n';
}

/** @brief All the rows of one table of starts. */
void PrintTable(char const* title, StartTable const& table)
{
    std::cout << title << ": " << table.reds << " Reds, % per column\n";
    PrintRow("bearing (8 x 45 deg)", table.bearing, table.reds);
    PrintRow("heading (8 x 45 deg)", table.heading, table.reds);
    PrintRow("above/level/below", table.family, table.reds);
    PrintRow("km <2/2-3/3-4/4-6/6-8/8+", table.distance, table.reds);
    PrintRow("side N/E/S/W", table.side, table.reds);
    PrintRow("blue of slot/other", table.slotBlue, table.reds);
}

/**
 * @brief Draws episodes and prints the tables.
 * @details Loops until enough Reds are present at a start, so a stage whose Reds are always
 * delayed would not end.
 */
void Audit(Options const& options)
{
    auto const settings = std::make_shared<GameSettings const>(LoadGameSettings(options.project));
    StageSettings const stage = StageOf(options.project, options.stage);
    if (stage.red == 0)
    {
        throw std::runtime_error("stage '" + options.stage + "' has no Red");
    }
    Game game(settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(stage);
    StartTable atStart{};
    StartTable arrived{};
    std::uint64_t episodes = 0;
    std::uint64_t delayed = 0;
    std::array<std::uint64_t, ArrivalBins> instants{};
    std::uint64_t pendingReds = 0;
    int flown = 0;
    std::uint32_t seed = 1;
    while (atStart.reds < options.draws)
    {
        std::mt19937 random(seed++);
        game.Reset(random);
        ++episodes;
        Team const& reds = game.State().TeamOf(Side::Red);
        if (PendingCount(reds) == 0)
        {
            for (std::size_t slot = 0; slot < reds.count; ++slot)
            {
                Count(game.State(), slot, atStart);
            }
            continue;
        }
        ++delayed;
        double last = 0.0;
        for (std::size_t slot = 0; slot < reds.count; ++slot)
        {
            double const share = (reds.units[slot].arrivalSeconds - stage.redArrival.earliestSeconds)
                / std::max(stage.redArrival.latestSeconds - stage.redArrival.earliestSeconds, 1e-9);
            ++instants[std::min(static_cast<std::size_t>(share * ArrivalBins), ArrivalBins - 1)];
            ++pendingReds;
            last = std::max(last, reds.units[slot].arrivalSeconds);
        }
        if (flown >= options.flown)
        {
            continue;
        }
        ++flown;
        // Level flight up to each arrival: the Red is counted at the step it arrives.
        std::array<bool, TeamCapacity> seen{};
        while (game.State().outcome == Outcome::Running && game.State().seconds <= last + 0.2)
        {
            game.Step(TeamCommands{}, TeamCommands{});
            for (std::size_t slot = 0; slot < reds.count; ++slot)
            {
                if (!seen[slot] && reds.units[slot].alive)
                {
                    seen[slot] = true;
                    Count(game.State(), slot, arrived);
                }
            }
        }
    }
    StartDrawCounts const& counts = game.DrawCounts();
    std::cout << "stage " << options.stage << ": " << episodes << " episodes (seeds 1.." << (seed - 1) << "), "
              << delayed << " delayed (" << std::fixed << std::setprecision(1)
              << 100.0 * static_cast<double>(delayed) / static_cast<double>(episodes) << " %), quarter turns "
              << (stage.rotateLayout ? "drawn" : "none") << "\n";
    std::cout << "start draws: " << counts.starts << " starts, " << counts.draws << " draws, redrawn "
              << 100.0 * static_cast<double>(counts.draws - counts.starts) / static_cast<double>(std::max<std::uint64_t>(counts.draws, 1))
              << " % of the draws\n";
    PrintTable("Reds at the start of their episode", atStart);
    if (pendingReds > 0)
    {
        std::cout << "arrival instants, " << pendingReds << " Reds, % per fifth of the window ["
                  << stage.redArrival.earliestSeconds << ", " << stage.redArrival.latestSeconds << "] s\n";
        PrintRow("instant", instants, pendingReds);
    }
    if (arrived.reds > 0)
    {
        PrintTable("Reds at their arrival (zero action)", arrived);
    }
}

} // namespace

/** @brief Runs the audit; 1 on any error. */
int main(int argc, char** argv)
{
    try
    {
        Audit(ReadOptions(argc, argv));
        return 0;
    }
    catch (std::exception const& failure)
    {
        std::cerr << "cloudbreak_start_audit: " << failure.what() << '\n';
        return 1;
    }
}
