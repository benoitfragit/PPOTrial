// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/settings_tests.cpp
 * @brief The project's configuration loads, and a faulty file is refused with an error that
 *        names the file and the field: missing, unknown, mistyped, out of range, inconsistent.
 *        The trim recorded in each aircraft file really holds level flight in JSBSim.
 *
 * Why it matters: a silently ignored or mistyped setting changes a training without a trace.
 */
#include "settings.hpp"

#include "check.hpp"
#include "test_project.hpp"

#include <cmath>

namespace {

using namespace ppo::examples::cloudbreak;
using ppo::examples::cloudbreak::tests::RepositoryProject;
using ppo::examples::cloudbreak::tests::TemporaryProject;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;
using Json = nlohmann::json;

/** @brief The repository's files load into SI settings. */
void RepositoryConfigurationLoads()
{
    ArenaSettings const arena = LoadArenaSettings(RepositoryProject());
    Check(Near(arena.timing.physicsStep, 1.0 / 120.0, 1e-15) && arena.timing.substeps == 12,
        "JSBSim runs at 120 Hz, decisions at 10 Hz");
    Check(Near(arena.timing.DecisionStep(), 0.1, 1e-12), "a decision lasts 0.1 s");
    Check(Near(arena.floor, 600.0) && Near(arena.ceiling, 8000.0), "floor 600 m, ceiling 8000 m");
    Check(Near(arena.start.headingSpread, 30.0 * ppo::shared::math3d::DegreesToRadians, 1e-12),
        "angles are converted to radians");
    ppo::shared::world3d::Arena const box = MakeArena(arena, 70000.0);
    Check(Near(box.halfNorth, 35000.0) && Near(box.halfEast, 35000.0) && Near(box.floor, 600.0),
        "a 70 km arena has 35 km half extents");
    Check(arena.blueAircraft == "jet", "the learned team flies the jet");
    Check(arena.patrol.lap.gates == 26 && Near(arena.patrol.straight, 14000.0) && Near(arena.patrol.turnRadius, 5600.0),
        "racetracks have 14 km legs, 5.6 km turns and 26 gates");
    Check(Near(arena.patrol.drawnStraight.minimum, 9275.0) && Near(arena.patrol.drawnStraight.maximum, 18725.0)
            && Near(arena.patrol.drawnTurnRadius.minimum, 5075.0) && Near(arena.patrol.drawnTurnRadius.maximum, 6125.0),
        "a patrol mission draws legs of 9.3 to 18.7 km and turns of 5.1 to 6.1 km");
    Check(arena.lidar.lidar.azimuthRays == 16 && arena.lidar.lidar.elevationRays == 8,
        "the lidar has 16 by 8 rays");
    // The red camp's racetrack is the half turn of the blue one.
    Racetrack const blueTrack = MakeRacetrack(arena.patrol, box, ppo::shared::world3d::Side::Blue, 0);
    Racetrack const redTrack = MakeRacetrack(arena.patrol, box, ppo::shared::world3d::Side::Red, 0);
    Check(Near(redTrack.center.x, -blueTrack.center.x) && Near(redTrack.center.y, -blueTrack.center.y)
            && Near(redTrack.center.z, blueTrack.center.z),
        "a red racetrack is the half turn of the blue one, at the same height");
    Check(Near(std::abs(ppo::shared::math3d::WrapAngle(redTrack.heading - blueTrack.heading)), ppo::shared::math3d::Pi,
            1e-12),
        "a red racetrack is flown the other way");
    RequireLayoutFits(arena, box, 0, "test");
    RejectsNaming([&] { RequireLayoutFits(arena, MakeArena(arena, 30000.0), 0, "stage 'tiny'"); },
        "stage 'tiny': the racetrack of patrol", "racetracks that do not fit in a small arena are refused by stage");
    AircraftType const jet = LoadAircraftType(RepositoryProject(), "jet");
    Check(jet.name == "jet" && jet.model.jsbsimModel == "jet", "the jet names its flight model");
    Check(jet.hitPoints == 3 && Near(jet.hitRadius, 40.0), "a jet has 3 hit points and a 40 m hit sphere");
    Check(Near(jet.domains.airspeed.minimum, 80.0) && Near(jet.domains.airspeed.maximum, 520.0),
        "the airspeed domain is read");
}

/** @brief A personal project in the former layout: aircraft/, weapons/ and red_types/ beside project.json. */
void FormerLayoutLoads()
{
    TemporaryProject const project;
    GameSettings const expected = LoadGameSettings(project.Path());
    for (char const* folder : {"aircraft", "weapons", "red_types"})
    {
        std::filesystem::rename(project.Path() / "config" / folder, project.Path() / folder);
    }
    GameSettings const former = LoadGameSettings(project.Path());
    Check(former.redTypes.size() == expected.redTypes.size() && !former.redTypes.empty()
            && former.blue.missile.Carried() == expected.blue.missile.Carried(),
        "the former layout loads the same aircraft, weapons and red types");
}

/** @brief Loads the arena of a temporary project after an edit and expects an error naming `fragment`. */
void ArenaRejected(std::function<void(Json&)> const& edit, std::string const& fragment, std::string const& message)
{
    TemporaryProject const project;
    project.Edit("config/arena.json", edit);
    RejectsNaming([&] { LoadArenaSettings(project.Path()); }, fragment, message);
}

void AircraftRejected(std::function<void(Json&)> const& edit, std::string const& fragment,
    std::string const& message)
{
    TemporaryProject const project;
    project.Edit("config/aircraft/jet.json", edit);
    RejectsNaming([&] { LoadAircraftType(project.Path(), "jet"); }, fragment, message);
}

/** @brief Loads the whole project after an edit of one of its files and expects an error naming `fragment`. */
void ProjectRejected(char const* file, std::function<void(Json&)> const& edit, std::string const& fragment,
    std::string const& message)
{
    TemporaryProject const project;
    project.Edit(file, edit);
    RejectsNaming([&] { LoadGameSettings(project.Path()); }, fragment, message);
}

/** @brief Like ProjectRejected, in a copy armed with the gun of the engine's tests (ArmProject). */
void ArmedProjectRejected(char const* file, std::function<void(Json&)> const& edit, std::string const& fragment,
    std::string const& message)
{
    TemporaryProject const project;
    ArmProject(project);
    project.Edit(file, edit);
    RejectsNaming([&] { LoadGameSettings(project.Path()); }, fragment, message);
}

/** @brief Weapons and red types are validated like the rest: the file and the field are named. */
void FaultyWeaponsAndRedTypesAreRefused()
{
    GameSettings const settings = LoadGameSettings(RepositoryProject());
    Check(!settings.blue.weapon.Carried() && settings.blue.missile.Carried(), "the learned team carries missiles and no gun");
    for (RedType const& type : settings.redTypes)
    {
        Check(!type.loadout.weapon.Carried() && type.loadout.missile.Carried(), "every red type carries missiles and no gun");
    }
    {
        TemporaryProject const armed;
        ArmProject(armed);
        GameSettings const gun = LoadGameSettings(armed.Path());
        Check(gun.blue.weapon.name == "m3" && gun.blue.weapon.range && gun.blue.weapon.range->LongestRange() > 500.0,
            "the engine still loads a gun with its range table");
    }
    Check(settings.redTypes.size() >= 3 && RedTypeIndex(settings, "drone") == 0 && RedTypeIndex(settings, "ghost") == -1,
        "the red types are loaded in name order");
    Check(settings.redTypes[static_cast<std::size_t>(RedTypeIndex(settings, "fighter"))].behaviour.tactic == Tactic::Fighter
            && settings.redTypes[static_cast<std::size_t>(RedTypeIndex(settings, "drone"))].behaviour.tactic == Tactic::Passive,
        "each red type has its tactic");
    ArmedProjectRejected("config/weapons/m3.json", [](Json& weapon) { weapon["lethal_speed_mps"] = 400; },
        "m3.json: lethal_speed_mps: the lethal speed must be under the muzzle speed", "a bullet that is never lethal");
    ArmedProjectRejected("config/weapons/m3.json", [](Json& weapon) { weapon["lifetime_s"] = 6; }, "m3.json: lifetime_s: more than",
        "more bullets in flight than the game keeps");
    ArmedProjectRejected("config/weapons/m3.json", [](Json& weapon) { weapon["range_table"]["speed_samples"] = 1; },
        "m3.json: range_table.speed_samples", "a range table with a single sample");
    ArmedProjectRejected("config/weapons/m3.json", [](Json& weapon) { weapon["range_table"]["elevation_rad"] = {1.0, -1.0}; },
        "m3.json: range_table.elevation_rad", "a range table whose bounds are reversed");
    ArmedProjectRejected("config/weapons/m3.json", [](Json& weapon) { weapon["calibre"] = 12.7; }, "m3.json: calibre: unknown field",
        "an unknown field of a weapon");
    ProjectRejected("config/red_types/fighter.json", [](Json& type) { type["behaviour"]["tactic"] = "kamikaze"; },
        "fighter.json: behaviour.tactic: 'kamikaze' is not one of passive, patrol, fighter, striker", "an unknown tactic");
    ProjectRejected("config/red_types/fighter.json", [](Json& type) { type["behaviour"]["cruise_speed_mps"] = 600; },
        "fighter.json: behaviour.cruise_speed_mps", "a cruise speed outside the aircraft's domain");
    ProjectRejected("config/red_types/fighter.json", [](Json& type) { type["weapon"] = "laser"; }, "laser.json",
        "a red type that names a weapon the project does not have");
    ProjectRejected("config/aircraft/jet.json", [](Json& aircraft) { aircraft.erase("flight_laws"); },
        "jet.json: flight_laws: missing field", "an aircraft without flight laws");
    ProjectRejected("config/arena.json", [](Json& arena) { arena["blue_weapon"] = "laser"; }, "laser.json",
        "an arena that names a gun the project does not have");
    ProjectRejected("config/red_types/fighter.json", [](Json& type) { type["missile"] = "laser"; }, "laser.json",
        "a red type that names a missile the project does not have");
    ProjectRejected("config/red_types/fighter.json", [](Json& type) { type["behaviour"]["fire_cone_rad"] = 0.03; },
        "fighter.json: behaviour.fire_cone_rad: unknown field", "gunnery for a red type without a gun");
    ArmedProjectRejected("config/red_types/fighter.json", [](Json& type) { type["behaviour"].erase("reaction_s"); },
        "fighter.json: behaviour.reaction_s: missing field", "a red type with a gun and no reaction time");
    // A hostile zone must leave every camp what it needs: the stage that switches it on is refused otherwise.
    auto const zoneRejected = [](double north, double east, std::string const& fragment, std::string const& message) {
        TemporaryProject const project;
        project.Edit("config/arena.json", [&](Json& arena) {
            arena["hostile_zones"]["places"][0] = {{"north_fraction", north}, {"east_fraction", east}};
        });
        ArenaSettings const arena = LoadArenaSettings(project.Path());
        RejectsNaming([&] { RequireLayoutFits(arena, MakeArena(arena, 70000.0), 1, "stage 'zones'"); }, fragment, message);
    };
    zoneRejected(0.95, 0.0, "stage 'zones': hostile zone 1 (arena.json: hostile_zones.places) crosses a limit",
        "a zone that leaves the arena is refused");
    {
        TemporaryProject const project;
        project.Edit("config/arena.json", [](Json& arena) { arena["patrol"]["racetrack"]["drawn_straight_m"] = {9275, 49000}; });
        ArenaSettings const arena = LoadArenaSettings(project.Path());
        RejectsNaming([&] { RequireLayoutFits(arena, MakeArena(arena, 70000.0), 0, "stage 'long'"); },
            "stage 'long': the largest racetrack of a patrol mission",
            "drawn racetracks that cannot fit in the arena are refused");
    }
    zoneRejected(-0.7, 0.05, "covers an objective", "a zone on the blue objective is refused");
    zoneRejected(0.7, 0.0, "covers an objective", "a zone on the red objective's place is refused");
    zoneRejected(-0.38, -0.42, "covers", "a zone on a racetrack or a start box is refused");
    zoneRejected(0.45, 0.6, "covers", "a zone on the Reds' racetrack or start box is refused");
    ProjectRejected("config/arena.json", [](Json& arena) { arena["objective"]["north_fraction"] = 0.5; },
        "arena.json: objective.north_fraction", "a blue objective outside the Blues' half is refused");
    ProjectRejected("config/arena.json", [](Json& arena) { arena["scripted_pilot"]["strike_break_m"] = 14000; },
        "arena.json: scripted_pilot.strike_distance_m", "a strike that breaks away before it dives is refused");
    ProjectRejected("config/red_types/wolf.json", [](Json& type) { type["behaviour"]["coordination"] = "swarm"; },
        "wolf.json: behaviour.coordination: 'swarm' is not one of none, pincer, cover", "an unknown coordination");
    ProjectRejected("config/red_types/rookie.json", [](Json& type) { type["behaviour"]["attack_bank_rad"] = 2.0; },
        "rookie.json: behaviour.attack_bank_rad", "an attack bank beyond the laws' range is refused");
    ProjectRejected("config/arena.json", [](Json& arena) { arena["scripted_pilot"]["lookahead_s"] = 0; },
        "arena.json: scripted_pilot.lookahead_s", "a scripted pilot that does not look ahead");
}

/** @brief Every kind of fault names its file and its field. */
void FaultyFilesAreRefused()
{
    ArenaRejected([](Json& arena) { arena.erase("floor_m"); }, "arena.json: floor_m: missing field",
        "a missing field is named");
    ArenaRejected([](Json& arena) { arena["flor_m"] = 300; }, "arena.json: flor_m: unknown field",
        "a misspelt field is named");
    ArenaRejected([](Json& arena) { arena["start"]["minimum_separation_m"] = 1; },
        "arena.json: start.minimum_separation_m: 1 is outside [50, 5000]", "an out-of-range value is named with its range");
    ArenaRejected([](Json& arena) { arena["timing"]["physics_hz"] = "fast"; },
        "arena.json: timing.physics_hz: expected an integer", "a mistyped value is named");
    ArenaRejected([](Json& arena) { arena["timing"]["decision_hz"] = 7; },
        "arena.json: timing.decision_hz: physics_hz must be a multiple", "inconsistent rates are refused");
    ArenaRejected([](Json& arena) { arena["ceiling_m"] = 200; }, "arena.json: ceiling_m: the ceiling must be above",
        "a ceiling under the floor is refused");
    ArenaRejected([](Json& arena) { arena["start"]["altitude_m"] = Json::array({100, 1900}); },
        "arena.json: start.altitude_m", "a start under the floor is refused");
    ArenaRejected([](Json& arena) { arena["start"]["east_fraction"] = Json::array({0.5, -0.5}); },
        "arena.json: start.east_fraction: the low bound", "a reversed range is refused");
    ArenaRejected([](Json& arena) { arena["schema"] = "cloudbreak.arena/9"; }, "arena.json: schema",
        "another schema version is refused");
    ArenaRejected([](Json& arena) { arena["patrol"]["tracks"].erase(3); }, "arena.json: patrol.tracks: 3 elements",
        "a missing racetrack is refused");
    ArenaRejected([](Json& arena) { arena["patrol"]["tracks"][1]["altitude_m"] = 9000; },
        "arena.json: patrol.tracks[1].altitude_m", "a racetrack above the ceiling is refused, naming its index");
    ArenaRejected([](Json& arena) { arena["lidar"]["elevation_span_deg"] = 90; },
        "arena.json: lidar.elevation_span_deg", "a vertical lidar row is refused");
    AircraftRejected([](Json& aircraft) { aircraft["domains"]["airspeed_mps"] = Json::array({320, 320}); },
        "jet.json: domains.airspeed_mps: a normalization domain", "an empty normalization domain is refused");
    AircraftRejected([](Json& aircraft) { aircraft["trim"]["airspeed_mps"] = 600; },
        "jet.json: trim.airspeed_mps: the trim speed is outside", "a trim outside the airspeed domain is refused");
    AircraftRejected([](Json& aircraft) { aircraft["throttle_limit"] = 0.2; }, "jet.json: trim.points[0].throttle",
        "a trim throttle above the throttle limit is refused");
    AircraftRejected([](Json& aircraft) { aircraft["trim"]["points"][1]["altitude_m"] = 100; },
        "jet.json: trim.points[1].altitude_m: the points of a trim table go by increasing altitude",
        "a trim table out of order is refused");
    AircraftRejected([](Json& aircraft) { aircraft["trim"]["points"] = Json::array(); }, "jet.json: trim.points",
        "an aircraft without a trim is refused");
    AircraftRejected([](Json& aircraft) { aircraft["hit_points"] = 0; }, "jet.json: hit_points: 0 is outside [1, 100]",
        "an aircraft without hit points is refused");
    AircraftRejected([](Json& aircraft) { aircraft["domains"].erase("sideslip_rad"); },
        "jet.json: domains.sideslip_rad: missing field", "a missing domain is named");
    TemporaryProject const project;
    RejectsNaming([&] { LoadAircraftType(project.Path(), "spitfire"); }, "spitfire.json: cannot open",
        "an aircraft without a file is refused by name");
    project.Write("config/arena.json", "{ not json");
    RejectsNaming([&] { LoadArenaSettings(project.Path()); }, "arena.json: not valid JSON",
        "a file that is not JSON is refused by name");
}

/** @brief An aircraft file's trim table holds level flight, open loop, from the first instant, at any altitude of the arena. */
void RecordedTrimHoldsLevelFlight(std::string const& name)
{
    AircraftType const type = LoadAircraftType(RepositoryProject(), name);
    ArenaSettings const arena = LoadArenaSettings(RepositoryProject());
    ppo::shared::aircraft3d::Aircraft aircraft(type.model, CLOUDBREAK_JSBSIM_DATA_ROOT, arena.timing.physicsStep);
    int const stepsPerSecond = static_cast<int>(std::lround(1.0 / arena.timing.physicsStep));
    Check(type.trim.points.size() >= 2 && type.trim.points.front().altitude <= arena.floor
            && type.trim.points.back().altitude >= arena.ceiling,
        name + ": the trim table spans the arena from its floor to its ceiling");
    // At the points of the table and between them: a start with the trim of its own altitude
    // and the controls of that trim stays where it is.
    for (double const altitude : {700.0, 1300.0, 2080.0, 2800.0, 3560.0, 5700.0, 7600.0})
    {
        std::string const where = name + " at " + std::to_string(static_cast<int>(altitude)) + " m: ";
        ppo::shared::aircraft3d::LevelFlightTrim const trim = type.trim.At(altitude);
        ppo::shared::aircraft3d::FlightControls const controls{trim.pitchControl, trim.rollControl, 0.0, trim.throttle};
        ppo::shared::aircraft3d::AircraftState state = aircraft.Reset({{0.0, 0.0, altitude}, 0.0}, trim);
        double largestLoad = 0.0;
        for (int step = 0; step < stepsPerSecond; ++step)
        {
            state = aircraft.Advance(controls);
            largestLoad = std::max(largestLoad, std::abs(state.loadFactor - 1.0));
        }
        // The jet starts at 330 m/s: 2.7 times the dynamic pressure of a 200 m/s start, so the
        // settling of its flight controls in the first second weighs 2.7 times as much.
        Check(std::abs(state.velocity.z) < 1.5 && std::abs(state.pitchRate) < 0.03 && std::abs(state.attitude.roll) < 0.04
                && largestLoad < 0.45,
            where + "nothing moves in the first second: no kick in pitch, in roll or in load");
        for (int step = stepsPerSecond; step < 20 * stepsPerSecond; ++step)
        {
            state = aircraft.Advance(controls);
            largestLoad = std::max(largestLoad, std::abs(state.loadFactor - 1.0));
        }
        Check(state.finite && Near(state.altitude, altitude, 80.0), where + "the trim holds the altitude within 80 m over 20 s");
        Check(Near(state.airspeed, type.trim.airspeed, 2.0), where + "the trim holds the speed within 2 m/s");
        Check(std::abs(state.attitude.roll) < 0.12 && largestLoad < 0.45, where + "the wings stay about level, the load about 1 g");
    }
    // The recorded table is the one the tool finds today: a model that changed is noticed.
    ppo::shared::aircraft3d::TrimSearch const search =
        ppo::shared::aircraft3d::FlyLevelTrim(aircraft, type.trim.airspeed, type.trim.points[1].altitude);
    ppo::shared::aircraft3d::LevelFlightTrim const& recorded = type.trim.points[1].trim;
    Check(search.converged && Near(search.trim.pitchControl, recorded.pitchControl, 0.003)
            && Near(search.trim.throttle, recorded.throttle, 0.005) && Near(search.trim.rollControl, recorded.rollControl, 0.003)
            && Near(search.trim.pitch, recorded.pitch, 0.002),
        name + ": the recorded trim table is the one cloudbreak_trim computes");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakSettingsTests", [] {
        RepositoryConfigurationLoads();
        FormerLayoutLoads();
        FaultyFilesAreRefused();
        FaultyWeaponsAndRedTypesAreRefused();
        RecordedTrimHoldsLevelFlight("jet");
    });
}
