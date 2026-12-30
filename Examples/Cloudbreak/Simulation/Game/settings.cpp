// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/settings.cpp
 * @brief Loaders of the aircraft, weapons, missiles, red types and arena, with their
 *        validation; placement of the racetracks, objectives and zones in an arena.
 * @details Every value is read with a range (config_reader.hpp) and every unknown field is an
 * error. Cross-field rules that a game relies on are checked here, once, at loading. The
 * placement functions turn fractions of the blue layout into metres for either camp.
 */
#include "settings.hpp"

#include "config_reader.hpp"
#include "math3d.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ppo::examples::cloudbreak {
namespace {

using shared::math3d::DegreesToRadians;

/** @brief "schema" of an aircraft file. */
constexpr char AircraftSchema[] = "cloudbreak.aircraft/1";
/** @brief "schema" of config/arena.json. */
constexpr char ArenaSchema[] = "cloudbreak.arena/1";
/** @brief "schema" of a gun file. */
constexpr char WeaponSchema[] = "cloudbreak.weapon/1";
/** @brief "schema" of a missile file. */
constexpr char MissileSchema[] = "cloudbreak.missile/1";
/** @brief "schema" of a red type file. */
constexpr char RedTypeSchema[] = "cloudbreak.red_type/1";

/** @brief Checks the "schema" field of a file's root object. */
void RequireSchema(ConfigNode& root, char const* expected)
{
    std::string const schema = root.Text("schema");
    if (schema != expected)
    {
        root.Fail("schema", "'" + schema + "' is not '" + expected + "'");
    }
}

/** @brief Reads the "domains" object of an aircraft. */
FlightDomains ReadDomains(ConfigNode domains)
{
    FlightDomains result{};
    result.airspeed = domains.Domain("airspeed_mps", 0.0, 1000.0);
    result.altitude = domains.Domain("altitude_m", 0.0, 20000.0);
    result.angleOfAttack = domains.Domain("angle_of_attack_rad", -1.6, 1.6);
    result.sideslip = domains.Domain("sideslip_rad", -1.6, 1.6);
    result.loadFactor = domains.Domain("load_factor_g", -20.0, 20.0);
    result.rollRate = domains.Domain("roll_rate_rps", -20.0, 20.0);
    result.pitchRate = domains.Domain("pitch_rate_rps", -20.0, 20.0);
    result.yawRate = domains.Domain("yaw_rate_rps", -20.0, 20.0);
    result.throttle = domains.Domain("throttle", 0.0, 1.0);
    domains.Finish();
    return result;
}

/** @brief Reads the "flight_laws" object of an aircraft. */
FlightLaws ReadFlightLaws(ConfigNode laws)
{
    FlightLaws result{};
    result.bankPerHeadingError = laws.Number("bank_per_heading_error", 0.0, 20.0);
    result.maximumBank = laws.Number("maximum_bank_rad", 0.05, 1.5);
    result.rollPerBankError = laws.Number("roll_per_bank_error", 0.0, 50.0);
    result.rollRateDamping = laws.Number("roll_rate_damping", 0.0, 50.0);
    result.climbPerAltitudeError = laws.Number("climb_per_altitude_error", 0.0, 1.0);
    result.maximumClimb = laws.Number("maximum_climb_rad", 0.02, 1.2);
    result.maximumDive = laws.Number("maximum_dive_rad", 0.02, 1.2);
    result.pitchPerClimbError = laws.Number("pitch_per_climb_error", 0.0, 50.0);
    result.pitchRateDamping = laws.Number("pitch_rate_damping", 0.0, 50.0);
    result.maximumPitchAction = laws.Number("maximum_pitch_action", 0.05, 1.0);
    result.powerPerSpeedError = laws.Number("power_per_speed_error", 0.0, 10.0);
    result.yawPerSideslip = laws.Number("yaw_per_sideslip", -50.0, 50.0);
    laws.Finish();
    return result;
}

/** @brief One sampled interval of a range table: its bounds in [minimum, maximum] and its sample count. */
shared::ballistics::Sampling ReadSampling(ConfigNode& table, char const* range, char const* samples, double minimum,
    double maximum)
{
    constexpr int MostSamples = 64;
    shared::obsnorm::Domain const bounds = table.Domain(range, minimum, maximum);
    return {bounds.minimum, bounds.maximum, static_cast<std::size_t>(table.Integer(samples, 2, MostSamples))};
}

/** @brief Reads "tactic". */
Tactic ReadTactic(ConfigNode& behaviour)
{
    std::string const text = behaviour.Text("tactic");
    if (text == "passive") return Tactic::Passive;
    if (text == "patrol") return Tactic::Patrol;
    if (text == "fighter") return Tactic::Fighter;
    if (text == "striker") return Tactic::Striker;
    behaviour.Fail("tactic", "'" + text + "' is not one of passive, patrol, fighter, striker");
}

/** @brief Reads "coordination". */
Coordination ReadCoordination(ConfigNode& behaviour)
{
    std::string const text = behaviour.Text("coordination");
    if (text == "none") return Coordination::None;
    if (text == "pincer") return Coordination::Pincer;
    if (text == "cover") return Coordination::Cover;
    behaviour.Fail("coordination", "'" + text + "' is not one of none, pincer, cover");
}

/** @brief The behaviour of a red type; its gunnery (fire cone, range, reaction, aim error) only with a gun. */
ScriptedBehaviour ReadBehaviour(ConfigNode behaviour, shared::obsnorm::Domain airspeedDomain, bool gun)
{
    ScriptedBehaviour result{};
    result.tactic = ReadTactic(behaviour);
    result.coordination = ReadCoordination(behaviour);
    result.cruiseSpeed = behaviour.Number("cruise_speed_mps", airspeedDomain.minimum, airspeedDomain.maximum);
    result.pursuitRange = behaviour.Number("pursuit_range_m", 0.0, 100000.0);
    if (gun)
    {
        result.fireCone = behaviour.Number("fire_cone_rad", 0.001, 1.0);
        result.fireRangeShare = behaviour.Number("fire_range_share", 0.05, 1.0);
        result.reaction = behaviour.Number("reaction_s", 0.0, 30.0);
        result.aimError = behaviour.Number("aim_error_rad", 0.0, 0.5);
    }
    if (behaviour.Has("attack_bank_rad"))
    {
        result.attackBank = behaviour.Number("attack_bank_rad", 0.05, 1.5);
    }
    behaviour.Finish();
    return result;
}

/** @brief Most points of a trim table. */
constexpr std::size_t MostTrimPoints = 16;

/** @brief Reads the "trim" table of an aircraft. */
TrimTable ReadTrim(ConfigNode trim, shared::obsnorm::Domain airspeedDomain, double throttleLimit)
{
    TrimTable table{};
    table.airspeed = trim.Number("airspeed_mps", 1.0, 1000.0);
    if (table.airspeed < airspeedDomain.minimum || table.airspeed > airspeedDomain.maximum)
    {
        trim.Fail("airspeed_mps", "the trim speed is outside the aircraft's airspeed domain");
    }
    for (ConfigNode& point : trim.Objects("points", 1, MostTrimPoints))
    {
        TrimPoint entry{};
        entry.altitude = point.Number("altitude_m", 0.0, 20000.0);
        entry.trim.airspeed = table.airspeed;
        entry.trim.pitch = point.Number("pitch_rad", -0.5, 0.5);
        entry.trim.pitchControl = point.Number("pitch_control", -1.0, 1.0);
        entry.trim.rollControl = point.Number("roll_control", -1.0, 1.0);
        entry.trim.throttle = point.Number("throttle", 0.0, 1.0);
        if (entry.trim.throttle > throttleLimit)
        {
            point.Fail("throttle", "the trim throttle is above throttle_limit");
        }
        if (!table.points.empty() && entry.altitude <= table.points.back().altitude)
        {
            point.Fail("altitude_m", "the points of a trim table go by increasing altitude");
        }
        point.Finish();
        table.points.push_back(entry);
    }
    trim.Finish();
    return table;
}

/** @brief Reads "patrol" of arena.json; track altitudes must lie between floor and ceiling. */
PatrolSettings ReadPatrol(ConfigNode patrol, double floor, double ceiling)
{
    PatrolSettings result{};
    ConfigNode racetrack = patrol.Object("racetrack");
    result.straight = racetrack.Number("straight_m", 500.0, 50000.0);
    result.turnRadius = racetrack.Number("turn_radius_m", 200.0, 20000.0);
    result.drawnStraight = racetrack.Range("drawn_straight_m", 500.0, 50000.0);
    result.drawnTurnRadius = racetrack.Range("drawn_turn_radius_m", 200.0, 20000.0);
    result.lap.gates = racetrack.Integer("gates", 4, 64);
    result.lap.corridorHalfWidth = racetrack.Number("corridor_half_width_m", 50.0, 5000.0);
    racetrack.Finish();
    result.lapsRequired = patrol.Integer("laps_required", 1, 20);
    std::vector<ConfigNode> tracks = patrol.Objects("tracks", MaximumPatrols, MaximumPatrols);
    for (std::size_t index = 0; index < tracks.size(); ++index)
    {
        ConfigNode& track = tracks[index];
        result.tracks[index].northFraction = track.Number("north_fraction", -1.0, 1.0);
        result.tracks[index].eastFraction = track.Number("east_fraction", -1.0, 1.0);
        result.tracks[index].heading = track.Number("heading_deg", -360.0, 360.0) * DegreesToRadians;
        result.tracks[index].altitude = track.Number("altitude_m", floor, ceiling);
        track.Finish();
    }
    ConfigNode wedge = patrol.Object("wedge");
    result.wedgeBack = wedge.Number("back_m", 20.0, 2000.0);
    result.wedgeSide = wedge.Number("side_m", 20.0, 2000.0);
    wedge.Finish();
    result.lookahead = patrol.Number("lookahead_m", 10.0, 100000.0);
    patrol.Finish();
    return result;
}

/** @brief Reads "lidar" of arena.json. */
LidarConfiguration ReadLidar(ConfigNode lidar)
{
    LidarConfiguration result{};
    result.lidar.azimuthRays = static_cast<std::size_t>(lidar.Integer("azimuth_rays", 1, 256));
    result.lidar.elevationRays = static_cast<std::size_t>(lidar.Integer("elevation_rays", 1, 64));
    result.lidar.elevationSpan = lidar.Number("elevation_span_deg", 1.0, 89.0) * DegreesToRadians;
    result.lidar.range = lidar.Number("range_m", 100.0, 50000.0);
    result.mateEnvelope = lidar.Number("mate_envelope_m", 10.0, 2000.0);
    lidar.Finish();
    return result;
}

/** @brief Reads "start" of arena.json; start altitudes must lie between floor and ceiling. */
StartSettings ReadStart(ConfigNode start, double floor, double ceiling)
{
    StartSettings result{};
    result.northFraction = start.Range("north_fraction", -1.0, 1.0);
    result.eastFraction = start.Range("east_fraction", -1.0, 1.0);
    result.altitude = start.Range("altitude_m", floor, ceiling);
    result.headingSpread = start.Number("heading_spread_deg", 0.0, 180.0) * DegreesToRadians;
    result.minimumSeparation = start.Number("minimum_separation_m", 50.0, 5000.0);
    result.aroundDistance = start.Range("around_distance_m", 1000.0, 100000.0);
    result.objectiveClearance = start.Number("objective_clearance_m", 0.0, 100000.0);
    start.Finish();
    return result;
}

/**
 * @brief A folder of data files of the project: config/<name>, or <name> beside project.json
 *        in a project written before they moved to config/.
 */
std::filesystem::path DataFolder(std::filesystem::path const& project, char const* name)
{
    std::filesystem::path const folder = project / "config" / name;
    std::filesystem::path const former = project / name;
    return !std::filesystem::is_directory(folder) && std::filesystem::is_directory(former) ? former : folder;
}

} // namespace

shared::aircraft3d::LevelFlightTrim TrimTable::At(double altitude) const noexcept
{
    // Piecewise linear in altitude, held at the end points: the trim changes with air density.
    if (altitude <= points.front().altitude)
    {
        return points.front().trim;
    }
    for (std::size_t index = 1; index < points.size(); ++index)
    {
        TrimPoint const& upper = points[index];
        if (altitude > upper.altitude)
        {
            continue;
        }
        TrimPoint const& lower = points[index - 1];
        double const share = (altitude - lower.altitude) / (upper.altitude - lower.altitude);
        auto const mix = [share](double below, double above) { return below + share * (above - below); };
        shared::aircraft3d::LevelFlightTrim trim{};
        trim.airspeed = airspeed;
        trim.pitch = mix(lower.trim.pitch, upper.trim.pitch);
        trim.pitchControl = mix(lower.trim.pitchControl, upper.trim.pitchControl);
        trim.throttle = mix(lower.trim.throttle, upper.trim.throttle);
        trim.rollControl = mix(lower.trim.rollControl, upper.trim.rollControl);
        return trim;
    }
    return points.back().trim;
}

AircraftType LoadAircraftType(std::filesystem::path const& project, std::string const& name)
{
    std::filesystem::path const file = DataFolder(project, "aircraft") / (name + ".json");
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    RequireSchema(root, AircraftSchema);
    AircraftType type{};
    type.name = name;
    type.model.jsbsimModel = root.Text("jsbsim_model");
    type.model.throttleLimit = root.Number("throttle_limit", 0.1, 1.0);
    type.model.fuelShare = root.Number("fuel_share", 0.0, 1.0);
    type.hitRadius = root.Number("hit_radius_m", 1.0, 200.0);
    type.hitPoints = root.Integer("hit_points", 1, 100);
    type.domains = ReadDomains(root.Object("domains"));
    type.trim = ReadTrim(root.Object("trim"), type.domains.airspeed, type.model.throttleLimit);
    type.laws = ReadFlightLaws(root.Object("flight_laws"));
    root.Finish();
    return type;
}

Weapon LoadWeapon(std::filesystem::path const& project, std::string const& name, double physicsStep)
{
    std::filesystem::path const file = DataFolder(project, "weapons") / (name + ".json");
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    RequireSchema(root, WeaponSchema);
    Weapon weapon{};
    weapon.name = name;
    weapon.gun.muzzleSpeed = root.Number("muzzle_speed_mps", 50.0, 2000.0);
    weapon.gun.lethalSpeed = root.Number("lethal_speed_mps", 10.0, 2000.0);
    weapon.gun.lifetime = root.Number("lifetime_s", 0.1, 30.0);
    weapon.gun.dragFactor = root.Number("drag_factor_m2_per_kg", 0.0, 0.1);
    weapon.gun.shotInterval = root.Number("shot_interval_s", 0.01, 60.0);
    weapon.gun.rounds = root.Integer("rounds", 1, 100000);
    weapon.gun.armingDistance = root.Number("arming_distance_m", 0.0, 5000.0);
    if (weapon.gun.lethalSpeed >= weapon.gun.muzzleSpeed)
    {
        root.Fail("lethal_speed_mps", "the lethal speed must be under the muzzle speed");
    }
    // The game keeps a fixed number of bullets in flight per aircraft.
    if (weapon.gun.lifetime > weapon.gun.shotInterval * static_cast<double>(BulletsPerAircraft))
    {
        root.Fail("lifetime_s", "more than " + std::to_string(BulletsPerAircraft)
            + " bullets of one aircraft would be in flight (lifetime_s / shot_interval_s)");
    }
    ConfigNode table = root.Object("range_table");
    shared::ballistics::RangeGrid grid{};
    grid.shooterSpeed = ReadSampling(table, "shooter_speed_mps", "speed_samples", 0.0, 1000.0);
    grid.elevation = ReadSampling(table, "elevation_rad", "elevation_samples", -1.5, 1.5);
    grid.airDensity = ReadSampling(table, "air_density_kgm3", "density_samples", 0.05, 2.0);
    grid.step = physicsStep;
    table.Finish();
    root.Finish();
    weapon.range = std::make_shared<shared::ballistics::RangeTable const>(weapon.gun, grid);
    return weapon;
}

MissileType LoadMissileType(std::filesystem::path const& project, std::string const& name)
{
    std::filesystem::path const file = DataFolder(project, "weapons") / (name + ".json");
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    RequireSchema(root, MissileSchema);
    MissileType missile{};
    missile.name = name;
    missile.speed = root.Number("speed_mps", 10.0, 2000.0);
    missile.turnRate = root.Number("turn_rate_deg_s", 1.0, 360.0) * DegreesToRadians;
    missile.lifetime = root.Number("lifetime_s", 0.5, 120.0);
    missile.hitRadius = root.Number("hit_radius_m", 1.0, 1000.0);
    missile.seekerCone = root.Number("seeker_cone_deg", 1.0, 90.0) * DegreesToRadians;
    missile.launchCone = root.Has("launch_cone_deg")
        ? root.Number("launch_cone_deg", 1.0, missile.seekerCone / DegreesToRadians) * DegreesToRadians
        : missile.seekerCone;
    missile.lockRange = root.Number("lock_range_m", 10.0, 100000.0);
    missile.launchDistance = root.Number("launch_distance_m", 10.0, missile.lockRange);
    missile.rounds = root.Integer("rounds", 1, 100);
    root.Finish();
    return missile;
}

std::vector<RedType> LoadRedTypes(std::filesystem::path const& project, double physicsStep)
{
    std::vector<std::filesystem::path> files;
    std::filesystem::path const folder = DataFolder(project, "red_types");
    if (std::filesystem::is_directory(folder))
    {
        for (std::filesystem::directory_entry const& entry : std::filesystem::directory_iterator(folder))
        {
            if (entry.path().extension() == ".json")
            {
                files.push_back(entry.path());
            }
        }
    }
    // The order of a directory listing depends on the platform: the types are kept by name.
    std::sort(files.begin(), files.end());
    std::vector<RedType> types;
    for (std::filesystem::path const& file : files)
    {
        nlohmann::json const document = ReadJsonFile(file);
        ConfigNode root(document, file.filename().string(), "");
        RequireSchema(root, RedTypeSchema);
        RedType type{};
        type.name = file.stem().string();
        type.loadout.aircraft = LoadAircraftType(project, root.Text("aircraft"));
        // A red type carries a gun only when its file names one.
        if (root.Has("weapon"))
        {
            type.loadout.weapon = LoadWeapon(project, root.Text("weapon"), physicsStep);
        }
        // A red type carries missiles only when its file names them.
        if (root.Has("missile"))
        {
            type.loadout.missile = LoadMissileType(project, root.Text("missile"));
        }
        type.behaviour = ReadBehaviour(root.Object("behaviour"), type.loadout.aircraft.domains.airspeed,
            type.loadout.weapon.Carried());
        root.Finish();
        types.push_back(std::move(type));
    }
    return types;
}

ArenaSettings LoadArenaSettings(std::filesystem::path const& project)
{
    std::filesystem::path const file = project / "config" / "arena.json";
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    RequireSchema(root, ArenaSchema);
    ArenaSettings settings{};
    ConfigNode timing = root.Object("timing");
    int const physicsHz = timing.Integer("physics_hz", 30, 1000);
    int const decisionHz = timing.Integer("decision_hz", 1, 100);
    if (physicsHz % decisionHz != 0)
    {
        timing.Fail("decision_hz", "physics_hz must be a multiple of decision_hz");
    }
    timing.Finish();
    settings.timing = {1.0 / physicsHz, physicsHz / decisionHz};
    settings.floor = root.Number("floor_m", 0.0, 20000.0);
    settings.ceiling = root.Number("ceiling_m", 0.0, 20000.0);
    if (settings.ceiling <= settings.floor)
    {
        root.Fail("ceiling_m", "the ceiling must be above the floor");
    }
    settings.start = ReadStart(root.Object("start"), settings.floor, settings.ceiling);
    ConfigNode control = root.Object("control");
    settings.control.filterSeconds = control.Number("filter_seconds", 0.0, 5.0);
    settings.control.yawAuthority = control.Number("yaw_authority", 0.0, 1.0);
    control.Finish();
    settings.patrol = ReadPatrol(root.Object("patrol"), settings.floor, settings.ceiling);
    settings.lidar = ReadLidar(root.Object("lidar"));
    ConfigNode observation = root.Object("observation");
    settings.observation.relativePosition = observation.Number("relative_position_m", 100.0, 100000.0);
    settings.observation.relativeVelocity = observation.Number("relative_velocity_mps", 1.0, 1000.0);
    settings.observation.trackOffset = observation.Number("track_offset_m", 100.0, 100000.0);
    settings.observation.wedgeOffset = observation.Number("wedge_offset_m", 10.0, 10000.0);
    observation.Finish();
    ConfigNode objective = root.Object("objective");
    settings.objective.northFraction = objective.Number("north_fraction", -1.0, 0.0);
    settings.objective.eastFraction = objective.Number("east_fraction", -1.0, 1.0);
    settings.objective.hitRadius = objective.Number("hit_radius_m", 1.0, 1000.0);
    settings.objective.hitPoints = objective.Integer("hit_points", 1, 1000);
    settings.objective.threatRadius = objective.Number("threat_radius_m", 100.0, 100000.0);
    objective.Finish();
    ConfigNode zones = root.Object("hostile_zones");
    settings.hostileZones.radius = zones.Number("radius_m", 100.0, 20000.0);
    settings.hostileZones.damageInterval = zones.Number("damage_interval_s", 0.1, 600.0);
    for (ConfigNode& place : zones.Objects("places", 0, MaximumZonePlaces))
    {
        settings.hostileZones.places.push_back({place.Number("north_fraction", -1.0, 1.0),
            place.Number("east_fraction", -1.0, 1.0)});
        place.Finish();
    }
    zones.Finish();
    ConfigNode pilot = root.Object("scripted_pilot");
    settings.scriptedPilot.lookahead = pilot.Number("lookahead_s", 1.0, 120.0);
    settings.scriptedPilot.wallMargin = pilot.Number("wall_margin_m", 0.0, 10000.0);
    settings.scriptedPilot.altitudeMargin = pilot.Number("altitude_margin_m", 0.0, 5000.0);
    settings.scriptedPilot.recoveryClimb = pilot.Number("recovery_climb_rad", 0.01, 1.0);
    settings.scriptedPilot.trackLead = pilot.Number("track_lead_m", 50.0, 10000.0);
    settings.scriptedPilot.formationLead = pilot.Number("formation_lead_m", 50.0, 10000.0);
    settings.scriptedPilot.formationSpeedGain = pilot.Number("formation_speed_gain", 0.0, 10.0);
    settings.scriptedPilot.formationSpeedRange = pilot.Number("formation_speed_range_mps", 0.0, 200.0);
    settings.scriptedPilot.altitudeLookahead = pilot.Number("altitude_lookahead_s", 0.5, 120.0);
    settings.scriptedPilot.strikeAltitude = pilot.Number("strike_altitude_m", settings.floor, settings.ceiling);
    settings.scriptedPilot.strikeDistance = pilot.Number("strike_distance_m", 100.0, 20000.0);
    settings.scriptedPilot.strikeBreak = pilot.Number("strike_break_m", 0.0, 20000.0);
    settings.scriptedPilot.strikeEgress = pilot.Number("strike_egress_m", 100.0, 50000.0);
    if (settings.scriptedPilot.strikeBreak >= settings.scriptedPilot.strikeDistance
        || settings.scriptedPilot.strikeDistance >= settings.scriptedPilot.strikeEgress)
    {
        pilot.Fail("strike_distance_m", "a strike needs strike_break_m < strike_distance_m < strike_egress_m");
    }
    settings.scriptedPilot.pincerOffset = pilot.Number("pincer_offset_m", 0.0, 10000.0);
    settings.scriptedPilot.mateSeparation = pilot.Number("mate_separation_m", 0.0, 5000.0);
    pilot.Finish();
    settings.blueAircraft = root.Text("blue_aircraft");
    // The learned team carries a gun, and missiles, only when the arena names them.
    if (root.Has("blue_weapon"))
    {
        settings.blueWeapon = root.Text("blue_weapon");
    }
    if (root.Has("blue_missile"))
    {
        settings.blueMissile = root.Text("blue_missile");
    }
    settings.collisionDistance = root.Number("collision_distance_m", 1.0, 500.0);
    settings.nearMissRadius = root.Number("near_miss_radius_m", 1.0, 5000.0);
    // Kept as text: stage.hpp validates it like any stage of curriculum.json.
    (void)root.Object("default_stage");
    settings.defaultStage = document.at("default_stage").dump();
    root.Finish();
    return settings;
}

shared::world3d::Arena MakeArena(ArenaSettings const& settings, double sideMetres) noexcept
{
    constexpr double Half = 0.5;
    return {Half * sideMetres, Half * sideMetres, settings.floor, settings.ceiling};
}

Racetrack MakeRacetrack(PatrolSettings const& settings, shared::world3d::Arena const& arena,
    shared::world3d::Side side, std::size_t patrol) noexcept
{
    TrackPlacement const& placement = settings.tracks[patrol];
    Vec3 const blueCentre{placement.northFraction * arena.halfNorth, placement.eastFraction * arena.halfEast,
        placement.altitude};
    Racetrack track{};
    track.center = shared::world3d::PlaceForSide(blueCentre, side);
    track.heading = shared::world3d::HeadingForSide(placement.heading, side);
    track.straight = settings.straight;
    track.turnRadius = settings.turnRadius;
    return track;
}

std::array<Racetrack, MaximumPatrols> ConfiguredRacetracks(PatrolSettings const& settings,
    shared::world3d::Arena const& arena, shared::world3d::Side side) noexcept
{
    std::array<Racetrack, MaximumPatrols> racetracks{};
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        racetracks[patrol] = MakeRacetrack(settings, arena, side, patrol);
    }
    return racetracks;
}

namespace {

/** @brief What a racetrack's turns keep from the arena's limits: its corridor, and as much again. */
double WallMargin(PatrolSettings const& settings) noexcept
{
    return 2.0 * settings.lap.corridorHalfWidth;
}

} // namespace

Racetrack PlacedRacetrack(PatrolSettings const& settings, shared::world3d::Arena const& arena,
    shared::world3d::Side side, std::size_t placement, double heading, double straight, double turnRadius) noexcept
{
    Racetrack track = MakeRacetrack(settings, arena, side, placement);
    track.heading = shared::world3d::HeadingForSide(heading, side);
    track.straight = straight;
    track.turnRadius = turnRadius;
    // A drawn heading or size may not fit at the placement: the centre is moved inwards only as
    // far as needed, keeping the draw as it is (decision 146).
    TrackReach const reach = ReachOf(track);
    double const roomNorth = std::max(0.0, arena.halfNorth - reach.north - WallMargin(settings));
    double const roomEast = std::max(0.0, arena.halfEast - reach.east - WallMargin(settings));
    track.center.x = std::clamp(track.center.x, -roomNorth, roomNorth);
    track.center.y = std::clamp(track.center.y, -roomEast, roomEast);
    return track;
}

shared::world3d::GroundObjective MakeObjective(ObjectiveSettings const& settings, shared::world3d::Arena const& arena,
    shared::world3d::Side side) noexcept
{
    Vec3 const blueLayout{settings.northFraction * arena.halfNorth, settings.eastFraction * arena.halfEast, 0.0};
    return {shared::world3d::PlaceForSide(blueLayout, side), settings.hitRadius, settings.hitPoints, settings.hitPoints};
}

shared::world3d::CylinderZone MakeHostileZone(HostileZoneSettings const& settings, shared::world3d::Arena const& arena,
    std::size_t place) noexcept
{
    ZonePlace const& where = settings.places[place];
    return {where.northFraction * arena.halfNorth, where.eastFraction * arena.halfEast, settings.radius,
        shared::world3d::Side::Blue};
}

namespace {

/** @brief Horizontal distance from a point to a start box of camp `side` (0 inside). */
double DistanceToStartBox(StartSettings const& start, shared::world3d::Arena const& arena, shared::world3d::Side side,
    double north, double east) noexcept
{
    // The red box is the blue one turned by half a turn: the point is turned instead.
    Vec3 const point = shared::world3d::PlaceForSide(Vec3{north, east, 0.0}, side);
    double const outsideNorth = std::max({start.northFraction.minimum * arena.halfNorth - point.x,
        point.x - start.northFraction.maximum * arena.halfNorth, 0.0});
    double const outsideEast = std::max({start.eastFraction.minimum * arena.halfEast - point.y,
        point.y - start.eastFraction.maximum * arena.halfEast, 0.0});
    return std::hypot(outsideNorth, outsideEast);
}

/** @brief Refuses a hostile zone that leaves the arena or covers what a camp needs to play. */
void RequireZoneFits(ArenaSettings const& settings, shared::world3d::Arena const& arena, std::size_t place,
    std::string const& stage)
{
    shared::world3d::CylinderZone const zone = MakeHostileZone(settings.hostileZones, arena, place);
    auto const refuse = [&](std::string const& reason) {
        throw ConfigError(stage + ": hostile zone " + std::to_string(place + 1)
            + " (arena.json: hostile_zones.places) " + reason + " in an arena of "
            + std::to_string(static_cast<int>(2.0 * arena.halfNorth)) + " m");
    };
    if (std::abs(zone.north) + zone.radius > arena.halfNorth || std::abs(zone.east) + zone.radius > arena.halfEast)
    {
        refuse("crosses a limit");
    }
    for (shared::world3d::Side const side : {shared::world3d::Side::Blue, shared::world3d::Side::Red})
    {
        shared::world3d::GroundObjective const objective = MakeObjective(settings.objective, arena, side);
        if (std::hypot(objective.position.x - zone.north, objective.position.y - zone.east) < zone.radius + objective.hitRadius)
        {
            refuse("covers an objective");
        }
        if (DistanceToStartBox(settings.start, arena, side, zone.north, zone.east) < zone.radius)
        {
            refuse("covers a start box");
        }
        for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
        {
            Racetrack const track = MakeRacetrack(settings.patrol, arena, side, patrol);
            if (ProjectOnTrack(track, Vec3{zone.north, zone.east, track.center.z}).distance < zone.radius)
            {
                refuse("covers the racetrack of patrol " + std::to_string(patrol + 1));
            }
        }
    }
}

} // namespace

void RequireLayoutFits(ArenaSettings const& settings, shared::world3d::Arena const& arena, std::size_t hostileZones,
    std::string const& stage)
{
    for (std::size_t place = 0; place < hostileZones; ++place)
    {
        if (place >= settings.hostileZones.places.size())
        {
            throw ConfigError(stage + ": hostile_zones: " + std::to_string(hostileZones) + " zones, but arena.json places "
                + std::to_string(settings.hostileZones.places.size()));
        }
        RequireZoneFits(settings, arena, place, stage);
    }
    double const margin = WallMargin(settings.patrol);
    std::string const arenaText = std::to_string(static_cast<int>(2.0 * arena.halfNorth)) + " m";
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        Racetrack const track = MakeRacetrack(settings.patrol, arena, shared::world3d::Side::Blue, patrol);
        TrackReach const reach = ReachOf(track);
        bool const fits = std::abs(track.center.x) + reach.north + margin <= arena.halfNorth
            && std::abs(track.center.y) + reach.east + margin <= arena.halfEast;
        if (!fits)
        {
            throw ConfigError(stage + ": the racetrack of patrol " + std::to_string(patrol + 1)
                + " (arena.json: patrol.tracks) does not fit in an arena of " + arenaText + " with its corridor");
        }
    }
    // Along a world axis, a racetrack turned any way reaches at most half its leg plus its turn radius.
    double const drawnReach = 0.5 * settings.patrol.drawnStraight.maximum + settings.patrol.drawnTurnRadius.maximum;
    if (drawnReach + margin > std::min(arena.halfNorth, arena.halfEast))
    {
        throw ConfigError(stage + ": the largest racetrack of a patrol mission (arena.json: "
            "patrol.racetrack.drawn_straight_m, drawn_turn_radius_m) does not fit in an arena of " + arenaText
            + " with its corridor");
    }
}

} // namespace ppo::examples::cloudbreak

