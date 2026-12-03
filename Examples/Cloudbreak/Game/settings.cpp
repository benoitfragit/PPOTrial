/**
 * @file Examples/Cloudbreak/Game/settings.cpp
 * @brief Loaders of the aircraft types and of the arena, with their validation.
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

constexpr char AircraftSchema[] = "cloudbreak.aircraft/1";
constexpr char ArenaSchema[] = "cloudbreak.arena/1";
constexpr char WeaponSchema[] = "cloudbreak.weapon/1";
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

FlightLaws ReadFlightLaws(ConfigNode laws)
{
    FlightLaws result{};
    result.bankPerHeadingError = laws.Number("bank_per_heading_error", 0.0, 20.0);
    result.maximumBank = laws.Number("maximum_bank_rad", 0.05, 1.5);
    result.rollPerBankError = laws.Number("roll_per_bank_error", 0.0, 50.0);
    result.rollRateDamping = laws.Number("roll_rate_damping", 0.0, 50.0);
    result.climbPerAltitudeError = laws.Number("climb_per_altitude_error", 0.0, 1.0);
    result.maximumClimb = laws.Number("maximum_climb_rad", 0.02, 1.2);
    result.pitchPerClimbError = laws.Number("pitch_per_climb_error", 0.0, 50.0);
    result.pitchRateDamping = laws.Number("pitch_rate_damping", 0.0, 50.0);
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

Tactic ReadTactic(ConfigNode& behaviour)
{
    std::string const text = behaviour.Text("tactic");
    if (text == "passive") return Tactic::Passive;
    if (text == "patrol") return Tactic::Patrol;
    if (text == "fighter") return Tactic::Fighter;
    behaviour.Fail("tactic", "'" + text + "' is not one of passive, patrol, fighter");
}

ScriptedBehaviour ReadBehaviour(ConfigNode behaviour, shared::obsnorm::Domain airspeedDomain)
{
    ScriptedBehaviour result{};
    result.tactic = ReadTactic(behaviour);
    result.cruiseSpeed = behaviour.Number("cruise_speed_mps", airspeedDomain.minimum, airspeedDomain.maximum);
    result.pursuitRange = behaviour.Number("pursuit_range_m", 0.0, 100000.0);
    result.fireCone = behaviour.Number("fire_cone_rad", 0.001, 1.0);
    result.fireRangeShare = behaviour.Number("fire_range_share", 0.05, 1.0);
    result.reaction = behaviour.Number("reaction_s", 0.0, 30.0);
    result.aimError = behaviour.Number("aim_error_rad", 0.0, 0.5);
    behaviour.Finish();
    return result;
}

shared::aircraft3d::LevelFlightTrim ReadTrim(ConfigNode trim, shared::obsnorm::Domain airspeedDomain)
{
    shared::aircraft3d::LevelFlightTrim result{};
    result.airspeed = trim.Number("airspeed_mps", 1.0, 1000.0);
    result.pitch = trim.Number("pitch_rad", -0.5, 0.5);
    result.pitchControl = trim.Number("pitch_control", -1.0, 1.0);
    result.throttle = trim.Number("throttle", 0.0, 1.0);
    if (result.airspeed < airspeedDomain.minimum || result.airspeed > airspeedDomain.maximum)
    {
        trim.Fail("airspeed_mps", "the trim speed is outside the aircraft's airspeed domain");
    }
    trim.Finish();
    return result;
}

PatrolSettings ReadPatrol(ConfigNode patrol, double floor, double ceiling)
{
    PatrolSettings result{};
    ConfigNode racetrack = patrol.Object("racetrack");
    result.straight = racetrack.Number("straight_m", 500.0, 20000.0);
    result.turnRadius = racetrack.Number("turn_radius_m", 200.0, 5000.0);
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
    result.engageHysteresis = patrol.Number("engage_hysteresis_s", 0.0, 600.0);
    patrol.Finish();
    return result;
}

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

StartSettings ReadStart(ConfigNode start, double floor, double ceiling)
{
    StartSettings result{};
    result.northFraction = start.Range("north_fraction", -1.0, 1.0);
    result.eastFraction = start.Range("east_fraction", -1.0, 1.0);
    result.altitude = start.Range("altitude_m", floor, ceiling);
    result.headingSpread = start.Number("heading_spread_deg", 0.0, 180.0) * DegreesToRadians;
    result.minimumSeparation = start.Number("minimum_separation_m", 50.0, 5000.0);
    start.Finish();
    return result;
}

} // namespace

AircraftType LoadAircraftType(std::filesystem::path const& project, std::string const& name)
{
    std::filesystem::path const file = project / "aircraft" / (name + ".json");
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
    type.trim = ReadTrim(root.Object("trim"), type.domains.airspeed);
    type.laws = ReadFlightLaws(root.Object("flight_laws"));
    if (type.trim.throttle > type.model.throttleLimit)
    {
        root.Fail("trim.throttle", "the trim throttle is above throttle_limit");
    }
    root.Finish();
    return type;
}

Weapon LoadWeapon(std::filesystem::path const& project, std::string const& name, double physicsStep)
{
    std::filesystem::path const file = project / "weapons" / (name + ".json");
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

std::vector<RedType> LoadRedTypes(std::filesystem::path const& project, double physicsStep)
{
    std::vector<std::filesystem::path> files;
    std::filesystem::path const folder = project / "red_types";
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
        type.loadout.weapon = LoadWeapon(project, root.Text("weapon"), physicsStep);
        type.behaviour = ReadBehaviour(root.Object("behaviour"), type.loadout.aircraft.domains.airspeed);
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
    settings.observation.shotMemory = observation.Number("shot_memory_s", 0.1, 600.0);
    observation.Finish();
    ConfigNode pilot = root.Object("scripted_pilot");
    settings.scriptedPilot.lookahead = pilot.Number("lookahead_s", 1.0, 120.0);
    settings.scriptedPilot.wallMargin = pilot.Number("wall_margin_m", 0.0, 10000.0);
    settings.scriptedPilot.altitudeMargin = pilot.Number("altitude_margin_m", 0.0, 5000.0);
    settings.scriptedPilot.recoveryClimb = pilot.Number("recovery_climb_rad", 0.01, 1.0);
    settings.scriptedPilot.trackLead = pilot.Number("track_lead_m", 50.0, 10000.0);
    settings.scriptedPilot.formationLead = pilot.Number("formation_lead_m", 50.0, 10000.0);
    settings.scriptedPilot.formationSpeedGain = pilot.Number("formation_speed_gain", 0.0, 10.0);
    settings.scriptedPilot.formationSpeedRange = pilot.Number("formation_speed_range_mps", 0.0, 200.0);
    pilot.Finish();
    settings.blueAircraft = root.Text("blue_aircraft");
    settings.blueWeapon = root.Text("blue_weapon");
    settings.collisionDistance = root.Number("collision_distance_m", 1.0, 500.0);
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

void RequireLayoutFits(ArenaSettings const& settings, shared::world3d::Arena const& arena, std::string const& stage)
{
    // A racetrack is a stadium: along a world axis it reaches half a leg, projected on that
    // axis, plus the turn radius. Its corridor must stay in the arena too.
    double const margin = settings.patrol.turnRadius + settings.patrol.lap.corridorHalfWidth;
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        Racetrack const track = MakeRacetrack(settings.patrol, arena, shared::world3d::Side::Blue, patrol);
        double const halfLeg = 0.5 * track.straight;
        double const reachNorth = halfLeg * std::abs(std::cos(track.heading)) + margin;
        double const reachEast = halfLeg * std::abs(std::sin(track.heading)) + margin;
        bool const fits = std::abs(track.center.x) + reachNorth <= arena.halfNorth
            && std::abs(track.center.y) + reachEast <= arena.halfEast;
        if (!fits)
        {
            throw ConfigError(stage + ": the racetrack of patrol " + std::to_string(patrol + 1)
                + " (arena.json: patrol.tracks) does not fit in an arena of "
                + std::to_string(static_cast<int>(2.0 * arena.halfNorth)) + " m with its corridor");
        }
    }
}

} // namespace ppo::examples::cloudbreak

