// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/settings.hpp
 * @brief Validated settings of a Cloudbreak game, read from the project's JSON files.
 * @details Aircraft types (config/aircraft/\<name\>.json), weapons (config/weapons/\<name\>.json), scripted
 * red types (config/red_types/\<name\>.json) and the arena (config/arena.json) are data: a new
 * aircraft, weapon or red type is a new file, with no code to change. Every loader validates
 * its file and throws a ConfigError naming the file and the faulty field (config_reader.hpp).
 * Units are SI and radians once loaded; the files say their units in the field names (_m, _s,
 * _deg, _mps).
 *
 * Places that follow the arena's size are written as fractions of its half extents, in the blue
 * layout (north and east from the centre); the red camp is its half turn. A stage can then
 * change the arena's size. settings.cpp loads and checks; LoadGameSettings is in game.cpp.
 */
#pragma once

#include "aircraft3d.hpp"
#include "ballistics.hpp"
#include "capacities.hpp"
#include "lidar3d.hpp"
#include "obsnorm.hpp"
#include "racetrack.hpp"
#include "world3d.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ppo::examples::cloudbreak {

/** @brief Normalization domains of an aircraft's flight quantities (the flight envelope). */
struct FlightDomains final
{
    /** @brief Airspeed, in m/s. */
    shared::obsnorm::Domain airspeed{};
    /** @brief Altitude above sea level, in metres. */
    shared::obsnorm::Domain altitude{};
    /** @brief Angle of attack, in radians. */
    shared::obsnorm::Domain angleOfAttack{};
    /** @brief Sideslip angle, in radians. */
    shared::obsnorm::Domain sideslip{};
    /** @brief Load factor, in g. */
    shared::obsnorm::Domain loadFactor{};
    /** @brief Body roll rate, in rad/s. */
    shared::obsnorm::Domain rollRate{};
    /** @brief Body pitch rate, in rad/s. */
    shared::obsnorm::Domain pitchRate{};
    /** @brief Body yaw rate, in rad/s. */
    shared::obsnorm::Domain yawRate{};
    /** @brief Throttle, in [0, 1]. */
    shared::obsnorm::Domain throttle{};
};

/**
 * @brief Gains of the simple flight laws a scripted pilot flies an aircraft type with:
 *        heading by bank, climb angle by pitch, airspeed by power.
 */
struct FlightLaws final
{
    /** @brief Bank asked per radian of heading error. */
    double bankPerHeadingError{};
    /** @brief Limit of that bank, in radians. */
    double maximumBank{};
    /** @brief Roll action per radian of bank error. */
    double rollPerBankError{};
    /** @brief Roll action removed per rad/s of roll rate (damping). */
    double rollRateDamping{};
    /** @brief Climb angle asked per metre of altitude error, in rad/m. */
    double climbPerAltitudeError{};
    /** @brief Steepest climb asked, in radians. */
    double maximumClimb{};
    /** @brief Steepest descent asked, in radians, positive. */
    double maximumDive{};
    /** @brief Pitch action per radian of climb-angle error. */
    double pitchPerClimbError{};
    /** @brief Pitch action removed per rad/s of pitch rate (damping). */
    double pitchRateDamping{};
    /** @brief Largest pitch action it gives, in (0, 1]: bounds the load factor of a pull at speed. */
    double maximumPitchAction{};
    /** @brief Power action per m/s of airspeed error. */
    double powerPerSpeedError{};
    /** @brief Yaw action per radian of sideslip (turn coordination). */
    double yawPerSideslip{};
};

/** @brief The level-flight trim of an aircraft at one altitude. */
struct TrimPoint final
{
    /** @brief Altitude above sea level of the point, in metres. */
    double altitude{};
    /** @brief Level flight at that altitude and the table's airspeed. */
    shared::aircraft3d::LevelFlightTrim trim{};
};

/**
 * @brief The level-flight trims of an aircraft at its trim airspeed, by altitude.
 * @details The pitch control, the roll control and the throttle that hold level flight
 * change with the density of the air: one trim is right at one altitude only. The table is
 * computed by the cloudbreak_trim tool and recorded in config/aircraft/\<name\>.json.
 */
struct TrimTable final
{
    /** @brief True airspeed of every point, in metres per second. */
    double airspeed{};
    /** @brief Points by increasing altitude; at least one. */
    std::vector<TrimPoint> points;

    /** @brief The trim at an altitude: interpolated between two points, the nearest point's beyond the table. */
    shared::aircraft3d::LevelFlightTrim At(double altitude) const noexcept;
};

/** @brief One aircraft type: its JSBSim model and variants, its trims, its envelope, its hull. */
struct AircraftType final
{
    /** @brief Name of its file, config/aircraft/\<name\>.json. */
    std::string name;
    /** @brief JSBSim model, power and fuel variants. */
    shared::aircraft3d::AircraftModel model;
    /** @brief Level flight a start and the zero action hold, at the aircraft's altitude. */
    TrimTable trim{};
    /** @brief Flight envelope used to normalize observations. */
    FlightDomains domains{};
    /** @brief Radius of the sphere a projectile must cross to hit, in metres. */
    double hitRadius{};
    /** @brief Hit points: one per bullet hit or per damage interval in a hostile zone; a missile takes them all. */
    int hitPoints{};
    /** @brief Gains of the flight laws of a scripted or reference pilot. */
    FlightLaws laws{};
};

/**
 * @brief Reads config/aircraft/\<name\>.json of a project.
 * @throws ConfigError naming the file and the field.
 */
AircraftType LoadAircraftType(std::filesystem::path const& project, std::string const& name);

/** @brief One weapon: its gun and bullet, and the table of its lethal range (immutable, shared). */
struct Weapon final
{
    /** @brief Name of its file, config/weapons/\<name\>.json. */
    std::string name;
    /** @brief Gun and bullet. */
    shared::ballistics::GunSettings gun{};
    /** @brief Its range table; null for a loadout without a gun. */
    std::shared_ptr<shared::ballistics::RangeTable const> range;

    /** @brief Whether the loadout carries a gun at all. */
    bool Carried() const noexcept { return range != nullptr; }
};

/**
 * @brief Reads config/weapons/\<name\>.json of a project and fills its range table.
 * @param project Folder of the project.
 * @param name Name of the weapon file, without extension.
 * @param physicsStep Step of the bullets, in seconds: the table is computed with it.
 * @throws ConfigError naming the file and the field.
 */
Weapon LoadWeapon(std::filesystem::path const& project, std::string const& name, double physicsStep);

/**
 * @brief A missile of the game: an arcade homing round, not the model of any real weapon.
 * @details It flies at a constant speed and turns towards the target it locked at launch (an
 * enemy aircraft or the enemy ground objective), by
 * at most a fixed turn rate; it loses its target for good when the target leaves its seeker
 * cone, and it is gone at the end of its lifetime. A shot taken near and behind tends to hit;
 * from far, or when the target turns hard across its path, the target can escape it.
 */
struct MissileType final
{
    /** @brief Name of its file, config/weapons/\<name\>.json. */
    std::string name;
    /** @brief Constant speed, in m/s. */
    double speed{};
    /** @brief Largest turn rate of its flight path, in rad/s. */
    double turnRate{};
    /** @brief Flight time after which it is gone, in seconds. */
    double lifetime{};
    /** @brief Proximity-fuse radius around the missile centre, in metres. */
    double hitRadius{};
    /** @brief Half-angle of the seeker cone around its flight path, in radians. */
    double seekerCone{};
    /**
     * @brief Half-angle within which scripted pilots and the assisted launcher may fire,
     *        in radians. It cannot exceed the seeker cone.
     */
    double launchCone{};
    /** @brief Farthest enemy it can lock at launch, in metres. */
    double lockRange{};
    /**
     * @brief Distance under which the reference launches at the enemy it locks, in metres:
     *        the rule of the scripted pilots and of an assisted launch, and the reach that
     *        the Engagement reward leads to.
     */
    double launchDistance{};
    /** @brief Missiles an aircraft carries; 0 for an aircraft without missiles. */
    int rounds{};

    /** @brief Whether the loadout carries missiles at all. */
    bool Carried() const noexcept { return rounds > 0; }
};

/**
 * @brief Reads config/weapons/\<name\>.json of a project, a missile (schema cloudbreak.missile/1).
 * @throws ConfigError naming the file and the field.
 */
MissileType LoadMissileType(std::filesystem::path const& project, std::string const& name);

/** @brief What an aircraft of the game flies and fires. */
struct Loadout final
{
    /** @brief The aircraft. */
    AircraftType aircraft{};
    /** @brief Its gun; none when Weapon::Carried is false. */
    Weapon weapon{};
    /** @brief Its missiles; none when `missile.rounds` is 0. */
    MissileType missile{};
};

/** @brief What a scripted Red does with its patrol and with the Blues. */
enum class Tactic : std::uint8_t
{
    /** @brief Flies straight and level inside the arena; never fires. */
    Passive,
    /** @brief Flies its patrol's racetrack in formation; never fires. */
    Patrol,
    /** @brief Patrols, and attacks a Blue that comes within its pursuit range or fires at its team. */
    Fighter,
    /** @brief Attacks the enemy's ground objective, which its lock prefers; a fighter where there is none. */
    Striker,
};

/** @brief How a scripted Red works with its patrol, by rules internal to the red team. */
enum class Coordination : std::uint8_t
{
    None,
    /** @brief The patrol takes its leader's target and its wingmen come at it from both sides. */
    Pincer,
    /** @brief A wingman covers its leader: it attacks what comes within its pursuit range of the leader. */
    Cover,
};

/** @brief Behaviour of a scripted Red: precision, reactivity, aggressiveness. */
struct ScriptedBehaviour final
{
    /** @brief What it does. */
    Tactic tactic = Tactic::Passive;
    /** @brief How it works with its patrol. */
    Coordination coordination = Coordination::None;
    /** @brief Airspeed it holds, in m/s. */
    double cruiseSpeed{};
    /** @brief Distance under which a fighter attacks a Blue, in metres (aggressiveness). */
    double pursuitRange{};
    /** @brief Largest angle between its nose and its aim at which its gun fires, in radians (precision); gun only. */
    double fireCone{};
    /** @brief Share of its gun's range within which it fires, in (0, 1]; gun only. */
    double fireRangeShare{};
    /** @brief Time its aim must hold before the first shot, in seconds (reactivity); gun only. */
    double reaction{};
    /** @brief Largest constant error of its aim, drawn for each episode, in radians (precision); gun only. */
    double aimError{};
    /**
     * @brief Largest bank it takes while it attacks, in radians (manoeuvrability): a smaller
     *        one widens its turns in a fight. Elsewhere, and to turn back from a wall, it
     *        flies with the bank of its aircraft type. 0: the aircraft type's everywhere.
     */
    double attackBank{};
};

/** @brief One type of scripted Red: what it flies and fires, and how it behaves. */
struct RedType final
{
    /** @brief Name of its file, config/red_types/\<name\>.json. */
    std::string name;
    /** @brief What it flies and fires. */
    Loadout loadout{};
    /** @brief How its script behaves. */
    ScriptedBehaviour behaviour{};
};

/**
 * @brief Reads every file config/red_types/\<name\>.json of a project, in name order.
 * @param project Folder of the project.
 * @param physicsStep Step of the bullets, in seconds.
 * @throws ConfigError naming the file and the field.
 */
std::vector<RedType> LoadRedTypes(std::filesystem::path const& project, double physicsStep);

/** @brief Fixed time steps: JSBSim integrates `substeps` times per decision. */
struct TimingSettings final
{
    /** @brief JSBSim integration step, in seconds. */
    double physicsStep{};
    /** @brief Physics steps per decision step (physics_hz / decision_hz). */
    int substeps{};

    /** @brief Time between two decisions of the pilots, in seconds. */
    double DecisionStep() const noexcept { return physicsStep * substeps; }
};

/** @brief Where and how a camp's aircraft start, in the blue layout (red: its half turn). */
struct StartSettings final
{
    /** @brief North range of the start box, as fractions of the arena's north half extent. */
    shared::obsnorm::Domain northFraction{};
    /** @brief East range of the start box, as fractions of the arena's east half extent. */
    shared::obsnorm::Domain eastFraction{};
    /** @brief Start heights, in metres. */
    shared::obsnorm::Domain altitude{};
    /** @brief Half width of the heading draw around north (blue layout), in radians. */
    double headingSpread{};
    /** @brief Smallest distance between two starts, in metres. */
    double minimumSeparation{};
    /** @brief Distance of a Red's "around" start from the Blue it is drawn about, in metres. */
    shared::obsnorm::Domain aroundDistance{};
    /** @brief Least horizontal distance of any start from the opposing camp's ground objective, when there is one, in metres. */
    double objectiveClearance{};
};

/** @brief How a pilot's action becomes flight controls. */
struct ControlSettings final
{
    /** @brief Time constant of the first-order filter on the commanded controls, in seconds. */
    double filterSeconds{};
    /** @brief Share of the yaw control a full yaw action commands. */
    double yawAuthority{};
};

/** @brief Where a patrol's racetrack is, in the blue layout (red: its half turn). */
struct TrackPlacement final
{
    /** @brief North of the track's centre, as a fraction of the arena's half extent. */
    double northFraction{};
    /** @brief East of the track's centre, as a fraction of the arena's half extent. */
    double eastFraction{};
    /** @brief True heading of the first leg, in radians. */
    double heading{};
    /** @brief Height of the track, in metres. */
    double altitude{};
};

/** @brief Patrols: one racetrack each, a wedge behind the leader. */
struct PatrolSettings final
{
    /** @brief Length of each straight leg of a configured racetrack, in metres. */
    double straight{};
    /** @brief Radius of its turns, in metres. */
    double turnRadius{};
    /** @brief Range of the leg drawn for a racetrack of a patrol mission, in metres. */
    shared::obsnorm::Domain drawnStraight{};
    /** @brief Range of the turn radius drawn for it, in metres. */
    shared::obsnorm::Domain drawnTurnRadius{};
    /** @brief Gates and corridor that validate a lap. */
    LapRules lap{};
    /** @brief Laps each living leader must validate for a patrol mission to succeed. */
    int lapsRequired{};
    /** @brief Racetrack of each patrol of a team, in patrol order. */
    std::array<TrackPlacement, MaximumPatrols> tracks{};
    /** @brief Distance of a wedge row behind the row ahead of it, in metres (WedgePlace). */
    double wedgeBack{};
    /** @brief Sideways distance of a wedge row from the leader's line, per row, in metres. */
    double wedgeSide{};
    /**
     * @brief Distance ahead of the point a patrol aims at, in metres: along the racetrack for a
     *        leader, along the leader's path from the wedge place for a wingman. One source
     *        for the observation (PatrolGuidance) and the rewards (PatrolTracking, FormationKeeping).
     */
    double lookahead{};
};

/** @brief The lidar every aircraft carries, and the safety sphere it sees around a teammate. */
struct LidarConfiguration final
{
    /** @brief Rays and range of the lidar. */
    shared::sensors3d::LidarSettings lidar{};
    /** @brief Radius of the sphere a teammate appears as to the lidar, in metres. */
    double mateEnvelope{};
};

/** @brief Scales that bring relative quantities of the observation to about [-1, 1]. */
struct ObservationScales final
{
    /** @brief Relative position of another aircraft or of an objective, in metres. */
    double relativePosition{};
    /** @brief Relative velocity of another aircraft, in metres per second. */
    double relativeVelocity{};
    /** @brief Offset to the patrol's racetrack, in metres. */
    double trackOffset{};
    /** @brief Offset to the wingman's place in the wedge, in metres. */
    double wedgeOffset{};
};

/** @brief The ground objective of a camp: where it stands (blue layout), what destroys it, what threatens it. */
struct ObjectiveSettings final
{
    /** @brief North of the blue objective, as a fraction of the arena's half extent (not positive). */
    double northFraction{};
    /** @brief East of the blue objective, as a fraction of the arena's half extent. */
    double eastFraction{};
    /** @brief Radius of the sphere a projectile must cross to hit it, in metres. */
    double hitRadius{};
    /** @brief Bullet hits that destroy it; one missile destroys it. */
    int hitPoints{};
    /** @brief Distance around it within which an enemy aircraft is a threat, in metres. */
    double threatRadius{};
};

/** @brief Place of a hostile zone (blue layout), as fractions of the arena's half extents. */
struct ZonePlace final
{
    /** @brief North of the zone's axis, as a fraction of the arena's half extent. */
    double northFraction{};
    /** @brief East of the zone's axis, as a fraction of the arena's half extent. */
    double eastFraction{};
};

/** @brief The hostile zones a stage can switch on: vertical cylinders that wear an aircraft down. */
struct HostileZoneSettings final
{
    /** @brief Radius of every zone, in metres. */
    double radius{};
    /** @brief Time inside a hostile zone that costs one hit point, in seconds. */
    double damageInterval{};
    /** @brief Places of the zones hostile to the Blues; a stage uses the first ones. */
    std::vector<ZonePlace> places;
};

/** @brief What every scripted pilot uses to stay in the arena, follow a track and hold a formation. */
struct ScriptedPilotSettings final
{
    /** @brief Time ahead at which it looks for a side wall, in seconds. */
    double lookahead{};
    /** @brief Distance to a wall under which it turns back, in metres. */
    double wallMargin{};
    /** @brief Distance to the floor or the ceiling under which it moves away, in metres. */
    double altitudeMargin{};
    /** @brief Climb angle it takes to move away from the floor or the ceiling, in radians. */
    double recoveryClimb{};
    /** @brief Distance ahead of its projection at which a leader aims on its racetrack, in metres. */
    double trackLead{};
    /** @brief Distance ahead of its wedge place at which a wingman aims, in metres. */
    double formationLead{};
    /** @brief Speed a wingman adds per metre it trails its place, in (m/s)/m. */
    double formationSpeedGain{};
    /** @brief Most speed it adds or removes for that, in m/s. */
    double formationSpeedRange{};
    /** @brief Time ahead at which it looks for the floor or the ceiling, in seconds. */
    double altitudeLookahead{};
    /** @brief Altitude of a striker's approach, in metres. */
    double strikeAltitude{};
    /** @brief Distance to the objective at which a striker dives, in metres. */
    double strikeDistance{};
    /** @brief Distance at which it breaks away, in metres. */
    double strikeBreak{};
    /** @brief Distance it flies away to before it comes back, in metres. */
    double strikeEgress{};
    /** @brief Sideways offset of a pincer's wingmen from the line to their target, in metres. */
    double pincerOffset{};
    /** @brief Distance to a teammate under which two pilots part, one climbing, one descending, in metres. */
    double mateSeparation{};
};

/** @brief config/arena.json: limits, timing, starts, controls and patrols common to every stage. */
struct ArenaSettings final
{
    /** @brief Physics and decision rates. */
    TimingSettings timing{};
    /** @brief Lowest allowed altitude, in metres. */
    double floor{};
    /** @brief Highest allowed altitude, in metres. */
    double ceiling{};
    /** @brief Start box and distances of the starts. */
    StartSettings start{};
    /** @brief Control filter and yaw authority. */
    ControlSettings control{};
    /** @brief Racetracks, laps and wedge. */
    PatrolSettings patrol{};
    /** @brief Lidar of every aircraft. */
    LidarConfiguration lidar{};
    /** @brief Observation scales. */
    ObservationScales observation{};
    /** @brief Settings shared by the scripted pilots. */
    ScriptedPilotSettings scriptedPilot{};
    /** @brief Ground objective of a camp. */
    ObjectiveSettings objective{};
    /** @brief Hostile zones a stage can switch on. */
    HostileZoneSettings hostileZones{};
    /** @brief Aircraft type (config/aircraft/\<name\>.json) of the learned team. */
    std::string blueAircraft;
    /** @brief Gun of the learned team (config/weapons/\<name\>.json); empty for none. */
    std::string blueWeapon;
    /** @brief Missile of the learned team (config/weapons/\<name\>.json); empty for none. */
    std::string blueMissile;
    /** @brief Two aircraft closer than this are both lost, in metres. */
    double collisionDistance{};
    /** @brief Predicted miss distance at which a round's quality (UnitStepEvents::shotQuality) is one half, in metres. */
    double nearMissRadius{};
    /** @brief Payload of the stage played when ppokit-run applies none (JSON text). */
    std::string defaultStage;
};

/**
 * @brief Reads config/arena.json of a project.
 * @throws ConfigError naming the file and the field.
 */
ArenaSettings LoadArenaSettings(std::filesystem::path const& project);

/** @brief The arena of a stage: a square of `sideMetres`, between the settings' floor and ceiling. */
shared::world3d::Arena MakeArena(ArenaSettings const& settings, double sideMetres) noexcept;

/** @brief The racetrack of patrol `patrol` of camp `side` in an arena. */
Racetrack MakeRacetrack(PatrolSettings const& settings, shared::world3d::Arena const& arena,
    shared::world3d::Side side, std::size_t patrol) noexcept;

/** @brief The racetracks of camp `side` in an arena, in patrol order: patrol p flies MakeRacetrack(p). */
std::array<Racetrack, MaximumPatrols> ConfiguredRacetracks(PatrolSettings const& settings,
    shared::world3d::Arena const& arena, shared::world3d::Side side) noexcept;

/**
 * @brief A racetrack of a patrol mission: on placement `placement` of the settings (its centre
 *        and its height), its first leg on `heading` (blue layout), legs of `straight` and turns
 *        of `turnRadius` metres. Its centre comes toward the arena's centre as far as it takes
 *        to fit as RequireLayoutFits asks; the drawn ranges fit at the centre.
 */
Racetrack PlacedRacetrack(PatrolSettings const& settings, shared::world3d::Arena const& arena,
    shared::world3d::Side side, std::size_t placement, double heading, double straight, double turnRadius) noexcept;

/**
 * @brief Checks that the patrols' racetracks and the hostile zones of a stage fit in an arena.
 * @param settings Settings of the arena.
 * @param arena Arena of the stage.
 * @details A racetrack fits when its turns, its corridor and as much again stay inside the
 * limits: an aircraft at the edge of the corridor is still a corridor away from the wall. The
 * largest racetrack drawn for a patrol mission must fit at the centre, whatever its heading.
 * @param hostileZones Number of hostile zones the stage switches on.
 * @param stage Name of what asks for this arena, for the error.
 * @throws ConfigError when a racetrack does not fit, or when a zone leaves the arena or covers
 *         an objective, a racetrack or a start box of either camp.
 */
void RequireLayoutFits(ArenaSettings const& settings, shared::world3d::Arena const& arena, std::size_t hostileZones,
    std::string const& stage);

/** @brief The ground objective of camp `side` in an arena, with all its hit points. */
shared::world3d::GroundObjective MakeObjective(ObjectiveSettings const& settings, shared::world3d::Arena const& arena,
    shared::world3d::Side side) noexcept;

/** @brief The hostile zone of place `place` in an arena, hostile to the Blues. */
shared::world3d::CylinderZone MakeHostileZone(HostileZoneSettings const& settings, shared::world3d::Arena const& arena,
    std::size_t place) noexcept;

/** @brief Everything a game needs that no step changes; shared between games. */
struct GameSettings final
{
    /** @brief config/arena.json. */
    ArenaSettings arena{};
    /** @brief What the learned team flies and fires. */
    Loadout blue{};
    /** @brief Scripted red types of the project, in name order. */
    std::vector<RedType> redTypes;
};

/**
 * @brief Reads the settings of a project: config/arena.json, the aircraft, the weapon and the
 *        missile it names, and every red type.
 * @throws ConfigError naming the file and the field.
 */
GameSettings LoadGameSettings(std::filesystem::path const& project);

/** @brief Index of the red type named `name` in the settings, or -1. */
int RedTypeIndex(GameSettings const& settings, std::string const& name) noexcept;

} // namespace ppo::examples::cloudbreak
