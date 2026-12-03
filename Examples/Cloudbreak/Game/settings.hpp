/**
 * @file Examples/Cloudbreak/Game/settings.hpp
 * @brief Validated settings of a Cloudbreak game, read from the project's JSON files.
 * @details Aircraft types (aircraft/<name>.json) and the arena (config/arena.json) are data:
 * a new aircraft is a new file. Every loader validates its file and throws a ConfigError
 * naming the file and the faulty field (config_reader.hpp). Units are SI and radians once
 * loaded; the files say their units in the field names (_m, _s, _deg, _mps).
 */
#pragma once

#include "aircraft3d.hpp"
#include "capacities.hpp"
#include "lidar3d.hpp"
#include "obsnorm.hpp"
#include "racetrack.hpp"
#include "world3d.hpp"

#include <array>
#include <filesystem>
#include <string>

namespace ppo::examples::cloudbreak {

/** @brief Normalization domains of an aircraft's flight quantities (the flight envelope). */
struct FlightDomains final
{
    shared::obsnorm::Domain airspeed{};
    shared::obsnorm::Domain altitude{};
    shared::obsnorm::Domain angleOfAttack{};
    shared::obsnorm::Domain sideslip{};
    shared::obsnorm::Domain loadFactor{};
    shared::obsnorm::Domain rollRate{};
    shared::obsnorm::Domain pitchRate{};
    shared::obsnorm::Domain yawRate{};
    shared::obsnorm::Domain throttle{};
};

/** @brief One aircraft type: its JSBSim model and variants, its trim, its envelope, its hull. */
struct AircraftType final
{
    std::string name;
    shared::aircraft3d::AircraftModel model;
    /** @brief Level flight a start and the zero action hold. */
    shared::aircraft3d::LevelFlightTrim trim{};
    FlightDomains domains{};
    /** @brief Radius of the sphere a projectile must cross to hit, in metres. */
    double hitRadius{};
    int hitPoints{};
};

/**
 * @brief Reads aircraft/<name>.json of a project.
 * @throws ConfigError naming the file and the field.
 */
AircraftType LoadAircraftType(std::filesystem::path const& project, std::string const& name);

/** @brief Fixed time steps: JSBSim integrates `substeps` times per decision. */
struct TimingSettings final
{
    /** @brief JSBSim integration step, in seconds. */
    double physicsStep{};
    int substeps{};

    /** @brief Time between two decisions of the pilots, in seconds. */
    double DecisionStep() const noexcept { return physicsStep * substeps; }
};

/** @brief Where and how a camp's aircraft start, in the blue layout (red: its half turn). */
struct StartSettings final
{
    /** @brief Start box, as fractions of the arena's half extents. */
    shared::obsnorm::Domain northFraction{};
    shared::obsnorm::Domain eastFraction{};
    /** @brief Start heights, in metres. */
    shared::obsnorm::Domain altitude{};
    /** @brief Half width of the heading draw around north (blue layout), in radians. */
    double headingSpread{};
    /** @brief Smallest distance between two starts, in metres. */
    double minimumSeparation{};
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
    /** @brief Centre of the track, as fractions of the arena's half extents. */
    double northFraction{};
    double eastFraction{};
    /** @brief True heading of the first leg, in radians, and height of the track, in metres. */
    double heading{};
    double altitude{};
};

/** @brief Patrols: one racetrack each, a wedge behind the leader, a mode the leader chooses. */
struct PatrolSettings final
{
    /** @brief Length of each straight leg and radius of each turn, in metres. */
    double straight{};
    double turnRadius{};
    LapRules lap{};
    /** @brief Laps each living leader must validate for a patrol mission to succeed. */
    int lapsRequired{};
    /** @brief Racetrack of each patrol of a team, in patrol order. */
    std::array<TrackPlacement, MaximumPatrols> tracks{};
    /** @brief Place of a wingman behind and beside its leader, in metres. */
    double wedgeBack{};
    double wedgeSide{};
    /** @brief Time a patrol stays in a mode before its leader may change it, in seconds. */
    double engageHysteresis{};
};

/** @brief The lidar every aircraft carries, and the safety sphere it sees around a teammate. */
struct LidarConfiguration final
{
    shared::sensors3d::LidarSettings lidar{};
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

/** @brief config/arena.json: limits, timing, starts, controls and patrols common to every stage. */
struct ArenaSettings final
{
    TimingSettings timing{};
    /** @brief Lowest and highest allowed heights, in metres. */
    double floor{};
    double ceiling{};
    StartSettings start{};
    ControlSettings control{};
    PatrolSettings patrol{};
    LidarConfiguration lidar{};
    ObservationScales observation{};
    /** @brief Aircraft type (aircraft/<name>.json) of the learned team. */
    std::string blueAircraft;
    /** @brief Two aircraft closer than this are both lost, in metres. */
    double collisionDistance{};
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

/**
 * @brief Checks that the patrols' racetracks and the start box fit in an arena.
 * @param stage Name of what asks for this arena, for the error.
 * @throws ConfigError when a racetrack's corridor or the start box crosses a limit.
 */
void RequireLayoutFits(ArenaSettings const& settings, shared::world3d::Arena const& arena, std::string const& stage);

} // namespace ppo::examples::cloudbreak
