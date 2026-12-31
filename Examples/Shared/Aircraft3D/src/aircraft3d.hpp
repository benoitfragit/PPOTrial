// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Aircraft3D/src/aircraft3d.hpp
 * @brief One aircraft flown by a native JSBSim model, in the world frame of Math3D.
 * @details This is the only place that talks to JSBSim: it converts between the SI world
 * frame (north, east, up, metres, origin on the ground at the centre of the arena) and
 * JSBSim (feet, north-east-down, geodetic locations), applies the pilot's controls and reads
 * the state back.
 *
 * Frames. The world frame is the plane tangent to the WGS84 ellipsoid at one fixed point:
 * every aircraft, every place of a game and every distance between them are expressed in it.
 * Each aircraft also has its own local horizon, north, east and up where it is: JSBSim
 * measures the attitude (roll, pitch, true heading) against it, and the flight quantities a
 * pilot holds are read in it, its velocity and its altitude above sea level. The two
 * agree at the tangent point and part with the distance d from it: the local vertical tilts
 * by d / R (0.45 degree at 50 km) and the ground falls d^2 / 2R below the plane (196 m).
 *
 * Pilot conventions of FlightControls, whatever the signs of the JSBSim model:
 * pitch +1 pulls the nose up, roll +1 rolls right wing down, yaw +1 swings the nose right,
 * throttle 0 is idle and 1 is full power.
 *
 * An Aircraft starts in flight (gear and flaps retracted); there is no ground handling.
 * Each object owns its JSBSim executive: objects share nothing that a reset or a step
 * changes. Model files are loaded under a process-wide lock (see aircraft3d.cpp).
 *
 * Not here: no rule of a game, no weapon, no policy, no reward.
 */
#pragma once

#include "math3d.hpp"

#include <filesystem>
#include <memory>
#include <string>

namespace ppo::shared::aircraft3d {

using math3d::Attitude;
using math3d::Vec3;

/** @brief Pilot controls of one step (see the file comment for the signs). */
struct FlightControls final
{
    double pitch{}; /**< Nose up positive, in [-1, 1]. */
    double roll{}; /**< Right wing down positive, in [-1, 1]. */
    double yaw{}; /**< Nose right positive, in [-1, 1]. */
    double throttle{}; /**< Throttle lever, 0 idle to 1 full power. */
};

/** @brief Whether every control is finite. */
bool IsFinite(FlightControls const& controls) noexcept;

/**
 * @brief The axes of an aircraft's local horizon (north, east and up where it is), as
 *        directions of the world frame. They are orthonormal and north x east = up.
 */
struct LocalAxes final
{
    Vec3 north{1.0, 0.0, 0.0}; /**< Local north, world frame unit vector. */
    Vec3 east{0.0, 1.0, 0.0}; /**< Local east, world frame unit vector. */
    Vec3 up{0.0, 0.0, 1.0}; /**< Local up, world frame unit vector. */
};

/** @brief A vector of the world frame expressed in local axes (north, east, up). */
Vec3 ToLocal(LocalAxes const& axes, Vec3 world) noexcept;

/** @brief A local vector (north, east, up of the aircraft) in the world frame: the inverse of ToLocal. */
Vec3 ToWorld(LocalAxes const& axes, Vec3 local) noexcept;

/** @brief Measured state of an aircraft, SI units and radians. */
struct AircraftState final
{
    /** @brief Position of the centre of gravity, world frame, in metres. */
    Vec3 position{};
    /** @brief Inertial velocity, world frame, in metres per second. */
    Vec3 velocity{};
    /** @brief Height of the centre of gravity above sea level (the WGS84 ellipsoid, the flat
     *         ground of the games), in metres: position.z only at the tangent point. */
    double altitude{};
    /** @brief The same inertial velocity in the aircraft's local horizon (north, east, up), in
     *         metres per second: ToLocal(localAxes, velocity). */
    Vec3 localVelocity{};
    /** @brief Axes of that local horizon in the world frame. */
    LocalAxes localAxes{};
    /** @brief Roll, pitch and true heading, against the local horizon (JSBSim's Euler angles). */
    Attitude attitude{};
    /** @brief Body rates p (roll), q (pitch), r (yaw), in radians per second. */
    double rollRate{};
    double pitchRate{}; /**< Body pitch rate q, rad/s. */
    double yawRate{}; /**< Body yaw rate r, rad/s. */
    /** @brief True airspeed, in metres per second. */
    double airspeed{};
    /** @brief Angle of attack and sideslip, in radians. */
    double angleOfAttack{};
    double sideslip{}; /**< Sideslip angle, radians. */
    /** @brief Normal load factor, in g: 1 in level flight, positive when pulling. */
    double loadFactor{};
    /** @brief Engine lever actually applied, in [0, 1]. */
    double throttle{};
    /** @brief Density of the air around the aircraft, in kilograms per cubic metre. */
    double airDensity{};
    /** @brief False when JSBSim failed to advance or a value is not finite. */
    bool finite{};
};

/**
 * @brief The direction the nose points to, in the world frame. The attitude is read in the
 *        local horizon: the nose is turned from local axes to the world's, where the lines to
 *        other aircraft and the velocities of the game are.
 */
Vec3 WorldNose(AircraftState const& state) noexcept;

/** @brief What distinguishes two aircraft types flown by this adapter. */
struct AircraftModel final
{
    /** @brief Name of the JSBSim model: the folder and file under `<data root>`/aircraft. */
    std::string jsbsimModel;
    /** @brief Largest engine lever the aircraft accepts, in (0, 1]: a power variant. */
    double throttleLimit = 1.0;
    /** @brief Share of the fuel capacity on board at a reset, in [0, 1]: a mass variant. */
    double fuelShare = 1.0;
};

/** @brief Steady level flight a reset starts from. */
struct LevelFlightTrim final
{
    /** @brief True airspeed of the condition, in metres per second. */
    double airspeed{};
    /** @brief Pitch attitude that holds level flight at this speed, in radians. */
    double pitch{};
    /** @brief Pitch control and throttle that hold the condition. */
    double pitchControl{};
    double throttle{}; /**< Throttle lever, [0, 1]. */
    /** @brief Roll control that holds the wings level against the propeller's torque. */
    double rollControl{};
};

/** @brief Place and course of a start in flight. */
struct StartCondition final
{
    /** @brief North and east in the world frame, and the altitude above sea level as third
     *         component, in metres: a place on the map and a height. */
    Vec3 position{};
    /** @brief True heading, which is also the course: the start has no sideslip. */
    double heading{};
};

/** @brief Owns the JSBSim executive of one aircraft. */
class Aircraft final
{
public:
    /**
     * @param model Aircraft type and its variants.
     * @param dataRoot Directory holding aircraft/, engine/ and systems/ of the pinned JSBSim data. A
     *        relative one is looked for beside the library that holds this code, then above it.
     * @param timeStep JSBSim integration step, in seconds.
     * @throws std::invalid_argument for an invalid model or time step.
     * @throws std::runtime_error when the model or a required property cannot be loaded.
     */
    Aircraft(AircraftModel const& model, std::filesystem::path const& dataRoot, double timeStep);
    ~Aircraft();
    Aircraft(Aircraft const&) = delete;
    Aircraft& operator=(Aircraft const&) = delete;

    /**
     * @brief Restarts in steady level flight: wings level, the trim's speed, pitch, pitch
     *        control and throttle, engine running, gear and flaps retracted.
     * @return The state measured by JSBSim after the initialization.
     * @throws std::invalid_argument for a non-finite start or trim.
     * @throws std::runtime_error when JSBSim cannot initialize the condition.
     */
    AircraftState Reset(StartCondition const& start, LevelFlightTrim const& trim);

    /**
     * @brief Applies the controls and integrates one time step.
     * @param controls Finite controls; they are clamped to their ranges and the throttle to
     *        the model's limit.
     * @return The measured state; `finite` is false when JSBSim failed to advance.
     * @throws std::invalid_argument for a non-finite control.
     */
    AircraftState Advance(FlightControls const& controls);

    /** @brief Model and variants given at construction. */
    AircraftModel const& Model() const noexcept;
    /** @brief JSBSim integration step, in seconds. */
    double TimeStep() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_; /**< JSBSim state, hidden so that only the .cpp includes JSBSim. */
};

/** @brief Result of FlyLevelTrim. */
struct TrimSearch final
{
    LevelFlightTrim trim{}; /**< Best estimate, meaningful when converged. */
    /** @brief True when speed, height and controls settled within the tolerances. */
    bool converged{};
};

/**
 * @brief Finds the level-flight trim of an aircraft by flying it in closed loop.
 * @details JSBSim's own trim routine cannot trim a turboprop; simple loops hold the speed
 * with the throttle, the height with the pitch control and the wings level with the roll
 * control, then the settled controls are averaged. The values go to the aircraft's
 * configuration; a game never searches a trim at run time.
 * @param aircraft Aircraft to fly; its state is left at the end of the search.
 * @param airspeed True airspeed to hold, in metres per second.
 * @param height Altitude to hold, in metres.
 */
TrimSearch FlyLevelTrim(Aircraft& aircraft, double airspeed, double height);

} // namespace ppo::shared::aircraft3d
