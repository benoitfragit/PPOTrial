// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Shared/Aircraft3D/src/aircraft3d.cpp
 * @brief JSBSim adapter: unit and frame conversions, start in flight, stepping, trim search.
 *
 * Conventions:
 * - lengths: JSBSim uses feet, this adapter metres (FeetToMetres = 0.3048);
 * - frames: JSBSim local frames are north-east-down, the world frame is north-east-up, so
 *   the third component changes sign in ToNed / FromNed;
 * - geodesy: the world frame is the local tangent plane at a fixed reference point of the
 *   WGS84 ellipsoid, at sea level; JSBSim locations are converted with
 *   FGLocation::LocationToLocal. JSBSim's own local frame is the north-east-down of the
 *   aircraft's position (FGPropagate: the Euler angles are those of Tl2b, GetVel() is
 *   Tb2l * uvw): the state gives both, the world for places, the local horizon for flight;
 * - controls: a positive JSBSim elevator command pitches the nose down and a positive
 *   rudder command swings it left, the opposite of FlightControls; the roll signs agree.
 *
 * Loading a model parses XML through code paths that JSBSim shares between executives
 * (static debug level, message handling): every load takes one process-wide lock, so that
 * aircraft may be created from several threads. Resets and steps touch their own executive
 * only and take no lock.
 */
#include "aircraft3d.hpp"
#include "files.hpp"

#include <FGFDMExec.h>
#include <initialization/FGInitialCondition.h>
#include <input_output/FGPropertyManager.h>
#include <models/FGFCS.h>
#include <models/FGPropagate.h>
#include <models/FGPropulsion.h>
#include <models/propulsion/FGEngine.h>
#include <models/propulsion/FGTank.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace ppo::shared::aircraft3d {
namespace {

constexpr double FeetToMetres = 0.3048; /**< Exact international foot. */
/** @brief One slug per cubic foot, in kilograms per cubic metre. */
constexpr double SlugsPerCubicFootToSi = 515.378818;
// WGS84 constants: geodesy, not tunable parameters.
constexpr double EarthSemiMajor = 6378137.0; /**< WGS84 equatorial radius, metres. */
constexpr double EarthSemiMinor = 6356752.314245179; /**< WGS84 polar radius, metres. */
/** @brief Reference point of the local tangent plane (any mid-latitude point at sea level). */
constexpr double ReferenceLatitudeDegrees = 45.0;
constexpr double ReferenceLongitudeDegrees = 2.0; /**< Longitude of the reference point, degrees. */
/** @brief JSBSim engine index meaning "every engine". */
constexpr int AllEngines = -1;
/** @brief Mixture and propeller levers of a turboprop in flight. */
constexpr double FullRich = 1.0;
constexpr double FullFine = 1.0; /**< Propeller lever fully forward. */
/** @brief Flight time that lets a started engine and its propeller reach their steady speed, in seconds. */
constexpr double PropulsionSettleSeconds = 4.0;

/** @brief Serializes JSBSim model loading across threads (see the file comment). */
std::mutex& ModelLoadLock()
{
    static std::mutex lock;
    return lock;
}

/** @brief Applies the WGS84 ellipsoid, in feet, to a JSBSim location. */
void SetWgs84Ellipse(JSBSim::FGLocation& location)
{
    location.SetEllipse(EarthSemiMajor / FeetToMetres, EarthSemiMinor / FeetToMetres);
}

/** @brief JSBSim location of the world frame's origin. */
JSBSim::FGLocation ReferenceLocation()
{
    JSBSim::FGLocation reference;
    SetWgs84Ellipse(reference);
    reference.SetPositionGeodetic(ReferenceLongitudeDegrees * math3d::DegreesToRadians,
        ReferenceLatitudeDegrees * math3d::DegreesToRadians, 0.0);
    return reference;
}

/** @brief Converts a world vector in metres to a JSBSim north-east-down vector in feet. */
JSBSim::FGColumnVector3 ToNed(Vec3 world)
{
    return {world.x / FeetToMetres, world.y / FeetToMetres, -world.z / FeetToMetres};
}

/** @brief Converts a JSBSim north-east-down vector in feet to a world vector in metres. */
Vec3 FromNed(JSBSim::FGColumnVector3 const& ned)
{
    return {ned(1) * FeetToMetres, ned(2) * FeetToMetres, -ned(3) * FeetToMetres};
}

/**
 * @brief Axes of an aircraft's local horizon in the world frame.
 * @param localToReference Rotation from the aircraft's north-east-down to the reference
 *        point's north-east-down (JSBSim: Tec2l of the reference times Tl2ec of the aircraft).
 *        Its columns are the aircraft's north, east and down; down negated is up.
 */
LocalAxes AxesOf(JSBSim::FGMatrix33 const& localToReference)
{
    LocalAxes axes;
    axes.north = {localToReference(1, 1), localToReference(2, 1), -localToReference(3, 1)};
    axes.east = {localToReference(1, 2), localToReference(2, 2), -localToReference(3, 2)};
    axes.up = {-localToReference(1, 3), -localToReference(2, 3), localToReference(3, 3)};
    return axes;
}

/** @brief JSBSim properties read at every step, in the order of PropertyNames. */
enum PropertyIndex : std::size_t
{
    Roll,
    Pitch,
    Heading,
    RollRate,
    PitchRate,
    YawRate,
    TrueAirspeed,
    AngleOfAttack,
    Sideslip,
    LoadFactor,
    ThrottlePosition,
    AirDensity,
    PropertyCount
};

/** @brief JSBSim property paths, in PropertyIndex order. */
constexpr std::array<char const*, PropertyCount> PropertyNames{"attitude/phi-rad", "attitude/theta-rad",
    "attitude/psi-rad", "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
    "velocities/vt-fps", "aero/alpha-rad", "aero/beta-rad", "accelerations/Nz", "fcs/throttle-pos-norm",
    "atmosphere/rho-slugs_ft3"};

/** @brief Whether every measured value of a state is finite. */
bool AllFinite(AircraftState const& state) noexcept
{
    std::array<double, 12> const scalars{state.attitude.roll, state.attitude.pitch, state.attitude.heading,
        state.rollRate, state.pitchRate, state.yawRate, state.airspeed, state.angleOfAttack, state.sideslip,
        state.loadFactor, state.throttle, state.airDensity};
    bool const scalarsFinite =
        std::all_of(scalars.begin(), scalars.end(), [](double value) { return std::isfinite(value); });
    return scalarsFinite && std::isfinite(state.altitude) && math3d::IsFinite(state.position)
        && math3d::IsFinite(state.velocity) && math3d::IsFinite(state.localVelocity)
        && math3d::IsFinite(state.localAxes.north) && math3d::IsFinite(state.localAxes.east)
        && math3d::IsFinite(state.localAxes.up);
}

/** @brief Rejects an empty model name, out-of-range variants and a non-positive time step. */
void RequireValidModel(AircraftModel const& model, double timeStep)
{
    if (model.jsbsimModel.empty())
    {
        throw std::invalid_argument("Aircraft3D: the aircraft names no JSBSim model");
    }
    if (!(model.throttleLimit > 0.0 && model.throttleLimit <= 1.0))
    {
        throw std::invalid_argument("Aircraft3D: throttle limit must be in (0, 1]");
    }
    if (!(model.fuelShare >= 0.0 && model.fuelShare <= 1.0))
    {
        throw std::invalid_argument("Aircraft3D: fuel share must be in [0, 1]");
    }
    if (!(std::isfinite(timeStep) && timeStep > 0.0))
    {
        throw std::invalid_argument("Aircraft3D: the time step must be positive");
    }
}

} // namespace

Vec3 ToLocal(LocalAxes const& axes, Vec3 world) noexcept
{
    return {math3d::Dot(world, axes.north), math3d::Dot(world, axes.east), math3d::Dot(world, axes.up)};
}

Vec3 ToWorld(LocalAxes const& axes, Vec3 local) noexcept
{
    return axes.north * local.x + axes.east * local.y + axes.up * local.z;
}

Vec3 WorldNose(AircraftState const& state) noexcept
{
    return ToWorld(state.localAxes, math3d::Rotation(state.attitude).Forward());
}

bool IsFinite(FlightControls const& controls) noexcept
{
    return std::isfinite(controls.pitch) && std::isfinite(controls.roll) && std::isfinite(controls.yaw)
        && std::isfinite(controls.throttle);
}

/** @brief JSBSim executive and property handles of one aircraft. */
struct Aircraft::Impl final
{
    AircraftModel model; /**< Aircraft type and variants. */
    double timeStep; /**< Integration step, seconds. */
    /** @brief Built in the constructor, under the model-loading lock. */
    std::unique_ptr<JSBSim::FGFDMExec> executive;
    /** @brief Origin of the world frame. */
    JSBSim::FGLocation reference;
    /** @brief Property handles, in PropertyIndex order. */
    std::array<SGPropertyNode*, PropertyCount> reads{};
    SGPropertyNode* gearCommand{}; /**< Gear lever property. */

    /** @brief Loads the model under the process-wide lock and resolves its properties. */
    Impl(AircraftModel const& aircraftModel, std::filesystem::path const& dataRoot, double step)
        : model(aircraftModel), timeStep(step), reference(ReferenceLocation())
    {
        std::lock_guard<std::mutex> const loading(ModelLoadLock());
        // The debug level is a static of JSBSim: zero before the first executive exists
        // silences its start-up banner as well as the messages of every load. Written once
        // for the process: running aircraft of other threads read it at every step.
        static std::once_flag silenced;
        std::call_once(silenced, [] { JSBSim::FGJSBBase::debug_lvl = 0; });
        executive = std::make_unique<JSBSim::FGFDMExec>();
        JSBSim::FGFDMExec& fdm = *executive;
        // Checked here so that the error names the file; JSBSim would only print to the console.
        std::filesystem::path const modelFile =
            dataRoot / "aircraft" / model.jsbsimModel / (model.jsbsimModel + ".xml");
        if (!std::filesystem::is_regular_file(modelFile))
        {
            throw std::runtime_error("Aircraft3D: no JSBSim model '" + model.jsbsimModel + "' at " + modelFile.string());
        }
        fdm.SetRootDir(SGPath(dataRoot.string()));
        fdm.SetAircraftPath(SGPath("aircraft"));
        fdm.SetEnginePath(SGPath("engine"));
        fdm.SetSystemsPath(SGPath("systems"));
        fdm.Setdt(timeStep);
        if (!fdm.LoadModel(model.jsbsimModel))
        {
            throw std::runtime_error("Aircraft3D: JSBSim cannot load the model '" + model.jsbsimModel + "' from "
                + dataRoot.string());
        }
        fdm.DisableOutput();
        BindProperties();
    }

    /** @brief Resolves every property handle once, so that a step reads them without lookups. */
    void BindProperties()
    {
        auto const manager = executive->GetPropertyManager();
        for (std::size_t index = 0; index < reads.size(); ++index)
        {
            reads[index] = manager->GetNode(PropertyNames[index], false);
            if (reads[index] == nullptr)
            {
                throw std::runtime_error(
                    "Aircraft3D: the model '" + model.jsbsimModel + "' has no property " + PropertyNames[index]);
            }
        }
        gearCommand = manager->GetNode("gear/gear-cmd-norm", false);
        if (gearCommand == nullptr)
        {
            throw std::runtime_error("Aircraft3D: the model '" + model.jsbsimModel + "' has no gear command");
        }
    }

    /** @brief Reads the SI state from JSBSim. */
    AircraftState Read() const
    {
        std::array<double, PropertyCount> value{};
        for (std::size_t index = 0; index < value.size(); ++index)
        {
            value[index] = reads[index]->getDoubleValue();
        }
        AircraftState state{};
        auto const propagate = executive->GetPropagate();
        state.position = FromNed(reference.LocationToLocal(propagate->GetLocation()));
        // Above sea level as JSBSim measures it, the altitude of its atmosphere and of the
        // start (SetAltitudeASLFtIC): along the radius, within centimetres of the normal.
        state.altitude = propagate->GetAltitudeASL() * FeetToMetres;
        // Local frame of the aircraft -> Earth-centred frame -> local frame of the reference point.
        JSBSim::FGMatrix33 const localToReference = reference.GetTec2l() * propagate->GetTl2ec();
        state.localAxes = AxesOf(localToReference);
        state.localVelocity = FromNed(propagate->GetVel());
        state.velocity = FromNed(localToReference * propagate->GetVel());
        state.attitude = {value[Roll], value[Pitch], math3d::WrapAngle(value[Heading])};
        state.rollRate = value[RollRate];
        state.pitchRate = value[PitchRate];
        state.yawRate = value[YawRate];
        state.airspeed = value[TrueAirspeed] * FeetToMetres;
        state.angleOfAttack = value[AngleOfAttack];
        state.sideslip = value[Sideslip];
        state.loadFactor = value[LoadFactor];
        state.throttle = value[ThrottlePosition];
        state.airDensity = value[AirDensity] * SlugsPerCubicFootToSi;
        state.finite = AllFinite(state);
        return state;
    }

    /**
     * @brief The place at world coordinates (x, y) whose altitude above sea level is z.
     * @details The local vertical leans from the world plane's by d / R, so a point lifted
     * along it drifts h d / R off the world's (x, y). The place is therefore sought along the
     * world plane's normal instead: its world height is corrected by the altitude still
     * missing until the correction falls below a micrometre. Each round multiplies the
     * error by about 1 - cos(d / R), 6e-5 at 70 km: three corrections there (385 m, 2 cm,
     * 1 micrometre), five at 500 km; MostRounds only bounds a loop that would not converge.
     */
    JSBSim::FGLocation StartLocation(Vec3 const& start) const
    {
        constexpr double Micrometre = 1e-6;
        constexpr int MostRounds = 16;
        double height = start.z;
        for (int round = 0;; ++round)
        {
            auto location = reference.LocalToLocation(ToNed({start.x, start.y, height}));
            SetWgs84Ellipse(location);
            double const missing = start.z - (location.GetRadius() - location.GetSeaLevelRadius()) * FeetToMetres;
            if (std::abs(missing) < Micrometre || round == MostRounds)
            {
                return location;
            }
            height += missing;
        }
    }

    /**
     * @brief Place, altitude, level course at the trim's speed, then the trimmed attitude.
     * @details The place is the one of the world plane's (x, y) at the start's altitude above
     *          sea level (StartLocation), as the trims are, wherever the start is; the course
     *          and the attitude are those of the local horizon there.
     */
    void SetInitialKinematics(StartCondition const& start, LevelFlightTrim const& trim)
    {
        auto const location = StartLocation(start.position);
        auto* const conditions = executive->GetIC().get();
        // Blank initial conditions first: JSBSim derives a wind from the difference between
        // the ground and air velocities, and what a previous reset left there would make a
        // start depend, in its last bits, on the episodes flown before.
        conditions->InitializeIC();
        conditions->SetGeodLatitudeDegIC(location.GetGeodLatitudeDeg());
        conditions->SetLongitudeDegIC(location.GetLongitude() / math3d::DegreesToRadians);
        conditions->SetTerrainElevationFtIC(0.0);
        conditions->SetAltitudeASLFtIC(start.position.z / FeetToMetres);
        // Explicit north-east-down components keep the velocity when the attitude is set
        // last; the speed setters would otherwise trade pitch against the flight path.
        double const speedFps = trim.airspeed / FeetToMetres;
        conditions->SetVNorthFpsIC(speedFps * std::cos(start.heading));
        conditions->SetVEastFpsIC(speedFps * std::sin(start.heading));
        conditions->SetVDownFpsIC(0.0);
        conditions->SetPhiRadIC(0.0);
        conditions->SetThetaRadIC(trim.pitch);
        conditions->SetPsiRadIC(start.heading);
        conditions->SetPRadpsIC(0.0);
        conditions->SetQRadpsIC(0.0);
        conditions->SetRRadpsIC(0.0);
    }

    /**
     * @brief Brings the propulsion to the steady state of the start condition.
     * @details An engine and a propeller that have just been started are not at the speed
     * the trimmed throttle holds: the first seconds of flight would see their thrust and
     * torque change, a kick in pitch and roll that no trim can cancel. The aircraft therefore
     * flies a few seconds with its trimmed controls, then takes its start condition again:
     * the second initialization restores position, velocity and attitude, and leaves the
     * propulsion as it has settled.
     * @return False when JSBSim fails to run.
     */
    bool SettlePropulsion()
    {
        auto const steps = static_cast<long>(PropulsionSettleSeconds / timeStep);
        for (long step = 0; step < steps; ++step)
        {
            if (!executive->Run())
            {
                return false;
            }
        }
        return executive->RunIC();
    }

    /** @brief Trimmed controls, clean configuration (gear and flaps retracted, at rest). */
    void SetInitialControls(LevelFlightTrim const& trim)
    {
        auto* const fcs = executive->GetFCS().get();
        fcs->SetDaCmd(std::clamp(trim.rollControl, -1.0, 1.0));
        fcs->SetDrCmd(0.0);
        fcs->SetDsCmd(0.0);
        fcs->SetDeCmd(-std::clamp(trim.pitchControl, -1.0, 1.0));
        fcs->SetPitchTrimCmd(0.0);
        fcs->SetThrottleCmd(AllEngines, std::clamp(trim.throttle, 0.0, model.throttleLimit));
        fcs->SetMixtureCmd(AllEngines, FullRich);
        fcs->SetPropAdvanceCmd(AllEngines, FullFine);
        fcs->SetDfCmd(0.0);
        fcs->SetDfPos(JSBSim::ofNorm, 0.0);
        fcs->SetLBrake(0.0);
        fcs->SetRBrake(0.0);
        fcs->SetCBrake(0.0);
        gearCommand->setDoubleValue(0.0);
        fcs->SetGearPos(0.0);
    }

    /** @brief Fills every tank to the model's fuel share and starts the engines. */
    void PreparePropulsion()
    {
        auto const propulsion = executive->GetPropulsion();
        for (unsigned int tank = 0; tank < propulsion->GetNumTanks(); ++tank)
        {
            auto const fuelTank = propulsion->GetTank(tank);
            fuelTank->SetContents(fuelTank->GetCapacity() * model.fuelShare);
        }
        // FGPropulsion::InitRunning also solves steady propulsion with long internal steps.
        // Start each engine directly and let the normal physics integrate the transient.
        for (unsigned int engine = 0; engine < propulsion->GetNumEngines(); ++engine)
        {
            propulsion->GetEngine(engine)->InitRunning();
        }
    }
};

Aircraft::Aircraft(AircraftModel const& model, std::filesystem::path const& dataRoot, double timeStep)
{
    RequireValidModel(model, timeStep);
    impl_ = std::make_unique<Impl>(model, dataRoot.is_absolute() ? dataRoot : files::FindAbove(dataRoot), timeStep);
}

Aircraft::~Aircraft() = default;

AircraftState Aircraft::Reset(StartCondition const& start, LevelFlightTrim const& trim)
{
    std::array<double, 6> const scalars{start.heading, trim.airspeed, trim.pitch, trim.pitchControl, trim.throttle,
        trim.rollControl};
    bool const scalarsFinite =
        std::all_of(scalars.begin(), scalars.end(), [](double value) { return std::isfinite(value); });
    if (!scalarsFinite || !math3d::IsFinite(start.position) || trim.airspeed <= 0.0)
    {
        throw std::invalid_argument("Aircraft3D: invalid start condition or trim");
    }
    Impl& impl = *impl_;
    // Two passes. JSBSim's reset keeps the centre of gravity of the last frame flown, with the
    // fuel that was left then, and the first initialization reads the pilot's accelerations
    // from it before the mass balance runs. A model whose flight controls close a loop on
    // those accelerations would start each episode, in its last bits, from the fuel of the
    // previous one. The first pass brings the mass balance back to the model's initial
    // tanks; the second starts from a state that no longer depends on the flights before.
    // Two rounds of the whole start. An engine settled near full military power (the trim
    // throttle of a fast aircraft) keeps, after one settling, the last bits of the spool of
    // the episode before; a second round starts it from a state that no longer depends on it.
    for (int round = 0; round < 2; ++round)
    {
        bool initialized = true;
        for (int pass = 0; pass < 2; ++pass)
        {
            impl.executive->ResetToInitialConditions(JSBSim::FGFDMExec::DONT_EXECUTE_RUN_IC);
            impl.SetInitialKinematics(start, trim);
            impl.SetInitialControls(trim);
            initialized = impl.executive->RunIC() && initialized;
        }
        if (!initialized)
        {
            throw std::runtime_error("Aircraft3D: JSBSim cannot initialize the start condition");
        }
        impl.PreparePropulsion();
        if (!impl.SettlePropulsion())
        {
            throw std::runtime_error("Aircraft3D: JSBSim cannot settle the propulsion of the start condition");
        }
    }
    AircraftState const state = impl.Read();
    if (!state.finite)
    {
        throw std::runtime_error("Aircraft3D: non-finite state after a reset");
    }
    return state;
}

AircraftState Aircraft::Advance(FlightControls const& controls)
{
    if (!IsFinite(controls))
    {
        throw std::invalid_argument("Aircraft3D: non-finite flight control");
    }
    Impl& impl = *impl_;
    auto* const fcs = impl.executive->GetFCS().get();
    // JSBSim signs: positive elevator pitches the nose down, positive rudder swings it left.
    fcs->SetDeCmd(-std::clamp(controls.pitch, -1.0, 1.0));
    fcs->SetDaCmd(std::clamp(controls.roll, -1.0, 1.0));
    fcs->SetDrCmd(-std::clamp(controls.yaw, -1.0, 1.0));
    fcs->SetThrottleCmd(AllEngines, std::clamp(controls.throttle, 0.0, impl.model.throttleLimit));
    bool const advanced = impl.executive->Run();
    AircraftState state = impl.Read();
    state.finite = state.finite && advanced;
    return state;
}

AircraftModel const& Aircraft::Model() const noexcept
{
    return impl_->model;
}

double Aircraft::TimeStep() const noexcept
{
    return impl_->timeStep;
}

namespace {

/** @brief Simulated time before averaging, in seconds (several phugoid periods). */
constexpr double SettleSeconds = 150.0;
/** @brief Averaging window after settling, in seconds. */
constexpr double AverageSeconds = 40.0;
/** @brief Throttle per m/s of airspeed error, and per metre of its integral. */
constexpr double SpeedGain = 0.05;
constexpr double SpeedIntegralGain = 0.01; /**< Integral throttle gain. */
/** @brief Climb rate asked per metre of height error, in 1/s, and its bound in m/s. */
constexpr double HeightGain = 0.2;
constexpr double LargestClimbRate = 5.0; /**< Bound of the climb rate asked, m/s. */
/** @brief Pitch control per m/s of climb-rate error, per integrated m, and per rad/s of pitch rate. */
constexpr double ClimbGain = 0.03;
constexpr double ClimbIntegralGain = 0.01; /**< Integral pitch gain. */
constexpr double PitchRateGain = 0.5; /**< Pitch damping gain. */
/** @brief Roll control per radian of bank and per rad/s of roll rate. */
constexpr double BankGain = 1.0;
constexpr double RollRateGain = 0.3; /**< Roll damping gain. */
/** @brief Largest mean errors and control spread of a converged trim. */
constexpr double SpeedTolerance = 0.3;
constexpr double HeightTolerance = 3.0; /**< Largest mean height error, metres. */
constexpr double ControlSpreadTolerance = 0.03; /**< Largest standard deviation of a settled control. */

/** @brief Running mean and spread of a settled quantity. */
struct Average final
{
    double sum{}; /**< Sum of the values. */
    double squares{}; /**< Sum of their squares. */
    double samples{}; /**< Number of values. */

    /** @brief Adds one value. */
    void Add(double value) noexcept
    {
        sum += value;
        squares += value * value;
        samples += 1.0;
    }

    /** @brief Mean of the values added. */
    double Mean() const noexcept { return sum / samples; }

    /** @brief Population standard deviation of the values added. */
    double Spread() const noexcept { return std::sqrt(std::max(0.0, squares / samples - Mean() * Mean())); }
};

} // namespace

TrimSearch FlyLevelTrim(Aircraft& aircraft, double airspeed, double height)
{
    // A first guess only has to keep the aircraft flying while the loops settle.
    LevelFlightTrim const guess{airspeed, 0.0, 0.0, 0.5};
    AircraftState state = aircraft.Reset({{0.0, 0.0, height}, 0.0}, guess);
    double const step = aircraft.TimeStep();
    auto const settleSteps = static_cast<long>(SettleSeconds / step);
    auto const totalSteps = static_cast<long>((SettleSeconds + AverageSeconds) / step);
    double speedIntegral = 0.0;
    double climbIntegral = 0.0;
    Average rollControl;
    Average pitchControl;
    Average throttle;
    Average pitch;
    Average speedError;
    Average heightError;
    for (long index = 0; index < totalSteps && state.finite; ++index)
    {
        double const speed = state.airspeed - airspeed;
        // Outer loop: an altitude error asks for a bounded climb rate; inner loop: the pitch
        // control holds that climb rate, damped by the pitch rate. Both in the local horizon:
        // the search drifts tens of kilometres from where it starts.
        double const climbTarget = std::clamp(HeightGain * (height - state.altitude), -LargestClimbRate,
            LargestClimbRate);
        double const climbError = climbTarget - state.localVelocity.z;
        double const pitchCommand = ClimbGain * climbError + ClimbIntegralGain * climbIntegral
            - PitchRateGain * state.pitchRate;
        double const throttleCommand = guess.throttle - SpeedGain * speed - SpeedIntegralGain * speedIntegral;
        FlightControls controls{};
        controls.pitch = std::clamp(pitchCommand, -1.0, 1.0);
        controls.throttle = std::clamp(throttleCommand, 0.0, 1.0);
        // Wings level: the propeller torque would otherwise roll the aircraft into a spiral.
        // Once settled, the roll control of this loop is the one that balances that torque.
        controls.roll = std::clamp(-BankGain * state.attitude.roll - RollRateGain * state.rollRate, -1.0, 1.0);
        // Anti-windup: an integral only grows while its command is free.
        if (controls.pitch == pitchCommand)
        {
            climbIntegral += climbError * step;
        }
        if (controls.throttle == throttleCommand)
        {
            speedIntegral += speed * step;
        }
        if (index >= settleSteps)
        {
            pitchControl.Add(controls.pitch);
            rollControl.Add(controls.roll);
            throttle.Add(controls.throttle);
            pitch.Add(state.attitude.pitch);
            speedError.Add(speed);
            heightError.Add(state.altitude - height);
        }
        state = aircraft.Advance(controls);
    }
    TrimSearch search{};
    if (!state.finite || pitchControl.samples == 0.0)
    {
        return search;
    }
    search.trim = {airspeed, pitch.Mean(), pitchControl.Mean(), throttle.Mean(), rollControl.Mean()};
    search.converged = std::abs(speedError.Mean()) <= SpeedTolerance
        && std::abs(heightError.Mean()) <= HeightTolerance && pitchControl.Spread() <= ControlSpreadTolerance
        && throttle.Spread() <= ControlSpreadTolerance && rollControl.Spread() <= ControlSpreadTolerance;
    return search;
}

} // namespace ppo::shared::aircraft3d
