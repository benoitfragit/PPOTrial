/**
 * @file Examples/Shared/Aircraft3D/tests/aircraft3d_tests.cpp
 * @brief Regressions of the JSBSim adapter on the real T-6 and PC-7 models: world frame and
 *        units of a start, signs of the pilot controls, steady flight on a trim, determinism
 *        of a reset, the power and mass variants, and rejected inputs.
 *
 * The trims below were found with FlyLevelTrim (true airspeed, 1500 m); the closed-loop
 * search is itself checked against them.
 */
#include "aircraft3d.hpp"

#include "check.hpp"

#include <cmath>
#include <limits>

namespace {

using namespace ppo::shared::aircraft3d;
using ppo::shared::math3d::Pi;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::Rejects;
using ppo::shared::testing::RejectsNaming;

constexpr double TimeStep = 1.0 / 120.0;
constexpr int StepsPerSecond = 120;
constexpr double TestHeight = 1500.0;
/** @brief Level flight of the T-6 at 100 m/s and of the PC-7 at 80 m/s, at 1500 m. */
constexpr LevelFlightTrim T6Trim{100.0, 0.0128, -0.0353, 0.5763};
constexpr LevelFlightTrim Pc7Trim{80.0, -0.0009, 0.0101, 0.7480};

char const* DataRoot()
{
    return PPO_SHARED_JSBSIM_DATA_ROOT;
}

FlightControls TrimControls(LevelFlightTrim const& trim)
{
    return {trim.pitchControl, 0.0, 0.0, trim.throttle};
}

/** @brief Flies `seconds` with constant controls and returns the last state. */
AircraftState Fly(Aircraft& aircraft, FlightControls const& controls, double seconds)
{
    AircraftState state{};
    auto const steps = static_cast<int>(seconds * StepsPerSecond);
    for (int step = 0; step < steps; ++step)
    {
        state = aircraft.Advance(controls);
    }
    return state;
}

/** @brief A start heading east moves east, level, at the trim's speed, in SI units. */
void StartFrameAndUnits()
{
    Aircraft aircraft({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    Vec3 const start{1200.0, -800.0, TestHeight};
    AircraftState const initial = aircraft.Reset({start, Pi / 2.0}, T6Trim);
    Check(initial.finite, "the reset state is finite");
    Check(Near(initial.position.x, start.x, 0.05) && Near(initial.position.y, start.y, 0.05)
            && Near(initial.position.z, start.z, 0.05),
        "the reset position is the requested one, in metres");
    Check(Near(initial.attitude.heading, Pi / 2.0, 1e-6) && Near(initial.attitude.roll, 0.0, 1e-9),
        "the reset heading is east, wings level");
    Check(Near(initial.airspeed, T6Trim.airspeed, 0.01), "the reset true airspeed is the trim's");
    Check(Near(initial.velocity.y, T6Trim.airspeed, 0.05) && Near(initial.velocity.x, 0.0, 0.05)
            && Near(initial.velocity.z, 0.0, 0.05),
        "the reset velocity points east, level");
    Check(initial.airDensity > 1.0 && initial.airDensity < 1.1, "the air density at 1500 m is about 1.06 kg/m3");
    Check(Near(initial.loadFactor, 1.0, 0.1), "level flight is about 1 g, positive up");
    AircraftState const later = Fly(aircraft, TrimControls(T6Trim), 2.0);
    Check(later.position.y > start.y + 190.0 && later.position.y < start.y + 210.0,
        "two seconds at 100 m/s move the aircraft 200 m east");
    Check(Near(later.position.x, start.x, 5.0), "an eastward flight keeps its north coordinate");
}

/** @brief On its trim the T-6 holds speed and height without any feedback. */
void TrimHoldsLevelFlight()
{
    Aircraft aircraft({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    aircraft.Reset({{0.0, 0.0, TestHeight}, 0.3}, T6Trim);
    AircraftState const state = Fly(aircraft, TrimControls(T6Trim), 20.0);
    Check(state.finite, "the flight stays finite");
    Check(Near(state.position.z, TestHeight, 30.0), "the trimmed T-6 holds its height within 30 m over 20 s");
    Check(Near(state.airspeed, T6Trim.airspeed, 2.0), "the trimmed T-6 holds its speed within 2 m/s over 20 s");
    Check(std::abs(state.attitude.roll) < 0.05, "the trimmed T-6 keeps its wings level");
}

/** @brief Pitch +, roll + and yaw + raise the nose, roll right and swing the nose right. */
void ControlSigns(char const* model, LevelFlightTrim const& trim)
{
    constexpr double Deflection = 0.3;
    constexpr double Seconds = 0.5;
    Aircraft aircraft({model, 1.0, 1.0}, DataRoot(), TimeStep);
    StartCondition const start{{0.0, 0.0, TestHeight}, 0.0};
    FlightControls controls = TrimControls(trim);

    aircraft.Reset(start, trim);
    controls.pitch = trim.pitchControl + Deflection;
    AircraftState state = Fly(aircraft, controls, Seconds);
    Check(state.pitchRate > 0.05 && state.attitude.pitch > trim.pitch + 0.02 && state.loadFactor > 1.2,
        std::string(model) + ": a positive pitch control raises the nose and pulls g");

    aircraft.Reset(start, trim);
    controls = TrimControls(trim);
    controls.roll = Deflection;
    state = Fly(aircraft, controls, Seconds);
    Check(state.rollRate > 0.05 && state.attitude.roll > 0.02,
        std::string(model) + ": a positive roll control rolls right wing down");

    aircraft.Reset(start, trim);
    controls = TrimControls(trim);
    controls.yaw = Deflection;
    state = Fly(aircraft, controls, Seconds);
    Check(state.yawRate > 0.02 && state.attitude.heading > 0.005,
        std::string(model) + ": a positive yaw control swings the nose right");
}

/** @brief The same reset and controls give the same states, bit for bit, on one object or two. */
void ResetIsDeterministic()
{
    Aircraft first({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    Aircraft second({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    StartCondition const start{{300.0, -200.0, 1800.0}, 2.0};
    FlightControls const controls{0.2, -0.4, 0.1, 0.9};
    first.Reset(start, T6Trim);
    AircraftState const reference = Fly(first, controls, 3.0);
    second.Reset(start, T6Trim);
    AircraftState const other = Fly(second, controls, 3.0);
    // The first object flies something else, then the same episode again.
    Fly(first, {-0.5, 0.8, -0.3, 0.1}, 2.0);
    first.Reset(start, T6Trim);
    AircraftState const again = Fly(first, controls, 3.0);
    auto const same = [&reference](AircraftState const& state) {
        return state.position.x == reference.position.x && state.position.y == reference.position.y
            && state.position.z == reference.position.z && state.attitude.roll == reference.attitude.roll
            && state.attitude.pitch == reference.attitude.pitch && state.airspeed == reference.airspeed
            && state.throttle == reference.throttle;
    };
    Check(same(other), "two aircraft objects fly the same episode bit for bit");
    Check(same(again), "an aircraft flies the same episode again after a reset, bit for bit");
}

/** @brief A lower throttle limit caps the power; less fuel makes a lighter aircraft. */
void Variants()
{
    constexpr double Seconds = 40.0;
    FlightControls fullPower = TrimControls(T6Trim);
    fullPower.throttle = 1.0;
    StartCondition const start{{0.0, 0.0, TestHeight}, 0.0};

    Aircraft standard({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    standard.Reset(start, T6Trim);
    AircraftState const standardState = Fly(standard, fullPower, Seconds);

    Aircraft limited({"t6texan2", 0.7, 1.0}, DataRoot(), TimeStep);
    limited.Reset(start, T6Trim);
    AircraftState const limitedState = Fly(limited, fullPower, Seconds);
    Check(limitedState.throttle <= 0.7 + 1e-9, "the engine lever never exceeds the model's limit");
    // Same controls, less power: less total energy (height and speed together).
    auto const energyHeight = [](AircraftState const& state) {
        return state.position.z + state.airspeed * state.airspeed / (2.0 * ppo::shared::math3d::StandardGravity);
    };
    Check(energyHeight(limitedState) < energyHeight(standardState) - 50.0,
        "a throttle limit gives less energy than full power");

    Aircraft light({"t6texan2", 1.0, 0.2}, DataRoot(), TimeStep);
    light.Reset(start, T6Trim);
    AircraftState const lightState = Fly(light, TrimControls(T6Trim), 10.0);
    standard.Reset(start, T6Trim);
    AircraftState const heavyState = Fly(standard, TrimControls(T6Trim), 10.0);
    Check(lightState.position.z > heavyState.position.z + 5.0,
        "with the same controls a lighter aircraft climbs relative to a full one");
}

/** @brief The closed-loop search finds the trims this file uses. */
void TrimSearchAgrees()
{
    Aircraft t6({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    TrimSearch const search = FlyLevelTrim(t6, T6Trim.airspeed, TestHeight);
    Check(search.converged, "the T-6 trim search converges at 100 m/s");
    Check(Near(search.trim.pitch, T6Trim.pitch, 0.003) && Near(search.trim.pitchControl, T6Trim.pitchControl, 0.01)
            && Near(search.trim.throttle, T6Trim.throttle, 0.01),
        "the T-6 trim search agrees with the recorded trim");
    Aircraft pc7({"pc7", 1.0, 1.0}, DataRoot(), TimeStep);
    Check(FlyLevelTrim(pc7, Pc7Trim.airspeed, TestHeight).converged, "the PC-7 trim search converges at 80 m/s");
    Check(!FlyLevelTrim(pc7, 130.0, TestHeight).converged,
        "a speed beyond the PC-7's power does not pass for a trim");
}

/** @brief Invalid models, time steps, starts and controls are refused with a reason. */
void RejectedInputs()
{
    RejectsNaming([] { Aircraft({"no_such_aircraft", 1.0, 1.0}, DataRoot(), TimeStep); }, "no_such_aircraft",
        "an unknown model is refused by name");
    Rejects([] { Aircraft({"", 1.0, 1.0}, DataRoot(), TimeStep); }, "an empty model name is refused");
    Rejects([] { Aircraft({"t6texan2", 0.0, 1.0}, DataRoot(), TimeStep); }, "a null throttle limit is refused");
    Rejects([] { Aircraft({"t6texan2", 1.0, 1.5}, DataRoot(), TimeStep); }, "a fuel share above 1 is refused");
    Rejects([] { Aircraft({"t6texan2", 1.0, 1.0}, DataRoot(), 0.0); }, "a null time step is refused");
    Aircraft aircraft({"t6texan2", 1.0, 1.0}, DataRoot(), TimeStep);
    double const notANumber = std::numeric_limits<double>::quiet_NaN();
    Rejects([&] { aircraft.Reset({{notANumber, 0.0, TestHeight}, 0.0}, T6Trim); }, "a non-finite start is refused");
    Rejects([&] { aircraft.Reset({{0.0, 0.0, TestHeight}, 0.0}, {0.0, 0.0, 0.0, 0.5}); }, "a null speed is refused");
    aircraft.Reset({{0.0, 0.0, TestHeight}, 0.0}, T6Trim);
    Rejects([&] { aircraft.Advance({notANumber, 0.0, 0.0, 0.5}); }, "a non-finite control is refused");
    // Out-of-range controls are clamped, not refused.
    AircraftState const state = aircraft.Advance({5.0, -5.0, 5.0, 5.0});
    Check(state.finite && state.throttle <= 1.0, "out-of-range controls are clamped");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Aircraft3DTests", [] {
        StartFrameAndUnits();
        TrimHoldsLevelFlight();
        ControlSigns("t6texan2", T6Trim);
        ControlSigns("pc7", Pc7Trim);
        ResetIsDeterministic();
        Variants();
        TrimSearchAgrees();
        RejectedInputs();
    });
}
