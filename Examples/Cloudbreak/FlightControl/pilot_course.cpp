// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/FlightControl/pilot_course.cpp
 * @brief Goals, safety and measures of the pilot's training course.
 * @details Order of a step, which the learner relies on: the action is flown for the goal the
 * pilot observed; the rewards and the measures compare the new flight with that same goal; only
 * then may the goal change, so that the next observation shows the goal of the next action. An
 * action is never judged on a goal the pilot had not seen.
 */
#include "pilot_course.hpp"

#include "combat_rules.hpp"
#include "config_reader.hpp"
#include "flight_laws.hpp"
#include "math3d.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief "schema" of config/pilot.json. */
constexpr char PilotSchema[] = "cloudbreak.pilot/1";
/** @brief Radians in one degree: the JSON files are in degrees. */
constexpr double Degrees = shared::math3d::DegreesToRadians;
/** @brief Shortest distance a waypoint is drawn at, in metres. */
constexpr double WaypointNear = 9300.0;
/** @brief Longest distance a waypoint is drawn at, in metres. */
constexpr double WaypointFar = 23300.0;
/** @brief Horizontal distance at which a waypoint is reached and the next one drawn, in metres. */
constexpr double WaypointReached = 3700.0;

/**
 * @brief tolerance / (tolerance + |error|): 1 on the goal, a half at the tolerance, and still a
 *        slope far from it (the shape of FlightControl3D's path term).
 */
double Nearness(double error, double tolerance) noexcept
{
    return tolerance / (tolerance + std::abs(error));
}

/**
 * @brief The game stage of a course stage: a fly mission of one aircraft in free flight (no
 *        side wall), that starts at the centre of the game's arena (its default stage's), at
 *        the altitudes and headings of the game's own starts.
 */
nlohmann::json CourseGameStage(ArenaSettings const& arena, double maximumSeconds)
{
    nlohmann::json const centre = nlohmann::json::array({0.0, 0.0});
    nlohmann::json const box{{"north_fraction", centre}, {"east_fraction", centre},
        {"altitude_m", nlohmann::json::array({arena.start.altitude.minimum, arena.start.altitude.maximum})},
        {"heading_spread_deg", arena.start.headingSpread / Degrees}};
    double const arenaKm = nlohmann::json::parse(arena.defaultStage).at("arena_km").get<double>();
    return nlohmann::json{{"blue", 1}, {"mission", "fly"}, {"arena_km", arenaKm}, {"max_seconds", maximumSeconds},
        {"walls", false}, {"camp_start", box}};
}

/** @brief A waypoint seen from an aircraft. */
struct WaypointView final
{
    /** @brief True bearing of the waypoint in the local horizon, in radians. */
    double bearing{};
    /** @brief Horizontal distance to it, in metres. */
    double distance{};
    /** @brief Altitude to climb to it, in metres; negative for a waypoint below. */
    double rise{};
};

/**
 * @brief How an aircraft sees a waypoint: the line to it in its local horizon for the
 *        direction and the distance, the two altitudes for the height (the vertical of the
 *        line tilts with the distance from the tangent point, an altitude does not).
 */
WaypointView ViewOf(shared::math3d::Vec3 const& waypoint, double waypointAltitude,
    shared::aircraft3d::AircraftState const& flight) noexcept
{
    shared::math3d::Vec3 const line = shared::aircraft3d::ToLocal(flight.localAxes, waypoint - flight.position);
    return {std::atan2(line.y, line.x), std::hypot(line.x, line.y), waypointAltitude - flight.altitude};
}

} // namespace

std::array<double, ControlActions> PilotControls(std::array<double, ControlActions> actions, PilotSettings const& settings,
    shared::aircraft3d::AircraftState const& flight, FlightLaws const& laws) noexcept
{
    actions[YawAction] = std::clamp(actions[YawAction], -1.0, 1.0) * settings.rudderAuthority;
    // A learned pilot that banks past the aircraft's limit in a tight descending turn pulls
    // into a spiral it was never shown: the limit of the flight laws holds for it too.
    double const roll = flight.attitude.roll;
    double const beyond = std::abs(roll) - laws.maximumBank;
    if (beyond > 0.0)
    {
        double const back = std::min(laws.rollPerBankError * beyond, 1.0);
        actions[RollAction] = roll > 0.0 ? std::min(actions[RollAction], -back) : std::max(actions[RollAction], back);
    }
    return actions;
}

shared::math3d::Vec3 GoalDirection(FlightGoal const& goal) noexcept
{
    // Spherical to Cartesian, north-east-up: the climb angle shortens the horizontal part.
    double const level = std::cos(goal.climbAngle);
    return {level * std::cos(goal.heading), level * std::sin(goal.heading), std::sin(goal.climbAngle)};
}

GoalErrors ErrorsOf(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight) noexcept
{
    // Wrapped: from 350 to 10 degrees the error is +20, not -340.
    return {shared::math3d::WrapAngle(goal.heading - flight.attitude.heading), goal.climbAngle - ClimbAngle(flight),
        goal.airspeed - flight.airspeed};
}

PilotSettings LoadPilotSettings(std::filesystem::path const& project)
{
    std::filesystem::path const file = project / "config" / "pilot.json";
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    std::string const schema = root.Text("schema");
    if (schema != PilotSchema)
    {
        root.Fail("schema", "'" + schema + "' is not '" + PilotSchema + "'");
    }
    PilotSettings settings{};
    settings.game = project / root.Text("game");
    settings.gamma = root.Number("gamma", 0.5, 1.0);
    ConfigNode tolerance = root.Object("tolerance");
    settings.headingTolerance = tolerance.Number("heading_deg", 0.1, 90.0) * Degrees;
    settings.climbTolerance = tolerance.Number("climb_deg", 0.1, 45.0) * Degrees;
    settings.airspeedTolerance = tolerance.Number("airspeed_mps", 0.1, 50.0);
    tolerance.Finish();
    ConfigNode scale = root.Object("scale");
    settings.climbScale = scale.Number("climb_deg", 1.0, 90.0) * Degrees;
    settings.airspeedScale = scale.Number("airspeed_mps", 1.0, 100.0);
    scale.Finish();
    settings.settle = root.Number("settle_s", 0.0, 60.0);
    ConfigNode feasibility = root.Object("feasibility");
    settings.turnRate = feasibility.Number("turn_rate_dps", 0.5, 90.0) * Degrees;
    settings.acceleration = feasibility.Number("acceleration_mps2", 0.05, 20.0);
    feasibility.Finish();
    settings.safeAltitude = root.Domain("safe_altitude_m", 0.0, 20000.0);
    settings.rudderAuthority = root.Number("rudder_authority", 0.0, 1.0);
    ConfigNode margins = root.Object("margin_scale");
    settings.heightMarginScale = margins.Number("height_m", 10.0, 20000.0);
    margins.Finish();
    root.Finish();
    return settings;
}

PilotStage ParsePilotStage(std::string const& name, std::string const& payload)
{
    nlohmann::json const document = nlohmann::json::parse(payload);
    ConfigNode root(document, "stage " + name, "");
    PilotStage stage{};
    stage.name = name;
    if (root.Has("axes"))
    {
        ConfigNode axes = root.Object("axes");
        stage.heading = axes.Flag("heading");
        stage.climb = axes.Flag("climb");
        stage.airspeed = axes.Flag("airspeed");
        axes.Finish();
    }
    stage.waypoints = root.Has("waypoints") && root.Flag("waypoints");
    stage.hold = root.Range("hold_s", 0.1, 600.0);
    stage.holdAfterSettling = !root.Has("hold_after_settling") || root.Flag("hold_after_settling");
    stage.headingChange = root.Number("heading_change_deg", 0.0, 180.0) * Degrees;
    stage.climbAngle = root.Number("climb_deg", 0.0, 30.0) * Degrees;
    stage.airspeedGoals = root.Range("airspeed_mps", 40.0, 500.0);
    stage.maximumSeconds = root.Number("max_seconds", 5.0, 3600.0);
    stage.trackingRequired = root.Number("tracking_required", 0.0, 1.0);
    root.Finish();
    return stage;
}

PilotCourse::PilotCourse(std::filesystem::path const& project, std::filesystem::path jsbsimDataRoot)
    : pilot_(LoadPilotSettings(project)),
      settings_(std::make_shared<GameSettings const>(LoadGameSettings(pilot_.game))),
      game_(settings_, std::move(jsbsimDataRoot))
{
}

void PilotCourse::Configure(PilotStage const& stage)
{
    stage_ = stage;
    // Through the game's own stage parser: the course has no way into the game a match does not have.
    nlohmann::json const game = CourseGameStage(settings_->arena, stage.maximumSeconds);
    game_.Configure(ParseStage(stage.name, game.dump()));
}

void PilotCourse::Reset(std::mt19937& random)
{
    random_ = &random;
    game_.Reset(random);
    episode_ = PilotEpisode{};
    shared::aircraft3d::AircraftState const& flight = Aircraft().flight;
    // The goal starts as the flight in progress: an axis the stage does not change keeps it.
    // A hold that has already ended makes UpdateGoal draw the first goal at once.
    drawn_ = FlightGoal{flight.attitude.heading, 0.0, flight.airspeed};
    settledAt_ = 0.0;
    holdUntil_ = 0.0;
    waypoint_ = flight.position;
    waypointAltitude_ = flight.altitude;
    safety_ = false;
    givenAt_ = 0.0;
    reached_ = false;
    UpdateGoal();
}

double PilotCourse::TimeToReach(double turn, double speed) const noexcept
{
    // The two changes one after the other, not together: a pilot that does both at once has time in hand.
    return pilot_.settle + std::abs(turn) / pilot_.turnRate + std::abs(speed) / pilot_.acceleration;
}

void PilotCourse::DrawGoal()
{
    std::mt19937& random = *random_;
    shared::aircraft3d::AircraftState const& flight = Aircraft().flight;
    FlightGoal const previous = drawn_;
    double turn = 0.0;
    if (stage_.waypoints)
    {
        // A place ahead within the heading change, at a safe altitude: drawn in the local
        // horizon, kept as a place of the world, which the aircraft's motion does not move.
        turn = UniformDraw(random, -stage_.headingChange, stage_.headingChange);
        double const bearing = flight.attitude.heading + turn;
        double const distance = UniformDraw(random, WaypointNear, WaypointFar);
        waypointAltitude_ = UniformDraw(random, pilot_.safeAltitude.minimum, pilot_.safeAltitude.maximum);
        shared::aircraft3d::LocalAxes const& axes = flight.localAxes;
        waypoint_ = flight.position + (axes.north * std::cos(bearing) + axes.east * std::sin(bearing)) * distance;
    }
    if (stage_.heading)
    {
        // The new goal is drawn around the last goal, but the time it is given is that of the
        // turn from where the nose is: a pilot late on the last goal is not rushed on this one.
        drawn_.heading = shared::math3d::WrapAngle(
            drawn_.heading + UniformDraw(random, -stage_.headingChange, stage_.headingChange));
        turn = shared::math3d::WrapAngle(drawn_.heading - flight.attitude.heading);
    }
    drawn_.climbAngle = stage_.climb ? UniformDraw(random, -stage_.climbAngle, stage_.climbAngle) : 0.0;
    if (stage_.airspeed)
    {
        drawn_.airspeed = UniformDraw(random, stage_.airspeedGoals.minimum, stage_.airspeedGoals.maximum);
    }
    // Measured from settledAt_ on. Held for a drawn time counted from there, so that every goal
    // is measured for as long as the stage says; or from now, at a copilot's rhythm, where most
    // goals are replaced before they are measured at all (PilotStage::holdAfterSettling).
    double const now = State().seconds;
    settledAt_ = now + TimeToReach(turn, drawn_.airspeed - previous.airspeed);
    holdUntil_ = (stage_.holdAfterSettling ? settledAt_ : now) + UniformDraw(random, stage_.hold.minimum, stage_.hold.maximum);
    givenAt_ = now;
    reached_ = false;
    ++episode_.goals;
}

void PilotCourse::UpdateGoal()
{
    Unit const& unit = Aircraft();
    bool const reached = stage_.waypoints && ViewOf(waypoint_, waypointAltitude_, unit.flight).distance < WaypointReached;
    if (State().seconds >= holdUntil_ || reached)
    {
        DrawGoal();
    }
    FlightGoal goal = drawn_;
    if (stage_.waypoints)
    {
        // Read again at every step, since the bearing of a place changes as the aircraft moves.
        // The slope is atan(rise / distance), within the climb the stage asks.
        WaypointView const view = ViewOf(waypoint_, waypointAltitude_, unit.flight);
        goal.heading = view.bearing;
        goal.climbAngle = std::clamp(std::atan2(view.rise, std::max(view.distance, 1.0)), -stage_.climbAngle, stage_.climbAngle);
    }
    // Safety of the course: back towards the safe altitudes. Nothing steers the aircraft
    // towards a place: the course flies free, without walls. The angle is the stage's own: a
    // stage without climb (climb_deg 0) is only told to stop sinking or climbing.
    double const height = unit.flight.altitude;
    if (height < pilot_.safeAltitude.minimum)
    {
        goal.climbAngle = std::max(goal.climbAngle, stage_.climbAngle);
    }
    else if (height > pilot_.safeAltitude.maximum)
    {
        goal.climbAngle = std::min(goal.climbAngle, -stage_.climbAngle);
    }
    bool const safety = height < pilot_.safeAltitude.minimum || height > pilot_.safeAltitude.maximum;
    if (safety && !safety_)
    {
        // A safety correction is a new goal: it settles before it is measured. The end of the
        // hold does not move: the goal it corrects is replaced when it would have been.
        double const turn = shared::math3d::WrapAngle(goal.heading - unit.flight.attitude.heading);
        settledAt_ = std::max(settledAt_, State().seconds + TimeToReach(turn, 0.0));
        givenAt_ = State().seconds;
        reached_ = false;
        ++episode_.goals;
    }
    safety_ = safety;
    goal_ = goal;
}

PilotChannelValues PilotCourse::Step(std::array<double, ControlActions> const& actions)
{
    PilotChannelValues raw{};
    // The goal the pilot observed: UpdateGoal changes goal_ at the end of the step.
    FlightGoal const goal = goal_;
    TeamCommands blue{};
    Unit const& flown = Aircraft();
    blue[0].controls = PilotControls(actions, pilot_, flown.flight, LoadoutOf(*settings_, flown).aircraft.laws);
    blue[0].goal = goal;
    game_.Step(blue, TeamCommands{});
    Unit const& unit = Aircraft();
    double const step = settings_->arena.timing.DecisionStep();
    if (!unit.alive)
    {
        episode_.lost = true;
        // The flight model stops at the limit it crossed: the altitude tells which one. In free
        // flight there is no wall: a loss at neither is a flight state that is not finite.
        shared::world3d::Arena const& arena = State().arena;
        episode_.lostAtFloor = unit.flight.altitude <= arena.floor;
        episode_.lostAtCeiling = unit.flight.altitude >= arena.ceiling;
        episode_.lostAtWall = arena.walls && !episode_.lostAtFloor && !episode_.lostAtCeiling;
        raw[static_cast<std::size_t>(PilotChannel::Loss)] = -1.0;
        return raw;
    }
    GoalErrors const errors = ErrorsOf(goal, unit.flight);
    // Paid per second of flight, each axis with the shape of FlightControl3D's path term: the
    // heading, the climb angle and the airspeed. No potential: holding the goal is the task
    // itself, and a potential alone leaves the best policy as it was without it. The three are
    // paid apart, not as a product: an axis held pays even while another is still far off.
    raw[static_cast<std::size_t>(PilotChannel::Direction)] = Nearness(errors.heading, pilot_.headingTolerance) * step;
    raw[static_cast<std::size_t>(PilotChannel::Climb)] = Nearness(errors.climb, pilot_.climbTolerance) * step;
    raw[static_cast<std::size_t>(PilotChannel::Speed)] = Nearness(errors.airspeed, pilot_.airspeedTolerance) * step;
    bool const headingHeld = std::abs(errors.heading) <= pilot_.headingTolerance;
    bool const climbHeld = std::abs(errors.climb) <= pilot_.climbTolerance;
    bool const airspeedHeld = std::abs(errors.airspeed) <= pilot_.airspeedTolerance;
    bool const held = headingHeld && climbHeld && airspeedHeld;
    ++episode_.steps;
    episode_.safetySteps += safety_ ? 1 : 0;
    // How long a goal takes to be held the first time, measured from the goal itself.
    if (held && !reached_)
    {
        reached_ = true;
        ++episode_.goalsReached;
        episode_.reachSeconds += State().seconds - givenAt_;
    }
    // Only the steps after the time the goal could be reached in count for the tracking.
    if (State().seconds >= settledAt_)
    {
        ++episode_.settledSteps;
        episode_.heldSteps += held ? 1 : 0;
        episode_.headingHeldSteps += headingHeld ? 1 : 0;
        episode_.climbHeldSteps += climbHeld ? 1 : 0;
        episode_.airspeedHeldSteps += airspeedHeld ? 1 : 0;
        episode_.headingError += std::abs(errors.heading);
        episode_.climbError += std::abs(errors.climb);
        episode_.airspeedError += std::abs(errors.airspeed);
    }
    if (!Ended())
    {
        UpdateGoal();
    }
    return raw;
}

} // namespace ppo::examples::cloudbreak
