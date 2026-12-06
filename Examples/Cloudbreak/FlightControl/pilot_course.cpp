/**
 * @file Examples/Cloudbreak/FlightControl/pilot_course.cpp
 * @brief Goals, safety and measures of the pilot's training course.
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

constexpr char PilotSchema[] = "cloudbreak.pilot/1";
constexpr double Degrees = shared::math3d::DegreesToRadians;
/** @brief Share of the arena's half side beyond which the course turns the heading goal to the centre. */
constexpr double WallShare = 0.85;
/** @brief Distance of a waypoint, in metres, and the distance at which it is reached (the next one is drawn). */
constexpr double WaypointNear = 2000.0;
constexpr double WaypointFar = 5000.0;
constexpr double WaypointReached = 800.0;

/** @brief exp(-(error / tolerance)^2 / 2): 1 on the goal, 0.61 at the tolerance, 0.14 at twice the tolerance. */
double Closeness(double error, double tolerance) noexcept
{
    double const ratio = error / tolerance;
    return std::exp(-0.5 * ratio * ratio);
}

/** @brief -mean of the errors over their scales, each bounded by 1; 0 in a terminal state. */
double ProgressPotential(GoalErrors const& errors, PilotSettings const& settings) noexcept
{
    double const heading = std::min(std::abs(errors.heading) / settings.headingScale, 1.0);
    double const climb = std::min(std::abs(errors.climb) / settings.climbScale, 1.0);
    double const airspeed = std::min(std::abs(errors.airspeed) / settings.airspeedScale, 1.0);
    return -(heading + climb + airspeed) / 3.0;
}

/** @brief How far a value is outside its domain, over the domain's half width; 0 inside. */
double Excess(double value, shared::obsnorm::Domain domain) noexcept
{
    return shared::obsnorm::Excess(shared::obsnorm::Centre(value, domain));
}

/** @brief How far an angle is beyond its limit, over the limit; 0 within it. */
double AngleExcess(double angle, double limit) noexcept
{
    return std::max(std::abs(angle) - limit, 0.0) / limit;
}

/**
 * @brief -min(largest excess of a flight quantity outside its domain, or of the bank and pitch
 *        angles beyond their limits, 1).
 * @details The attitude belongs to the envelope: a pilot that rolls on its back to turn faster
 * loses hundreds of metres in a few seconds, which no goal asked for.
 */
double EnvelopeCost(shared::aircraft3d::AircraftState const& flight, FlightDomains const& domains,
    PilotSettings const& settings) noexcept
{
    double const excess = std::max({Excess(flight.airspeed, domains.airspeed), Excess(flight.angleOfAttack, domains.angleOfAttack),
        Excess(flight.sideslip, domains.sideslip), Excess(flight.loadFactor, domains.loadFactor),
        Excess(flight.rollRate, domains.rollRate), Excess(flight.pitchRate, domains.pitchRate),
        Excess(flight.yawRate, domains.yawRate), AngleExcess(flight.attitude.roll, settings.bankLimit),
        AngleExcess(flight.attitude.pitch, settings.pitchLimit)});
    return -std::min(excess, 1.0);
}

/** @brief -min(squared change of the control actions since the previous step, 1). */
double EffortCost(Unit const& unit) noexcept
{
    double squared = 0.0;
    for (std::size_t axis = 0; axis < ControlActions; ++axis)
    {
        double const change = unit.action[axis] - unit.previousAction[axis];
        squared += change * change;
    }
    return -std::min(squared, 1.0);
}

} // namespace

GoalErrors ErrorsOf(FlightGoal const& goal, shared::aircraft3d::AircraftState const& flight) noexcept
{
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
    settings.arenaKm = root.Number("arena_km", 5.0, 100.0);
    ConfigNode tolerance = root.Object("tolerance");
    settings.headingTolerance = tolerance.Number("heading_deg", 0.1, 90.0) * Degrees;
    settings.climbTolerance = tolerance.Number("climb_deg", 0.1, 45.0) * Degrees;
    settings.airspeedTolerance = tolerance.Number("airspeed_mps", 0.1, 50.0);
    tolerance.Finish();
    ConfigNode scale = root.Object("scale");
    settings.headingScale = scale.Number("heading_deg", 1.0, 180.0) * Degrees;
    settings.climbScale = scale.Number("climb_deg", 1.0, 90.0) * Degrees;
    settings.airspeedScale = scale.Number("airspeed_mps", 1.0, 100.0);
    scale.Finish();
    settings.settle = root.Number("settle_s", 0.0, 60.0);
    ConfigNode feasibility = root.Object("feasibility");
    settings.turnRate = feasibility.Number("turn_rate_dps", 0.5, 90.0) * Degrees;
    settings.acceleration = feasibility.Number("acceleration_mps2", 0.05, 20.0);
    feasibility.Finish();
    settings.safeAltitude = root.Domain("safe_altitude_m", 0.0, 20000.0);
    ConfigNode envelope = root.Object("envelope");
    settings.bankLimit = envelope.Number("bank_deg", 10.0, 180.0) * Degrees;
    settings.pitchLimit = envelope.Number("pitch_deg", 5.0, 90.0) * Degrees;
    envelope.Finish();
    ConfigNode margins = root.Object("margin_scale");
    settings.heightMarginScale = margins.Number("height_m", 10.0, 20000.0);
    settings.wallMarginScale = margins.Number("wall_m", 10.0, 100000.0);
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
    stage.airspeedGoals = root.Range("airspeed_mps", 40.0, 200.0);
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
    nlohmann::json const game{{"blue", 1}, {"mission", "fly"}, {"arena_km", pilot_.arenaKm},
        {"max_seconds", stage.maximumSeconds}};
    game_.Configure(ParseStage(stage.name, game.dump()));
}

void PilotCourse::Reset(std::mt19937& random)
{
    random_ = &random;
    game_.Reset(random);
    episode_ = PilotEpisode{};
    shared::aircraft3d::AircraftState const& flight = Aircraft().flight;
    drawn_ = FlightGoal{flight.attitude.heading, 0.0, flight.airspeed};
    settledAt_ = 0.0;
    holdUntil_ = 0.0;
    waypoint_ = flight.position;
    safety_ = false;
    givenAt_ = 0.0;
    reached_ = false;
    UpdateGoal();
}

double PilotCourse::TimeToReach(double turn, double speed) const noexcept
{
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
        // A point ahead within the heading change, at a safe height.
        turn = UniformDraw(random, -stage_.headingChange, stage_.headingChange);
        double const bearing = flight.attitude.heading + turn;
        double const distance = UniformDraw(random, WaypointNear, WaypointFar);
        double const height = UniformDraw(random, pilot_.safeAltitude.minimum, pilot_.safeAltitude.maximum);
        waypoint_ = {flight.position.x + distance * std::cos(bearing), flight.position.y + distance * std::sin(bearing), height};
    }
    if (stage_.heading)
    {
        drawn_.heading = shared::math3d::WrapAngle(
            drawn_.heading + UniformDraw(random, -stage_.headingChange, stage_.headingChange));
        turn = shared::math3d::WrapAngle(drawn_.heading - flight.attitude.heading);
    }
    drawn_.climbAngle = stage_.climb ? UniformDraw(random, -stage_.climbAngle, stage_.climbAngle) : 0.0;
    if (stage_.airspeed)
    {
        drawn_.airspeed = UniformDraw(random, stage_.airspeedGoals.minimum, stage_.airspeedGoals.maximum);
    }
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
    bool const reached = stage_.waypoints
        && shared::math3d::HorizontalNorm(waypoint_ - unit.flight.position) < WaypointReached;
    if (State().seconds >= holdUntil_ || reached)
    {
        DrawGoal();
    }
    FlightGoal goal = drawn_;
    if (stage_.waypoints)
    {
        shared::math3d::Vec3 const line = waypoint_ - unit.flight.position;
        goal.heading = std::atan2(line.y, line.x);
        double const horizontal = std::max(std::hypot(line.x, line.y), 1.0);
        goal.climbAngle = std::clamp(std::atan2(line.z, horizontal), -stage_.climbAngle, stage_.climbAngle);
    }
    // Safety of the course: back towards the safe heights, and away from the walls.
    double const height = unit.flight.position.z;
    if (height < pilot_.safeAltitude.minimum)
    {
        goal.climbAngle = std::max(goal.climbAngle, stage_.climbAngle);
    }
    else if (height > pilot_.safeAltitude.maximum)
    {
        goal.climbAngle = std::min(goal.climbAngle, -stage_.climbAngle);
    }
    double const half = 0.5 * pilot_.arenaKm * 1000.0;
    bool const nearWall = std::abs(unit.flight.position.x) > WallShare * half || std::abs(unit.flight.position.y) > WallShare * half;
    if (nearWall)
    {
        goal.heading = std::atan2(-unit.flight.position.y, -unit.flight.position.x);
    }
    bool const safety = nearWall || height < pilot_.safeAltitude.minimum || height > pilot_.safeAltitude.maximum;
    if (safety && !safety_)
    {
        // A safety correction is a new goal: it settles before it is measured.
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
    FlightGoal const goal = goal_;
    double const before = ProgressPotential(ErrorsOf(goal, Aircraft().flight), pilot_);
    TeamCommands blue{};
    blue[0].controls = actions;
    blue[0].goal = goal;
    game_.Step(blue, TeamCommands{});
    Unit const& unit = Aircraft();
    double const step = settings_->arena.timing.DecisionStep();
    if (!unit.alive)
    {
        // A terminal state carries no potential.
        episode_.lost = true;
        // The flight model stops at the limit it crossed: the height tells which one.
        shared::world3d::Arena const& arena = State().arena;
        episode_.lostAtFloor = unit.flight.position.z <= arena.floor;
        episode_.lostAtCeiling = unit.flight.position.z >= arena.ceiling;
        episode_.lostAtWall = !episode_.lostAtFloor && !episode_.lostAtCeiling;
        raw[static_cast<std::size_t>(PilotChannel::Loss)] = -1.0;
        raw[static_cast<std::size_t>(PilotChannel::TrackingProgress)] = -before;
        return raw;
    }
    GoalErrors const errors = ErrorsOf(goal, unit.flight);
    // A product: the goal is held when every axis is, a pilot that drops one axis earns little.
    double const closeness = Closeness(errors.heading, pilot_.headingTolerance)
        * Closeness(errors.climb, pilot_.climbTolerance) * Closeness(errors.airspeed, pilot_.airspeedTolerance);
    raw[static_cast<std::size_t>(PilotChannel::Tracking)] = closeness * step;
    // gamma Phi(s') - Phi(s), with the goal of the step in both: a new goal is a change of
    // the world between two steps, not a consequence of the action.
    raw[static_cast<std::size_t>(PilotChannel::TrackingProgress)] = pilot_.gamma * ProgressPotential(errors, pilot_) - before;
    raw[static_cast<std::size_t>(PilotChannel::FlightEnvelope)] =
        EnvelopeCost(unit.flight, LoadoutOf(*settings_, unit).aircraft.domains, pilot_) * step;
    raw[static_cast<std::size_t>(PilotChannel::ControlEffort)] = EffortCost(unit) * step;
    bool const headingHeld = std::abs(errors.heading) <= pilot_.headingTolerance;
    bool const climbHeld = std::abs(errors.climb) <= pilot_.climbTolerance;
    bool const airspeedHeld = std::abs(errors.airspeed) <= pilot_.airspeedTolerance;
    bool const held = headingHeld && climbHeld && airspeedHeld;
    ++episode_.steps;
    episode_.safetySteps += safety_ ? 1 : 0;
    if (held && !reached_)
    {
        reached_ = true;
        ++episode_.goalsReached;
        episode_.reachSeconds += State().seconds - givenAt_;
    }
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
