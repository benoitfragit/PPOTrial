/**
 * @file Examples/Cloudbreak/Game/game.cpp
 * @brief Episode start and decision step of a Cloudbreak game.
 */
#include "game.hpp"

#include "combat_rules.hpp"
#include "config_reader.hpp"
#include "missile_rules.hpp"
#include "rules.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief Draws tried for a start before the separation is given up (the arena is then too crowded). */
constexpr int StartAttempts = 200;

/**
 * @brief An engagement case of StageSettings::startAround: where the Red is, seen from the
 *        Blue (bearing off its nose, positive to the right), where it heads (off the Blue's
 *        heading), in radians, and how much higher it is, in metres.
 */
struct EngagementCase final
{
    double bearing;
    double heading;
    double height;
};

constexpr double Pi = shared::math3d::Pi;
constexpr double HalfPi = 0.5 * Pi;
constexpr double QuarterPi = 0.25 * Pi;
/** @brief Height of the Red in the cases above or below the Blue, in metres. */
constexpr double EngagementStep = 1000.0;
/**
 * @brief The cases, drawn alike: head-on; ahead on the same heading; crossing to the right
 *        and to the left; behind the Blue, on its heading; abeam left and right; oncoming at
 *        three quarters from the left and from the right; closing at three quarters from
 *        behind, left and right; ahead on the same heading, above and below.
 */
constexpr std::array<EngagementCase, 13> EngagementCases{{
    {0.0, Pi, 0.0}, {0.0, 0.0, 0.0}, {0.0, HalfPi, 0.0}, {0.0, -HalfPi, 0.0}, {Pi, 0.0, 0.0},
    {-HalfPi, 0.0, 0.0}, {HalfPi, 0.0, 0.0},
    {-QuarterPi, 3.0 * QuarterPi, 0.0}, {QuarterPi, -3.0 * QuarterPi, 0.0},
    {-3.0 * QuarterPi, QuarterPi, 0.0}, {3.0 * QuarterPi, -QuarterPi, 0.0},
    {0.0, 0.0, EngagementStep}, {0.0, 0.0, -EngagementStep}}};
/** @brief Spread drawn around the bearing and the heading of a case, in radians (15 degrees). */
constexpr double EngagementSpread = 15.0 * shared::math3d::Pi / 180.0;
/** @brief Distance of the Red from its Blue, in metres. */
constexpr double EngagementNearest = 1500.0;
constexpr double EngagementFarthest = 4000.0;
/** @brief Largest height of the Red above or below its Blue, in metres. */
constexpr double EngagementHeight = 500.0;
/** @brief Least distance kept between a start and the walls, the floor or the ceiling, in metres. */
constexpr double EngagementMargin = 300.0;

/** @brief Share of the gap to its target a first-order filter closes in one step. */
double FilterGain(double step, double timeConstant) noexcept
{
    if (timeConstant <= 0.0)
    {
        return 1.0;
    }
    return 1.0 - std::exp(-step / timeConstant);
}

/** @brief Moves each control towards its target by `gain` of the gap. */
void FilterControls(shared::aircraft3d::FlightControls& controls, shared::aircraft3d::FlightControls const& target,
    double gain) noexcept
{
    controls.pitch += gain * (target.pitch - controls.pitch);
    controls.roll += gain * (target.roll - controls.roll);
    controls.yaw += gain * (target.yaw - controls.yaw);
    controls.throttle += gain * (target.throttle - controls.throttle);
}

/**
 * @brief The racetracks of a patrol mission, drawn so that the copilot learns to fly a
 *        racetrack and not one place of the arena: each patrol gets its own placement of
 *        config/arena.json (centre and height), a heading drawn over the whole turn, and a leg
 *        and a turn radius drawn in their ranges (PlacedRacetrack fits it in the arena).
 */
std::array<Racetrack, MaximumPatrols> DrawRacetracks(std::mt19937& random, PatrolSettings const& settings,
    shared::world3d::Arena const& arena, Side side) noexcept
{
    std::array<std::size_t, MaximumPatrols> placements{};
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        placements[patrol] = patrol;
    }
    // Fisher-Yates with UniformDraw: std::shuffle may differ between standard libraries.
    for (std::size_t last = MaximumPatrols - 1; last > 0; --last)
    {
        auto const drawn = static_cast<std::size_t>(UniformDraw(random, 0.0, static_cast<double>(last + 1)));
        std::swap(placements[last], placements[std::min(drawn, last)]);
    }
    std::array<Racetrack, MaximumPatrols> racetracks{};
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        // One draw per statement: the order of a call's arguments is the compiler's.
        double const heading = UniformDraw(random, -Pi, Pi);
        double const straight = UniformDraw(random, settings.drawnStraight.minimum, settings.drawnStraight.maximum);
        double const turnRadius = UniformDraw(random, settings.drawnTurnRadius.minimum, settings.drawnTurnRadius.maximum);
        racetracks[patrol] = PlacedRacetrack(settings, arena, side, placements[patrol], heading, straight, turnRadius);
    }
    return racetracks;
}

} // namespace

GameSettings LoadGameSettings(std::filesystem::path const& project)
{
    GameSettings settings{};
    settings.arena = LoadArenaSettings(project);
    double const physicsStep = settings.arena.timing.physicsStep;
    settings.blue.aircraft = LoadAircraftType(project, settings.arena.blueAircraft);
    if (!settings.arena.blueWeapon.empty())
    {
        settings.blue.weapon = LoadWeapon(project, settings.arena.blueWeapon, physicsStep);
    }
    if (!settings.arena.blueMissile.empty())
    {
        settings.blue.missile = LoadMissileType(project, settings.arena.blueMissile);
    }
    settings.redTypes = LoadRedTypes(project, physicsStep);
    // The default stage is checked with the project, not at the first episode.
    StageSettings const stage = ParseStage("default_stage", settings.arena.defaultStage);
    RequireLayoutFits(settings.arena, MakeArena(settings.arena, stage.arenaSide), stage.hostileZones,
        "arena.json: default_stage");
    return settings;
}

int RedTypeIndex(GameSettings const& settings, std::string const& name) noexcept
{
    for (std::size_t index = 0; index < settings.redTypes.size(); ++index)
    {
        if (settings.redTypes[index].name == name)
        {
            return static_cast<int>(index);
        }
    }
    return -1;
}

shared::aircraft3d::FlightControls ControlsOfAction(std::array<double, ControlActions> const& action,
    AircraftType const& type, ControlSettings const& settings, double altitude) noexcept
{
    double const pitch = std::clamp(action[0], -1.0, 1.0);
    double const roll = std::clamp(action[1], -1.0, 1.0);
    double const yaw = std::clamp(action[2], -1.0, 1.0);
    double const power = std::clamp(action[3], -1.0, 1.0);
    shared::aircraft3d::LevelFlightTrim const trim = type.trim.At(altitude);
    shared::aircraft3d::FlightControls controls{};
    controls.pitch = std::clamp(trim.pitchControl + pitch, -1.0, 1.0);
    controls.roll = std::clamp(trim.rollControl + roll, -1.0, 1.0);
    controls.yaw = yaw * settings.yawAuthority;
    // Power: 0 is the trim throttle; +1 reaches the model's limit and -1 reaches idle.
    double const room = power >= 0.0 ? type.model.throttleLimit - trim.throttle : trim.throttle;
    controls.throttle = trim.throttle + power * room;
    return controls;
}

double UniformDraw(std::mt19937& random, double low, double high) noexcept
{
    // std::uniform_real_distribution may differ between standard libraries: this does not.
    constexpr double GeneratorRange = 4294967296.0;
    return low + (high - low) * (static_cast<double>(random()) / GeneratorRange);
}

Game::Game(std::shared_ptr<GameSettings const> settings, std::filesystem::path jsbsimDataRoot)
    : settings_(std::move(settings)), dataRoot_(std::move(jsbsimDataRoot))
{
    Configure(ParseStage("default_stage", settings_->arena.defaultStage));
}

Game::~Game() = default;

void Game::Configure(StageSettings const& stage)
{
    RequireLayoutFits(settings_->arena, MakeArena(settings_->arena, stage.arenaSide), stage.hostileZones,
        "curriculum stage '" + stage.name + "'");
    for (RedTypeShare const& share : stage.redTypes)
    {
        if (RedTypeIndex(*settings_, share.type) < 0)
        {
            throw ConfigError("curriculum stage '" + stage.name + "': red_types." + share.type
                + ": no red_types/" + share.type + ".json in the project");
        }
    }
    stage_ = stage;
}

shared::aircraft3d::Aircraft& Game::AircraftOf(Side side, std::size_t slot, AircraftType const& type)
{
    std::vector<ModelAircraft>& known = aircraft_[TeamIndex(side)][slot];
    for (ModelAircraft& entry : known)
    {
        if (entry.model == type.name)
        {
            return *entry.aircraft;
        }
    }
    known.push_back({type.name, std::make_unique<shared::aircraft3d::Aircraft>(type.model, dataRoot_,
        settings_->arena.timing.physicsStep)});
    return *known.back().aircraft;
}

shared::aircraft3d::StartCondition Game::DrawStart(std::mt19937& random, Side side, std::size_t placed) const
{
    StartSettings const& start = settings_->arena.start;
    Team const& team = state_.TeamOf(side);
    shared::aircraft3d::StartCondition condition{};
    for (int attempt = 0; attempt < StartAttempts; ++attempt)
    {
        Vec3 const blueLayout{
            UniformDraw(random, start.northFraction.minimum, start.northFraction.maximum) * state_.arena.halfNorth,
            UniformDraw(random, start.eastFraction.minimum, start.eastFraction.maximum) * state_.arena.halfEast,
            UniformDraw(random, start.altitude.minimum, start.altitude.maximum)};
        condition.position = shared::world3d::PlaceForSide(blueLayout, side);
        condition.heading = shared::world3d::HeadingForSide(
            UniformDraw(random, -start.headingSpread, start.headingSpread), side);
        bool separated = true;
        for (std::size_t other = 0; other < placed; ++other)
        {
            double const distance = shared::math3d::Distance(team.units[other].flight.position, condition.position);
            separated = separated && distance >= start.minimumSeparation;
        }
        if (separated)
        {
            break;
        }
    }
    return condition;
}

shared::aircraft3d::StartCondition Game::DrawStartAround(std::mt19937& random, Unit const& blue) const
{
    std::uniform_int_distribution<std::size_t> pick(0, EngagementCases.size() - 1);
    EngagementCase const& drawn = EngagementCases[pick(random)];
    double const bearing = blue.flight.attitude.heading + drawn.bearing + UniformDraw(random, -EngagementSpread, EngagementSpread);
    double const distance = UniformDraw(random, EngagementNearest, EngagementFarthest);
    double const height = drawn.height + UniformDraw(random, -EngagementHeight, EngagementHeight);
    shared::aircraft3d::StartCondition condition{};
    Vec3 const position = blue.flight.position + Vec3{std::cos(bearing) * distance, std::sin(bearing) * distance, height};
    // Kept inside the arena: near a wall the Red is moved in, never dropped.
    condition.position = {
        std::clamp(position.x, -state_.arena.halfNorth + EngagementMargin, state_.arena.halfNorth - EngagementMargin),
        std::clamp(position.y, -state_.arena.halfEast + EngagementMargin, state_.arena.halfEast - EngagementMargin),
        std::clamp(position.z, state_.arena.floor + EngagementMargin, state_.arena.ceiling - EngagementMargin)};
    condition.heading = blue.flight.attitude.heading + drawn.heading + UniformDraw(random, -EngagementSpread, EngagementSpread);
    return condition;
}

int Game::DrawRedType(std::mt19937& random) const
{
    double total = 0.0;
    for (RedTypeShare const& share : stage_.redTypes)
    {
        total += share.weight;
    }
    double draw = UniformDraw(random, 0.0, total);
    int drawn = -1;
    for (RedTypeShare const& share : stage_.redTypes)
    {
        if (share.weight <= 0.0)
        {
            continue;
        }
        // The last type with a weight takes what rounding leaves.
        drawn = RedTypeIndex(*settings_, share.type);
        if (draw < share.weight)
        {
            break;
        }
        draw -= share.weight;
    }
    return drawn;
}

void Game::StartTeam(std::mt19937& random, Side side, std::size_t count, bool typed)
{
    Team& team = state_.TeamOf(side);
    team = Team{};
    team.count = count;
    for (std::size_t slot = 0; slot < count; ++slot)
    {
        Unit& unit = team.units[slot];
        unit.present = true;
        unit.alive = true;
        // Scripted Reds are drawn among the stage's red types; the learned team has its loadout.
        unit.redType = typed ? DrawRedType(random) : -1;
        Loadout const& loadout = LoadoutOf(*settings_, unit);
        unit.hitPoints = loadout.aircraft.hitPoints;
        unit.maximumHitPoints = loadout.aircraft.hitPoints;
        unit.gun = shared::ballistics::Loaded(loadout.weapon.gun);
        unit.missiles = loadout.missile.rounds;
        shared::aircraft3d::Aircraft& aircraft = AircraftOf(side, slot, loadout.aircraft);
        flying_[TeamIndex(side)][slot] = &aircraft;
        // The start is the level flight of its own altitude: nothing moves until a pilot acts.
        Team const& blues = state_.TeamOf(Side::Blue);
        shared::aircraft3d::StartCondition const start = side == Side::Red && stage_.startAround && blues.count > 0
            ? DrawStartAround(random, blues.units[slot % blues.count])
            : DrawStart(random, side, slot);
        unit.controls = ControlsOfAction({}, loadout.aircraft, settings_->arena.control, start.position.z);
        unit.flight = aircraft.Reset(start, loadout.aircraft.trim.At(start.position.z));
        // Until a pilot is asked otherwise, the goal is the start's level flight.
        unit.goal = FlightGoal{unit.flight.attitude.heading, 0.0, unit.flight.airspeed};
    }
    std::array<double, MaximumPatrols> leaderDraws{};
    for (double& draw : leaderDraws)
    {
        draw = UniformDraw(random, 0.0, 1.0);
    }
    // A patrol mission draws its racetracks after the team's other draws, and only it: every
    // other mission keeps the configured racetracks and the episodes of its seeds.
    std::array<Racetrack, MaximumPatrols> const racetracks = state_.mission == Mission::Patrol
        ? DrawRacetracks(random, settings_->arena.patrol, state_.arena, side)
        : ConfiguredRacetracks(settings_->arena.patrol, state_.arena, side);
    FormPatrols(team, racetracks, leaderDraws);
}

void Game::Reset(std::mt19937& random, bool frozenReds)
{
    state_ = GameState{};
    state_.arena = MakeArena(settings_->arena, stage_.arenaSide);
    state_.mission = stage_.mission;
    state_.assistedGuns = stage_.gunAssist;
    state_.assistedMissiles = stage_.missileAssist;
    state_.limitSeconds = stage_.maximumSeconds;
    state_.frozenOpponent = frozenReds;
    // Against scripted Reds only the Blues have an objective, and the zones are hostile to
    // them. In self-play the game is the same for both camps, by the half turn.
    if (stage_.objective)
    {
        state_.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(settings_->arena.objective, state_.arena, Side::Blue)};
        if (frozenReds)
        {
            state_.objectives[TeamIndex(Side::Red)] = {true, MakeObjective(settings_->arena.objective, state_.arena, Side::Red)};
        }
    }
    for (std::size_t place = 0; place < stage_.hostileZones; ++place)
    {
        shared::world3d::CylinderZone const zone = MakeHostileZone(settings_->arena.hostileZones, state_.arena, place);
        state_.zones[state_.zoneCount++] = zone;
        if (frozenReds)
        {
            state_.zones[state_.zoneCount++] = shared::world3d::MirroredZone(zone);
        }
    }
    StartTeam(random, Side::Blue, stage_.blue, false);
    StartTeam(random, Side::Red, stage_.red, !frozenReds);
}

void Game::TakeCommands(Side side, TeamCommands const& commands)
{
    ArenaSettings const& arena = settings_->arena;
    Team& team = state_.TeamOf(side);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit& unit = team.units[slot];
        if (!unit.alive)
        {
            continue;
        }
        unit.previousAction = unit.action;
        unit.goal = commands[slot].goal;
        for (std::size_t axis = 0; axis < ControlActions; ++axis)
        {
            unit.action[axis] = std::clamp(commands[slot].controls[axis], -1.0, 1.0);
        }
        // An assisted gun, of the learned team's loadout, fires by itself and is kept full.
        // Without it, an aim assist still leads the shots the pilot asks for.
        bool const assisted = HasAssistedGun(state_, unit);
        bool const aimed = !assisted && stage_.aimAssist > 0.0 && unit.redType < 0;
        shared::math3d::Vec3 line{};
        bool fire = commands[slot].fire;
        bool led = false;
        if (assisted)
        {
            fire = AssistedFiringLine(state_, side, slot, *settings_, stage_.aimAssist, line);
            led = fire;
        }
        else if (aimed && fire)
        {
            led = AssistedFiringLine(state_, side, slot, *settings_, stage_.aimAssist, line);
        }
        OperateGun(state_, side, slot, fire, *settings_, arena.timing.DecisionStep(), led ? &line : nullptr);
        if (assisted)
        {
            unit.events.assistedShot = unit.events.fired;
            unit.gun.rounds = LoadoutOf(*settings_, unit).weapon.gun.rounds;
        }
        TakeLaunch(side, slot, commands[slot].launch);
    }
}

void Game::TakeLaunch(Side side, std::size_t slot, bool requested)
{
    Unit& unit = state_.TeamOf(side).units[slot];
    // An assisted launcher, of the learned team's loadout, launches by the reference rule.
    bool const assisted = state_.assistedMissiles && unit.redType < 0;
    bool const launch = assisted ? ReadyToLaunch(state_, side, slot, *settings_) : requested;
    if (launch && LaunchMissile(state_, side, slot, *settings_))
    {
        unit.events.assistedLaunch = assisted;
    }
}

void Game::AdvancePhysics()
{
    ArenaSettings const& arena = settings_->arena;
    double const gain = FilterGain(arena.timing.physicsStep, arena.control.filterSeconds);
    for (Side const side : {Side::Blue, Side::Red})
    {
        Team& team = state_.TeamOf(side);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            Unit& unit = team.units[slot];
            if (!unit.alive)
            {
                continue;
            }
            AircraftType const& type = LoadoutOf(*settings_, unit).aircraft;
            FilterControls(unit.controls, ControlsOfAction(unit.action, type, arena.control, unit.flight.position.z), gain);
            unit.flight = flying_[TeamIndex(side)][slot]->Advance(unit.controls);
        }
    }
    AdvanceBullets(state_, *settings_, arena.timing.physicsStep);
    AdvanceMissiles(state_, *settings_, arena.timing.physicsStep);
    ResolveCollisions(state_, arena.collisionDistance);
    ResolveArenaLimits(state_);
}

void Game::CloseStep(Side side)
{
    ArenaSettings const& arena = settings_->arena;
    double const step = arena.timing.DecisionStep();
    Team& team = state_.TeamOf(side);
    ApplyZoneHazards(state_, side, arena.hostileZones.damageInterval, step);
    PromoteLeaders(team);
    TrackLaps(team, arena.patrol);
}

void Game::Step(TeamCommands const& blue, TeamCommands const& red)
{
    ArenaSettings const& arena = settings_->arena;
    for (Team& team : state_.teams)
    {
        team.lossesThisStep = 0;
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            team.units[slot].events = UnitStepEvents{};
        }
    }
    TakeCommands(Side::Blue, blue);
    TakeCommands(Side::Red, red);
    for (int substep = 0; substep < arena.timing.substeps; ++substep)
    {
        AdvancePhysics();
    }
    // Time is a count of steps, not a sum: it does not drift.
    ++state_.steps;
    state_.seconds = static_cast<double>(state_.steps) * arena.timing.DecisionStep();
    CloseStep(Side::Blue);
    CloseStep(Side::Red);
    DecideOutcome(state_, arena.patrol);
}

} // namespace ppo::examples::cloudbreak
