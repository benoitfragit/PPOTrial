// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/game.cpp
 * @brief Episode start and decision step of a Cloudbreak game.
 * @details Also defines LoadGameSettings and RedTypeIndex (settings.hpp).
 *
 * Episode start (Reset): state cleared, then the layout turn (only if the stage asks for it),
 * objectives and zones, the Blue team, the Red team. A Red team that may arrive late first draws
 * whether this episode is delayed. Each team then draws, slot by slot, its red type and its start
 * (or its arrival instant and seed), then its leaders and, in a patrol mission,
 * its racetracks. The draws of the start come from one generator, in a fixed order, so a seed gives
 * the same episode; a late Red draws its start from the seed kept for its arrival. An optional
 * feature draws only when the stage switches it on, which keeps the episodes of older stages
 * unchanged.
 *
 * Decision step (Step): clear events, take commands, run the physics substeps, advance the
 * clock, close each team's step, admit arrivals, decide the outcome. The comments in Step give
 * the reason for this order.
 */
#include "game.hpp"

#include "combat_rules.hpp"
#include "config_reader.hpp"
#include "missile_rules.hpp"
#include "rules.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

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
    /** @brief Direction of the Red seen from the Blue, off the Blue's heading, in radians. */
    double bearing;
    /** @brief Heading of the Red minus the Blue's heading, in radians. */
    double heading;
    /** @brief Height of the Red above the Blue, in metres. */
    double height;
};

/** @brief Half a turn, in radians. */
constexpr double Pi = shared::math3d::Pi;
/** @brief A quarter turn, in radians. */
constexpr double HalfPi = 0.5 * Pi;
/** @brief An eighth of a turn, in radians. */
constexpr double QuarterPi = 0.25 * Pi;
/** @brief Height of the Red in the cases above or below the Blue, in metres. */
constexpr double EngagementStep = 2000.0;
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
/** @brief Largest height of the Red above or below its Blue, in metres. */
constexpr double EngagementHeight = 1000.0;
/** @brief Least distance kept between a start and the walls, the floor or the ceiling, in metres. */
constexpr double EngagementMargin = 800.0;
/**
 * @brief The horizontal engagement cases: the first 11 of EngagementCases. The drawn starts
 *        (StageSettings::redStart) add the height by a vertical family instead.
 */
constexpr std::size_t HorizontalCases = 11;
/** @brief Heights of the three vertical families of a drawn around start (above, level, below), in metres. */
constexpr std::array<double, 3> VerticalFamilies{{EngagementStep, 0.0, -EngagementStep}};
/** @brief Arrival instants are reached within this tolerance, in seconds (rounding of the step). */
constexpr double ArrivalTolerance = 1e-6;

/** @brief A point of the layout turned about the arena's centre by `turns` quarter turns (north to east). */
Vec3 TurnedPoint(Vec3 point, std::uint8_t turns) noexcept
{
    for (std::uint8_t turn = 0; turn < turns; ++turn)
    {
        point = Vec3{-point.y, point.x, point.z};
    }
    return point;
}

/** @brief A heading of the layout turned by `turns` quarter turns, the same way as TurnedPoint. */
double TurnedHeading(double heading, std::uint8_t turns) noexcept
{
    return shared::math3d::WrapAngle(heading + static_cast<double>(turns) * HalfPi);
}

/**
 * @brief Where a unit is, written as a start is (StartCondition): north and east in the world
 *        plane, and its altitude above sea level.
 */
Vec3 StartPlaceOf(shared::aircraft3d::AircraftState const& flight) noexcept
{
    return {flight.position.x, flight.position.y, flight.altitude};
}

/** @brief Whether a start keeps EngagementMargin from the walls, the floor and the ceiling. */
bool InsideMargins(shared::world3d::Arena const& arena, Vec3 position) noexcept
{
    return std::abs(position.x) <= arena.halfNorth - EngagementMargin
        && std::abs(position.y) <= arena.halfEast - EngagementMargin
        && position.z >= arena.floor + EngagementMargin && position.z <= arena.ceiling - EngagementMargin;
}

/** @brief Draws the height of a vertical family (VerticalFamilies), the three alike. */
double DrawVerticalFamily(std::mt19937& random) noexcept
{
    auto const picked = static_cast<std::size_t>(UniformDraw(random, 0.0, static_cast<double>(VerticalFamilies.size())));
    return VerticalFamilies[std::min(picked, VerticalFamilies.size() - 1)];
}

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
    // The aircraft, weapon and missile of the learned team are those arena.json names; the Reds
    // take theirs from their red type files. An empty name leaves the loadout without it.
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
    // Actions are offsets from the level-flight trim of this altitude: a new policy, whose
    // outputs are near zero, already flies level instead of falling (decision 13).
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
    // std::uniform_real_distribution may differ between standard libraries: this does not
    // (decision 19). std::mt19937 itself is fully specified: its 32-bit output over 2^32.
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
    // Refused here, at the stage change, rather than in the middle of an episode.
    RequireLayoutFits(settings_->arena, MakeArena(settings_->arena, stage.arenaSide), stage.hostileZones,
        "curriculum stage '" + stage.name + "'");
    for (RedTypeShare const& share : stage.redTypes)
    {
        if (RedTypeIndex(*settings_, share.type) < 0)
        {
            throw ConfigError("curriculum stage '" + stage.name + "': red_types." + share.type
                + ": no config/red_types/" + share.type + ".json in the project");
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

bool Game::DrawsSpreadStarts() const noexcept
{
    return stage_.redStartMixed || stage_.rotateLayout || stage_.redArrival.delayedShare > 0.0 || stage_.campStart.set;
}

bool Game::Separated(Side side, std::size_t slot, Vec3 position) const noexcept
{
    // A 3D distance; the slot being placed is left out of the comparison.
    double const separation = settings_->arena.start.minimumSeparation;
    // The historical rule keeps apart the aircraft of one camp; the drawn starts keep apart
    // every aircraft in the game, since a Red may arrive while the Blues fly anywhere.
    bool const everyone = DrawsSpreadStarts();
    for (Side const camp : {Side::Blue, Side::Red})
    {
        if (camp != side && !everyone)
        {
            continue;
        }
        Team const& team = state_.TeamOf(camp);
        for (std::size_t other = 0; other < team.count; ++other)
        {
            bool const self = camp == side && other == slot;
            if (self || !team.units[other].alive)
            {
                continue;
            }
            if (shared::math3d::Distance(StartPlaceOf(team.units[other].flight), position) < separation)
            {
                return false;
            }
        }
    }
    return true;
}

bool Game::ClearOfEnemies(Side side, Vec3 position) const noexcept
{
    double const clearance = stage_.campStart.enemyClearance;
    if (clearance <= 0.0)
    {
        return true;
    }
    Team const& enemies = state_.TeamOf(side == Side::Blue ? Side::Red : Side::Blue);
    for (std::size_t other = 0; other < enemies.count; ++other)
    {
        if (enemies.units[other].alive && shared::math3d::Distance(StartPlaceOf(enemies.units[other].flight), position) < clearance)
        {
            return false;
        }
    }
    return true;
}

bool Game::ClearOfObjective(Side side, Vec3 position) const noexcept
{
    Objective const& objective = state_.objectives[TeamIndex(side == Side::Blue ? Side::Red : Side::Blue)];
    if (!objective.present)
    {
        return true;
    }
    return shared::math3d::HorizontalNorm(position - objective.target.position) >= settings_->arena.start.objectiveClearance;
}

shared::aircraft3d::StartCondition Game::DrawStart(std::mt19937& random, Side side, std::size_t slot) const
{
    // The stage's own start box (CampStart) replaces arena.json's; the separation is the arena's.
    StartSettings start = settings_->arena.start;
    CampStart const& camp = stage_.campStart;
    if (camp.set)
    {
        start.northFraction = {camp.northMinimum, camp.northMaximum};
        start.eastFraction = {camp.eastMinimum, camp.eastMaximum};
        start.altitude = {camp.altitudeMinimum, camp.altitudeMaximum};
        start.headingSpread = camp.headingSpread;
    }
    shared::aircraft3d::StartCondition condition{};
    ++drawCounts_.starts;
    // Rejection sampling: draw in the whole box, keep the first draw that passes every test.
    // The accepted starts stay spread over the box instead of being pushed to its edges. The
    // point is drawn in the blue layout, turned by half a turn for a Red, then by the layout turn.
    for (int attempt = 0; attempt < StartAttempts; ++attempt)
    {
        ++drawCounts_.draws;
        // A braced list evaluates its draws left to right: north, east, altitude.
        Vec3 const blueLayout{
            UniformDraw(random, start.northFraction.minimum, start.northFraction.maximum) * state_.arena.halfNorth,
            UniformDraw(random, start.eastFraction.minimum, start.eastFraction.maximum) * state_.arena.halfEast,
            UniformDraw(random, start.altitude.minimum, start.altitude.maximum)};
        condition.position = TurnedPoint(shared::world3d::PlaceForSide(blueLayout, side), state_.layoutTurns);
        condition.heading = TurnedHeading(shared::world3d::HeadingForSide(
            UniformDraw(random, -start.headingSpread, start.headingSpread), side), state_.layoutTurns);
        if (Separated(side, slot, condition.position) && ClearOfEnemies(side, condition.position)
            && ClearOfObjective(side, condition.position))
        {
            return condition;
        }
    }
    if (DrawsSpreadStarts())
    {
        throw std::runtime_error("Cloudbreak: no start of the " + std::string(side == Side::Red ? "Red" : "Blue")
            + " of slot " + std::to_string(slot) + " keeps its separation after " + std::to_string(StartAttempts) + " draws");
    }
    // The historical rule keeps the last draw of a crowded arena.
    return condition;
}

shared::aircraft3d::StartCondition Game::DrawStartAround(std::mt19937& random, Unit const& blue) const
{
    std::uniform_int_distribution<std::size_t> pick(0, EngagementCases.size() - 1);
    EngagementCase const& drawn = EngagementCases[pick(random)];
    double const bearing = blue.flight.attitude.heading + drawn.bearing + UniformDraw(random, -EngagementSpread, EngagementSpread);
    double const distance = UniformDraw(random, settings_->arena.start.aroundDistance.minimum, settings_->arena.start.aroundDistance.maximum);
    double const height = drawn.height + UniformDraw(random, -EngagementHeight, EngagementHeight);
    shared::aircraft3d::StartCondition condition{};
    Vec3 const position = StartPlaceOf(blue.flight) + Vec3{std::cos(bearing) * distance, std::sin(bearing) * distance, height};
    // Kept inside the arena: near a wall the Red is moved in, never dropped.
    condition.position = {
        std::clamp(position.x, -state_.arena.halfNorth + EngagementMargin, state_.arena.halfNorth - EngagementMargin),
        std::clamp(position.y, -state_.arena.halfEast + EngagementMargin, state_.arena.halfEast - EngagementMargin),
        std::clamp(position.z, state_.arena.floor + EngagementMargin, state_.arena.ceiling - EngagementMargin)};
    condition.heading = blue.flight.attitude.heading + drawn.heading + UniformDraw(random, -EngagementSpread, EngagementSpread);
    return condition;
}

shared::aircraft3d::StartCondition Game::DrawSpreadAround(std::mt19937& random, std::size_t slot) const
{
    // Only living Blues are candidates: a delayed Red may arrive after some of them were lost.
    Team const& blues = state_.TeamOf(Side::Blue);
    std::array<std::size_t, TeamCapacity> living{};
    std::size_t livingCount = 0;
    for (std::size_t blue = 0; blue < blues.count; ++blue)
    {
        if (blues.units[blue].alive)
        {
            living[livingCount++] = blue;
        }
    }
    if (livingCount == 0)
    {
        throw std::runtime_error("Cloudbreak: an around start needs a living Blue");
    }
    // The family is kept while the other draws are made again, so that the floor and the
    // ceiling do not thin out the starts below and above a low or a high Blue; past half the
    // attempts (no Blue leaves room for it), it is drawn again too.
    double family = DrawVerticalFamily(random);
    ++drawCounts_.starts;
    for (int attempt = 0; attempt < StartAttempts; ++attempt)
    {
        ++drawCounts_.draws;
        if (attempt >= StartAttempts / 2)
        {
            family = DrawVerticalFamily(random);
        }
        // One draw per statement: the order of a call's arguments is the compiler's.
        auto const pickedBlue = static_cast<std::size_t>(UniformDraw(random, 0.0, static_cast<double>(livingCount)));
        Unit const& blue = blues.units[living[std::min(pickedBlue, livingCount - 1)]];
        auto const pickedCase = static_cast<std::size_t>(UniformDraw(random, 0.0, static_cast<double>(HorizontalCases)));
        EngagementCase const& drawn = EngagementCases[std::min(pickedCase, HorizontalCases - 1)];
        double const bearing = blue.flight.attitude.heading + drawn.bearing + UniformDraw(random, -EngagementSpread, EngagementSpread);
        double const distance = UniformDraw(random, settings_->arena.start.aroundDistance.minimum, settings_->arena.start.aroundDistance.maximum);
        double const height = family + UniformDraw(random, -EngagementHeight, EngagementHeight);
        double const heading = blue.flight.attitude.heading + drawn.heading + UniformDraw(random, -EngagementSpread, EngagementSpread);
        Vec3 const position = StartPlaceOf(blue.flight) + Vec3{std::cos(bearing) * distance, std::sin(bearing) * distance, height};
        // Drawn again rather than moved in: a clamp would pile the starts up along the walls.
        // Drawn about one Blue, it must also keep that distance from every other living Blue.
        bool farFromBlues = true;
        for (std::size_t other = 0; other < livingCount; ++other)
        {
            farFromBlues = farFromBlues && shared::math3d::Distance(StartPlaceOf(blues.units[living[other]].flight), position)
                >= settings_->arena.start.aroundDistance.minimum;
        }
        if (InsideMargins(state_.arena, position) && Separated(Side::Red, slot, position)
            && ClearOfObjective(Side::Red, position) && farFromBlues)
        {
            shared::aircraft3d::StartCondition condition{};
            condition.position = position;
            condition.heading = shared::math3d::WrapAngle(heading);
            return condition;
        }
    }
    throw std::runtime_error("Cloudbreak: no around start of the Red of slot " + std::to_string(slot)
        + " fits the arena after " + std::to_string(StartAttempts) + " draws");
}

shared::aircraft3d::StartCondition Game::DrawRedStart(std::mt19937& random, std::size_t slot) const
{
    Team const& blues = state_.TeamOf(Side::Blue);
    // "red_start": each Red draws merge (its own half) or around (near a Blue) by the weights.
    if (stage_.redStartMixed)
    {
        double const total = stage_.redStart.merge + stage_.redStart.around;
        bool const merge = UniformDraw(random, 0.0, total) < stage_.redStart.merge;
        return merge ? DrawStart(random, Side::Red, slot) : DrawSpreadAround(random, slot);
    }
    if (stage_.startAround && blues.count > 0)
    {
        return DrawStartAround(random, blues.units[slot % blues.count]);
    }
    return DrawStart(random, Side::Red, slot);
}

int Game::DrawRedType(std::mt19937& random) const
{
    // Weighted draw: a point of [0, total) falls in the interval of one type.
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

void Game::Equip(Side side, std::size_t slot, shared::aircraft3d::StartCondition const& start)
{
    Unit& unit = state_.TeamOf(side).units[slot];
    Loadout const& loadout = LoadoutOf(*settings_, unit);
    unit.hitPoints = loadout.aircraft.hitPoints;
    unit.maximumHitPoints = loadout.aircraft.hitPoints;
    unit.gun = shared::ballistics::Loaded(loadout.weapon.gun);
    unit.missiles = loadout.missile.rounds;
    shared::aircraft3d::Aircraft& aircraft = AircraftOf(side, slot, loadout.aircraft);
    flying_[TeamIndex(side)][slot] = &aircraft;
    // The start is the level flight of its own altitude: nothing moves until a pilot acts.
    unit.controls = ControlsOfAction({}, loadout.aircraft, settings_->arena.control, start.position.z);
    unit.flight = aircraft.Reset(start, loadout.aircraft.trim.At(start.position.z));
    // Until a pilot is asked otherwise, the goal is the start's level flight.
    unit.goal = FlightGoal{unit.flight.attitude.heading, 0.0, unit.flight.airspeed};
}

void Game::StartTeam(std::mt19937& random, Side side, std::size_t count, bool typed)
{
    Team& team = state_.TeamOf(side);
    team = Team{};
    team.count = count;
    // A delayed episode is drawn once, before the Reds, and only by a stage that has one.
    bool delayed = false;
    if (side == Side::Red && typed && stage_.redArrival.delayedShare > 0.0)
    {
        delayed = UniformDraw(random, 0.0, 1.0) < stage_.redArrival.delayedShare;
    }
    for (std::size_t slot = 0; slot < count; ++slot)
    {
        Unit& unit = team.units[slot];
        // Scripted Reds are drawn among the stage's red types; the learned team has its loadout.
        unit.redType = typed ? DrawRedType(random) : -1;
        if (delayed)
        {
            // Only its type, its instant and the seed of its placement are known before it arrives.
            unit.pending = true;
            unit.arrivalSeconds = UniformDraw(random, stage_.redArrival.earliestSeconds, stage_.redArrival.latestSeconds);
            unit.arrivalSeed = static_cast<std::uint32_t>(random());
            continue;
        }
        unit.present = true;
        unit.alive = true;
        shared::aircraft3d::StartCondition const start = side == Side::Red ? DrawRedStart(random, slot) : DrawStart(random, side, slot);
        Equip(side, slot, start);
    }
    // One leader draw per possible patrol, whatever the team size.
    std::array<double, MaximumPatrols> leaderDraws{};
    for (double& draw : leaderDraws)
    {
        draw = UniformDraw(random, 0.0, 1.0);
    }
    // A patrol mission draws its racetracks after the team's other draws, and only it: every
    // other mission keeps the configured racetracks and the episodes of its seeds.
    std::array<Racetrack, MaximumPatrols> racetracks = state_.mission == Mission::Patrol
        ? DrawRacetracks(random, settings_->arena.patrol, state_.arena, side)
        : ConfiguredRacetracks(settings_->arena.patrol, state_.arena, side);
    for (Racetrack& racetrack : racetracks)
    {
        racetrack.center = TurnedPoint(racetrack.center, state_.layoutTurns);
        racetrack.heading = TurnedHeading(racetrack.heading, state_.layoutTurns);
    }
    // The learned team flies one patrol; so does a frozen copy of it playing the Reds.
    team.patrolSize = side == Side::Blue || state_.frozenOpponent ? BluePatrolSize : PatrolSize;
    FormPatrols(team, racetracks, leaderDraws);
    if (delayed)
    {
        // No pending Red leads: its patrol waits for the first one to arrive (AdmitArrival).
        PromoteLeaders(team);
    }
}

void Game::AdmitArrivals()
{
    // Without a living Blue the episode ends at this step (defeat): nobody is left to meet.
    if (LivingCount(state_.TeamOf(Side::Blue)) == 0)
    {
        return;
    }
    Team& reds = state_.TeamOf(Side::Red);
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Unit const& unit = reds.units[slot];
        if (!unit.pending || state_.seconds < unit.arrivalSeconds - ArrivalTolerance)
        {
            continue;
        }
        // Its own generator, seeded at the episode's start: the episode's generator is not
        // touched during the episode, so the following episodes do not depend on whether or when
        // this Red arrived. The same seed and the same game at this instant (the Blues' places
        // depend on their commands) give the same placement, however many redraws it takes.
        std::mt19937 random(unit.arrivalSeed);
        // Placed among the aircraft of this instant, with the stage's starts, then in the game.
        AdmitArrival(reds, slot);
        Equip(Side::Red, slot, DrawRedStart(random, slot));
    }
}

void Game::Reset(std::mt19937& random, bool frozenReds)
{
    // Nothing of the last episode survives: bullets, missiles, losses and counters start empty.
    state_ = GameState{};
    state_.arena = MakeArena(settings_->arena, stage_.arenaSide);
    state_.arena.walls = stage_.walls;
    state_.mission = stage_.mission;
    state_.assistedGuns = stage_.gunAssist;
    state_.assistedMissiles = stage_.missileAssist;
    state_.limitSeconds = stage_.maximumSeconds;
    state_.frozenOpponent = frozenReds;
    // The quarter turn is the episode's first draw, and only a stage that asks for it draws it.
    if (stage_.rotateLayout)
    {
        state_.layoutTurns = static_cast<std::uint8_t>(std::min(UniformDraw(random, 0.0, 4.0), 3.0));
    }
    // Against scripted Reds only the Blues have an objective, and the zones are hostile to
    // them. In self-play the game is the same for both camps, by the half turn.
    if (stage_.objective)
    {
        state_.objectives[TeamIndex(Side::Blue)] = {true, TurnedObjective(MakeObjective(settings_->arena.objective, state_.arena, Side::Blue))};
        if (frozenReds)
        {
            state_.objectives[TeamIndex(Side::Red)] = {true, TurnedObjective(MakeObjective(settings_->arena.objective, state_.arena, Side::Red))};
        }
    }
    for (std::size_t place = 0; place < stage_.hostileZones; ++place)
    {
        shared::world3d::CylinderZone const zone = TurnedZone(MakeHostileZone(settings_->arena.hostileZones, state_.arena, place));
        state_.zones[state_.zoneCount++] = zone;
        if (frozenReds)
        {
            state_.zones[state_.zoneCount++] = shared::world3d::MirroredZone(zone);
        }
    }
    // Blues first: the Reds' starts are drawn relative to the Blues already placed.
    StartTeam(random, Side::Blue, stage_.blue, false);
    StartTeam(random, Side::Red, stage_.red, !frozenReds);
}

shared::world3d::GroundObjective Game::TurnedObjective(shared::world3d::GroundObjective objective) const noexcept
{
    objective.position = TurnedPoint(objective.position, state_.layoutTurns);
    return objective;
}

shared::world3d::CylinderZone Game::TurnedZone(shared::world3d::CylinderZone zone) const noexcept
{
    Vec3 const centre = TurnedPoint(Vec3{zone.north, zone.east, 0.0}, state_.layoutTurns);
    zone.north = centre.x;
    zone.east = centre.y;
    return zone;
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
        // The previous action is kept for what reads the change of the commands.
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
    // The controls approach the pilot's action by a first-order filter, x += g (target - x)
    // with g = 1 - exp(-dt / tau), tau = control.filter_seconds: no instant jump of a control.
    // Every aircraft moves before any hit, collision or limit is tested, so that all tests of a
    // substep compare positions of the same instant.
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
            FilterControls(unit.controls, ControlsOfAction(unit.action, type, arena.control, unit.flight.altitude), gain);
            unit.flight = flying_[TeamIndex(side)][slot]->Advance(unit.controls);
        }
    }
    // Weapons at the physics rate, so that a fast projectile does not jump over its target.
    // A unit lost to a hit is no longer in the collision or limit tests that follow.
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
    // Zone wear first: it can still take a leader out. The succession comes next, so that
    // TrackLaps only samples living leaders; a new leader starts its lap from this sample.
    ApplyZoneHazards(state_, side, arena.hostileZones.damageInterval, step);
    PromoteLeaders(team);
    TrackLaps(team, arena.patrol);
}

void Game::Step(TeamCommands const& blue, TeamCommands const& red)
{
    ArenaSettings const& arena = settings_->arena;
    // Events describe one step only: the rewards read them on the state after the step.
    for (Team& team : state_.teams)
    {
        team.lossesThisStep = 0;
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            team.units[slot].events = UnitStepEvents{};
        }
    }
    // Shots and launches leave from the state the pilots were shown, before anything moves.
    // Taking a command moves and harms nobody, so neither camp gains from being taken first.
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
    // A Red arrives once the step is closed: the next observation shows it, the outcome counts it.
    // It is not subject to the hits, limits or zones of the step it did not fly. The outcome
    // comes last, when every loss and arrival of the step is known.
    AdmitArrivals();
    DecideOutcome(state_, arena.patrol);
}

} // namespace ppo::examples::cloudbreak
