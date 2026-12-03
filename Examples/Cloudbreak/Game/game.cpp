/**
 * @file Examples/Cloudbreak/Game/game.cpp
 * @brief Episode start and decision step of a Cloudbreak game.
 */
#include "game.hpp"

#include "config_reader.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief Draws tried for a start before the separation is given up (the arena is then too crowded). */
constexpr int StartAttempts = 200;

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

} // namespace

GameSettings LoadGameSettings(std::filesystem::path const& project)
{
    GameSettings settings{};
    settings.arena = LoadArenaSettings(project);
    settings.blueAircraft = LoadAircraftType(project, settings.arena.blueAircraft);
    // The default stage is checked with the project, not at the first episode.
    StageSettings const stage = ParseStage("default_stage", settings.arena.defaultStage);
    RequireLayoutFits(settings.arena, MakeArena(settings.arena, stage.arenaSide), "arena.json: default_stage");
    return settings;
}

shared::aircraft3d::FlightControls ControlsOfAction(std::array<double, ControlActions> const& action,
    AircraftType const& type, ControlSettings const& settings) noexcept
{
    double const pitch = std::clamp(action[0], -1.0, 1.0);
    double const roll = std::clamp(action[1], -1.0, 1.0);
    double const yaw = std::clamp(action[2], -1.0, 1.0);
    double const power = std::clamp(action[3], -1.0, 1.0);
    shared::aircraft3d::FlightControls controls{};
    controls.pitch = std::clamp(type.trim.pitchControl + pitch, -1.0, 1.0);
    controls.roll = roll;
    controls.yaw = yaw * settings.yawAuthority;
    // Power: 0 is the trim throttle; +1 reaches the model's limit and -1 reaches idle.
    double const room = power >= 0.0 ? type.model.throttleLimit - type.trim.throttle : type.trim.throttle;
    controls.throttle = type.trim.throttle + power * room;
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
    RequireLayoutFits(settings_->arena, MakeArena(settings_->arena, stage.arenaSide),
        "curriculum stage '" + stage.name + "'");
    for (std::size_t slot = 0; slot < stage.blue; ++slot)
    {
        if (!blueAircraft_[slot])
        {
            blueAircraft_[slot] = std::make_unique<shared::aircraft3d::Aircraft>(settings_->blueAircraft.model,
                dataRoot_, settings_->arena.timing.physicsStep);
        }
    }
    stage_ = stage;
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

void Game::StartTeam(std::mt19937& random, Side side, std::size_t count)
{
    Team& team = state_.TeamOf(side);
    team = Team{};
    team.count = count;
    AircraftType const& type = settings_->blueAircraft;
    for (std::size_t slot = 0; slot < count; ++slot)
    {
        Unit& unit = team.units[slot];
        unit.present = true;
        unit.alive = true;
        unit.hitPoints = type.hitPoints;
        unit.maximumHitPoints = type.hitPoints;
        unit.controls = ControlsOfAction({}, type, settings_->arena.control);
        unit.flight = blueAircraft_[slot]->Reset(DrawStart(random, side, slot), type.trim);
    }
    std::array<double, MaximumPatrols> leaderDraws{};
    for (double& draw : leaderDraws)
    {
        draw = UniformDraw(random, 0.0, 1.0);
    }
    FormPatrols(team, side, state_.arena, settings_->arena.patrol, leaderDraws);
}

void Game::Reset(std::mt19937& random)
{
    state_ = GameState{};
    state_.arena = MakeArena(settings_->arena, stage_.arenaSide);
    state_.mission = stage_.mission;
    state_.limitSeconds = stage_.maximumSeconds;
    StartTeam(random, Side::Blue, stage_.blue);
}

void Game::AdvancePhysics()
{
    ArenaSettings const& arena = settings_->arena;
    double const gain = FilterGain(arena.timing.physicsStep, arena.control.filterSeconds);
    Team& blue = state_.TeamOf(Side::Blue);
    for (std::size_t slot = 0; slot < blue.count; ++slot)
    {
        Unit& unit = blue.units[slot];
        if (!unit.alive)
        {
            continue;
        }
        FilterControls(unit.controls, ControlsOfAction(unit.action, settings_->blueAircraft, arena.control), gain);
        unit.flight = blueAircraft_[slot]->Advance(unit.controls);
    }
    ResolveCollisions(state_, arena.collisionDistance);
    ResolveArenaLimits(state_);
}

void Game::Step(TeamCommands const& blue)
{
    ArenaSettings const& arena = settings_->arena;
    Team& team = state_.TeamOf(Side::Blue);
    team.lossesThisStep = 0;
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit& unit = team.units[slot];
        unit.events = UnitStepEvents{};
        if (!unit.alive)
        {
            continue;
        }
        unit.previousAction = unit.action;
        for (std::size_t axis = 0; axis < ControlActions; ++axis)
        {
            unit.action[axis] = std::clamp(blue[slot].controls[axis], -1.0, 1.0);
        }
        ChoosePatrolMode(state_, Side::Blue, slot, blue[slot].engage, arena.patrol);
    }
    for (int substep = 0; substep < arena.timing.substeps; ++substep)
    {
        AdvancePhysics();
    }
    double const step = arena.timing.DecisionStep();
    // Time is a count of steps, not a sum: it does not drift.
    ++state_.steps;
    state_.seconds = static_cast<double>(state_.steps) * step;
    for (Patrol& patrol : team.patrols)
    {
        patrol.modeSeconds += step;
    }
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Unit& unit = team.units[slot];
        if (unit.alive && team.patrols[unit.patrol].mode == PatrolMode::Engaged)
        {
            unit.engagedSeconds += step;
        }
    }
    PromoteLeaders(team);
    TrackLaps(team, arena.patrol);
    DecideOutcome(state_, arena.patrol);
}

} // namespace ppo::examples::cloudbreak
