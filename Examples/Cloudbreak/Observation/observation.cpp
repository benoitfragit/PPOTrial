/**
 * @file Examples/Cloudbreak/Observation/observation.cpp
 * @brief Fills the observation groups of task.json for one unit.
 */
#include "observation.hpp"

#include "combat_rules.hpp"
#include "flight_laws.hpp"

#include "cloudbreak_layout.hpp"
#include "obsnorm.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppo::examples::cloudbreak {
namespace {

using Layout = task::TaskLayout::Observation;
using shared::math3d::Rotation;
using shared::obsnorm::Domain;

/** @brief Climb-angle error (radians) and airspeed error (m/s) of the goal observed as 1, softly saturated beyond. */
constexpr double GoalClimbScale = 0.35;
constexpr double GoalAirspeedScale = 30.0;

/** @brief Writes the named features of one observation, group by group. */
class FeatureWriter final
{
public:
    explicit FeatureWriter(float* observation) noexcept : observation_(observation) {}

    /** @brief Sets feature `feature` of plain group `Group`. */
    template<typename Group>
    void Set(typename Group::Feature feature, double value) const noexcept
    {
        observation_[Group::Offset + static_cast<std::size_t>(feature)] = static_cast<float>(value);
    }

    /** @brief Sets three consecutive features of `Group`, starting at `first`. */
    template<typename Group>
    void SetVector(typename Group::Feature first, Vec3 value) const noexcept
    {
        std::size_t const index = Group::Offset + static_cast<std::size_t>(first);
        observation_[index] = static_cast<float>(value.x);
        observation_[index + 1] = static_cast<float>(value.y);
        observation_[index + 2] = static_cast<float>(value.z);
    }

private:
    float* observation_;
};

/** @brief A signed quantity brought to about [-1, 1] by its scale, softly saturated. */
double Scaled(double value, double scale) noexcept
{
    return shared::obsnorm::SoftSaturate(value / scale);
}

Vec3 ScaledVector(Vec3 value, double scale) noexcept
{
    return {Scaled(value.x, scale), Scaled(value.y, scale), Scaled(value.z, scale)};
}

double DamageShare(Unit const& unit) noexcept
{
    if (unit.maximumHitPoints <= 0)
    {
        return 0.0;
    }
    return 1.0 - static_cast<double>(unit.hitPoints) / static_cast<double>(unit.maximumHitPoints);
}

/** @brief The observing unit, with what every group needs of it. */
struct Viewer final
{
    GameState const& state;
    Team const& team;
    Unit const& unit;
    Side side;
    std::size_t slot;
    Rotation rotation;

    /** @brief A world offset from the viewer, in its body axes. */
    Vec3 ToBody(Vec3 worldOffset) const noexcept { return rotation.ToBody(worldOffset); }
};

void WriteFlight(Viewer const& viewer, AircraftType const& type, FeatureWriter const& writer) noexcept
{
    shared::aircraft3d::AircraftState const& flight = viewer.unit.flight;
    FlightDomains const& domains = type.domains;
    writer.Set<Layout::Flight>(Layout::Flight::Feature::Airspeed, shared::obsnorm::Observe(flight.airspeed, domains.airspeed));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::Altitude, shared::obsnorm::Observe(flight.position.z, domains.altitude));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::AngleOfAttack, shared::obsnorm::Observe(flight.angleOfAttack, domains.angleOfAttack));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::Sideslip, shared::obsnorm::Observe(flight.sideslip, domains.sideslip));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::LoadFactor, shared::obsnorm::Observe(flight.loadFactor, domains.loadFactor));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::RollRate, shared::obsnorm::Observe(flight.rollRate, domains.rollRate));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::PitchRate, shared::obsnorm::Observe(flight.pitchRate, domains.pitchRate));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::YawRate, shared::obsnorm::Observe(flight.yawRate, domains.yawRate));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::Throttle, shared::obsnorm::Observe(flight.throttle, domains.throttle));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::RollSin, std::sin(flight.attitude.roll));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::RollCos, std::cos(flight.attitude.roll));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::PitchSin, std::sin(flight.attitude.pitch));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::PitchCos, std::cos(flight.attitude.pitch));
    // Heading and place in the arena are absolute: expressed in the viewer's camp layout.
    double const heading = shared::world3d::HeadingForSide(flight.attitude.heading, viewer.side);
    writer.Set<Layout::Flight>(Layout::Flight::Feature::HeadingSin, std::sin(heading));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::HeadingCos, std::cos(heading));
    writer.SetVector<Layout::Flight>(Layout::Flight::Feature::VelocityForward, ScaledVector(viewer.ToBody(flight.velocity), domains.airspeed.maximum));
    Vec3 const place = shared::world3d::PlaceForSide(flight.position, viewer.side);
    writer.Set<Layout::Flight>(Layout::Flight::Feature::North, Scaled(place.x, viewer.state.arena.halfNorth));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::East, Scaled(place.y, viewer.state.arena.halfEast));
}

/** @brief Share of the interval between two shots still to wait before the unit's gun can fire: 0 when ready. */
double Cooldown(Unit const& unit, shared::ballistics::GunSettings const& gun) noexcept
{
    return 1.0 - std::clamp(unit.gun.sinceShot / gun.shotInterval, 0.0, 1.0);
}

void WriteSelf(Viewer const& viewer, shared::ballistics::GunSettings const& gun, FeatureWriter const& writer) noexcept
{
    writer.Set<Layout::Self>(Layout::Self::Feature::Damage, DamageShare(viewer.unit));
    writer.Set<Layout::Self>(Layout::Self::Feature::Ammunition,
        static_cast<double>(viewer.unit.gun.rounds) / static_cast<double>(gun.rounds));
    writer.Set<Layout::Self>(Layout::Self::Feature::Cooldown, Cooldown(viewer.unit, gun));
    // The goal its pilot flies (the copilot's last decision), as errors of the current flight.
    FlightGoal const& goal = viewer.unit.goal;
    shared::aircraft3d::AircraftState const& flight = viewer.unit.flight;
    double const turn = shared::math3d::WrapAngle(goal.heading - flight.attitude.heading);
    writer.Set<Layout::Self>(Layout::Self::Feature::GoalHeadingSin, std::sin(turn));
    writer.Set<Layout::Self>(Layout::Self::Feature::GoalHeadingCos, std::cos(turn));
    writer.Set<Layout::Self>(Layout::Self::Feature::GoalClimbError,
        shared::obsnorm::SoftSaturate((goal.climbAngle - ClimbAngle(flight)) / GoalClimbScale));
    writer.Set<Layout::Self>(Layout::Self::Feature::GoalAirspeedError,
        shared::obsnorm::SoftSaturate((goal.airspeed - flight.airspeed) / GoalAirspeedScale));
    writer.Set<Layout::Self>(Layout::Self::Feature::FireAvailable, FireAvailable(viewer.state, viewer.side, viewer.slot) ? 1.0 : 0.0);
}

/** @brief Presence and mode of the team's other patrols, in patrol order. */
void WriteOtherPatrols(Viewer const& viewer, FeatureWriter const& writer) noexcept
{
    using Feature = Layout::Patrol::Feature;
    constexpr std::array<Feature, 2> Present{Feature::OtherPatrol1Present, Feature::OtherPatrol2Present};
    constexpr std::array<Feature, 2> Engaged{Feature::OtherPatrol1Engaged, Feature::OtherPatrol2Engaged};
    std::size_t written = 0;
    for (std::size_t patrol = 0; patrol < MaximumPatrols && written < Present.size(); ++patrol)
    {
        if (patrol == viewer.unit.patrol)
        {
            continue;
        }
        Patrol const& other = viewer.team.patrols[patrol];
        bool const active = other.present && other.leader >= 0;
        writer.Set<Layout::Patrol>(Present[written], active ? 1.0 : 0.0);
        writer.Set<Layout::Patrol>(Engaged[written], active && other.mode == PatrolMode::Engaged ? 1.0 : 0.0);
        ++written;
    }
}

void WritePatrol(Viewer const& viewer, GameSettings const& settings, FeatureWriter const& writer) noexcept
{
    PatrolSettings const& rules = settings.arena.patrol;
    ObservationScales const& scales = settings.arena.observation;
    Patrol const& patrol = viewer.team.patrols[viewer.unit.patrol];
    bool const leader = viewer.unit.role == Role::Leader;
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::Leader, leader ? 1.0 : 0.0);
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::Wingman, leader ? 0.0 : 1.0);
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::PatrolIndex,
        static_cast<double>(viewer.unit.patrol) / static_cast<double>(PatrolCount(MaximumBlues) - 1));
    TrackProjection const projection = ProjectOnTrack(patrol.track, viewer.unit.flight.position);
    writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::TrackOffsetForward,
        ScaledVector(viewer.ToBody(projection.nearest - viewer.unit.flight.position), scales.trackOffset));
    writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::TrackTangentForward, viewer.ToBody(projection.tangent));
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::LapProgress, LapShare(patrol.lap, rules.lap));
    std::optional<Vec3> const place = WedgePlace(viewer.team, viewer.slot, rules);
    if (place)
    {
        writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::SlotOffsetForward,
            ScaledVector(viewer.ToBody(*place - viewer.unit.flight.position), scales.wedgeOffset));
        writer.Set<Layout::Patrol>(Layout::Patrol::Feature::SlotValid, 1.0);
    }
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::Engaged, patrol.mode == PatrolMode::Engaged ? 1.0 : 0.0);
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::EngageAvailable, EngageAvailable(viewer.state, viewer.side, viewer.slot, rules) ? 1.0 : 0.0);
    if (rules.engageHysteresis > 0.0)
    {
        writer.Set<Layout::Patrol>(Layout::Patrol::Feature::EngageWait,
            EngageWait(viewer.state, viewer.side, viewer.slot, rules) / rules.engageHysteresis);
    }
    WriteOtherPatrols(viewer, writer);
}

void WriteClockAndTeam(Viewer const& viewer, FeatureWriter const& writer) noexcept
{
    if (viewer.state.limitSeconds > 0.0)
    {
        writer.Set<Layout::Clock>(Layout::Clock::Feature::TimeRemaining,
            std::max(0.0, viewer.state.limitSeconds - viewer.state.seconds) / viewer.state.limitSeconds);
    }
    std::size_t const livingMates = LivingCount(viewer.team) - 1;
    writer.Set<Layout::Team>(Layout::Team::Feature::MatesAlive, static_cast<double>(livingMates) / static_cast<double>(Layout::Mates::Capacity));
    Team const& enemies = viewer.state.TeamOf(shared::world3d::Opponent(viewer.side));
    writer.Set<Layout::Team>(Layout::Team::Feature::EnemiesAlive,
        static_cast<double>(LivingCount(enemies)) / static_cast<double>(Layout::Enemies::Capacity));
}

/** @brief The living teammates, one entity each, in slot order; lost ones are left masked. */
void WriteMates(Viewer const& viewer, ObservationScales const& scales, float* observation) noexcept
{
    using Feature = Layout::Mates::Feature;
    std::size_t entity = 0;
    for (std::size_t slot = 0; slot < viewer.team.count && entity < Layout::Mates::Capacity; ++slot)
    {
        if (slot == viewer.slot)
        {
            continue;
        }
        Unit const& mate = viewer.team.units[slot];
        float* const features = observation + Layout::Mates::Offset + entity * Layout::Mates::Features;
        ++entity;
        if (!mate.alive)
        {
            continue;
        }
        Vec3 const position =
            ScaledVector(viewer.ToBody(mate.flight.position - viewer.unit.flight.position), scales.relativePosition);
        Vec3 const velocity =
            ScaledVector(viewer.ToBody(mate.flight.velocity - viewer.unit.flight.velocity), scales.relativeVelocity);
        auto const set = [features](Feature feature, double value) {
            features[static_cast<std::size_t>(feature)] = static_cast<float>(value);
        };
        set(Feature::Forward, position.x);
        set(Feature::Right, position.y);
        set(Feature::Up, position.z);
        set(Feature::VelocityForward, velocity.x);
        set(Feature::VelocityRight, velocity.y);
        set(Feature::VelocityUp, velocity.z);
        set(Feature::Damage, DamageShare(mate));
        set(Feature::SamePatrol, mate.patrol == viewer.unit.patrol ? 1.0 : 0.0);
        set(Feature::Leader, mate.role == Role::Leader ? 1.0 : 0.0);
        set(Feature::Present, 1.0);
    }
}

/**
 * @brief The living enemies, one entity each, in slot order; lost ones are left masked.
 * @details Perfect information at any distance: place and velocity relative to the viewer,
 * damage, where the enemy stands in the reach of the viewer's own gun, whether it fires,
 * where its nose points in the viewer's axes, and its aspect: the cosine of the angle
 * between its nose and the line from the viewer to it, 1 when the viewer is in its six
 * o'clock, -1 when it faces the viewer. Nothing about the enemy's own gun or type; bullets
 * are never observed.
 */
void WriteEnemies(Viewer const& viewer, GameSettings const& settings, float* observation) noexcept
{
    using Feature = Layout::Enemies::Feature;
    ObservationScales const& scales = settings.arena.observation;
    Team const& enemies = viewer.state.TeamOf(shared::world3d::Opponent(viewer.side));
    for (std::size_t slot = 0; slot < std::min(enemies.count, std::size_t{Layout::Enemies::Capacity}); ++slot)
    {
        Unit const& enemy = enemies.units[slot];
        if (!enemy.alive)
        {
            continue;
        }
        float* const features = observation + Layout::Enemies::Offset + slot * Layout::Enemies::Features;
        Vec3 const position =
            ScaledVector(viewer.ToBody(enemy.flight.position - viewer.unit.flight.position), scales.relativePosition);
        Vec3 const velocity =
            ScaledVector(viewer.ToBody(enemy.flight.velocity - viewer.unit.flight.velocity), scales.relativeVelocity);
        auto const set = [features](Feature feature, double value) {
            features[static_cast<std::size_t>(feature)] = static_cast<float>(value);
        };
        set(Feature::Forward, position.x);
        set(Feature::Right, position.y);
        set(Feature::Up, position.z);
        set(Feature::VelocityForward, velocity.x);
        set(Feature::VelocityRight, velocity.y);
        set(Feature::VelocityUp, velocity.z);
        set(Feature::Damage, DamageShare(enemy));
        // Reach of the viewer's gun: -1 at the arming distance, +1 at the lethal range, softly beyond.
        set(Feature::Range, shared::obsnorm::SoftSaturate(2.0 * GunReach(settings, viewer.unit, enemy.flight.position) - 1.0));
        set(Feature::Firing, enemy.events.fired ? 1.0 : 0.0);
        set(Feature::SinceShot, Scaled(enemy.gun.sinceShot, scales.shotMemory));
        Vec3 const worldNose = Rotation(enemy.flight.attitude).Forward();
        Vec3 const nose = viewer.ToBody(worldNose);
        set(Feature::NoseForward, nose.x);
        set(Feature::NoseRight, nose.y);
        set(Feature::NoseUp, nose.z);
        Vec3 const line = enemy.flight.position - viewer.unit.flight.position;
        double const distance = shared::math3d::Norm(line);
        // Two aircraft at the same place have no line between them: the aspect is then neutral.
        set(Feature::Aspect, distance > 0.0 ? std::clamp(shared::math3d::Dot(worldNose, line) / distance, -1.0, 1.0) : 0.0);
        set(Feature::Present, 1.0);
    }
}

/**
 * @brief The ground objectives: the viewer's own first, then the enemy's; an objective the
 *        stage does not have is left masked.
 */
void WriteObjectives(Viewer const& viewer, ObservationScales const& scales, float* observation) noexcept
{
    using Feature = Layout::Objectives::Feature;
    std::array<Side, 2> const order{viewer.side, shared::world3d::Opponent(viewer.side)};
    for (std::size_t entity = 0; entity < order.size(); ++entity)
    {
        Objective const& objective = viewer.state.objectives[TeamIndex(order[entity])];
        if (!objective.present)
        {
            continue;
        }
        float* const features = observation + Layout::Objectives::Offset + entity * Layout::Objectives::Features;
        Vec3 const position =
            ScaledVector(viewer.ToBody(objective.target.position - viewer.unit.flight.position), scales.relativePosition);
        auto const set = [features](Feature feature, double value) {
            features[static_cast<std::size_t>(feature)] = static_cast<float>(value);
        };
        set(Feature::Forward, position.x);
        set(Feature::Right, position.y);
        set(Feature::Up, position.z);
        set(Feature::Damage, shared::world3d::DamageShare(objective.target));
        set(Feature::Mine, entity == 0 ? 1.0 : 0.0);
        set(Feature::Present, 1.0);
    }
}

/** @brief How far the viewer's gun reaches along its nose now, as a share of the longest range of its weapon. */
void WriteGun(Viewer const& viewer, Weapon const& weapon, FeatureWriter const& writer) noexcept
{
    Vec3 const nose = viewer.rotation.Forward();
    double const range = weapon.range->MaximumRange(viewer.unit.flight.airspeed, shared::math3d::ElevationOf(nose),
        viewer.unit.flight.airDensity);
    writer.Set<Layout::Gun>(Layout::Gun::Feature::NoseRange, range / weapon.range->LongestRange());
}

} // namespace

std::size_t ObservationSize() noexcept
{
    return Layout::Size;
}

Observer::Observer(std::shared_ptr<GameSettings const> settings)
    : settings_(std::move(settings)), lidar_(settings_->arena.lidar.lidar)
{
    if (lidar_.RayCount() != Layout::Lidar::Size)
    {
        throw std::invalid_argument("arena.json: lidar: " + std::to_string(lidar_.RayCount())
            + " rays, but task.json declares " + std::to_string(Layout::Lidar::Size)
            + " (azimuth_rays x elevation_rays must match observation.lidar)");
    }
}

void Observer::ScanLidar(GameState const& state, Side side, std::size_t slot, float* ranges) const noexcept
{
    Team const& team = state.TeamOf(side);
    Unit const& unit = team.units[slot];
    std::array<shared::sensors3d::LidarSphere, TeamCapacity> mates{};
    std::size_t mateCount = 0;
    for (std::size_t other = 0; other < team.count; ++other)
    {
        if (other != slot && team.units[other].alive)
        {
            mates[mateCount++] = {team.units[other].flight.position, settings_->arena.lidar.mateEnvelope};
        }
    }
    // The zones hostile to the unit's camp: the others are open sky for it.
    std::array<shared::world3d::CylinderZone, MaximumZones> hostile{};
    std::size_t hostileCount = 0;
    for (std::size_t index = 0; index < state.zoneCount; ++index)
    {
        if (state.zones[index].hostileTo == side)
        {
            hostile[hostileCount++] = state.zones[index];
        }
    }
    shared::sensors3d::LidarScene scene{};
    scene.arena = state.arena;
    scene.zones = hostile.data();
    scene.zoneCount = hostileCount;
    scene.spheres = mates.data();
    scene.sphereCount = mateCount;
    lidar_.Scan(unit.flight.position, Rotation(unit.flight.attitude), scene, ranges);
}

void Observer::Observe(GameState const& state, Side side, std::size_t slot, float* observation) const noexcept
{
    std::fill(observation, observation + Layout::Size, 0.0F);
    Team const& team = state.TeamOf(side);
    if (slot >= team.count || !team.units[slot].alive)
    {
        return;
    }
    Viewer const viewer{state, team, team.units[slot], side, slot, Rotation(team.units[slot].flight.attitude)};
    FeatureWriter const writer(observation);
    Loadout const& loadout = LoadoutOf(*settings_, viewer.unit);
    WriteFlight(viewer, loadout.aircraft, writer);
    WriteSelf(viewer, loadout.weapon.gun, writer);
    WritePatrol(viewer, *settings_, writer);
    WriteClockAndTeam(viewer, writer);
    WriteMates(viewer, settings_->arena.observation, observation);
    WriteEnemies(viewer, *settings_, observation);
    WriteGun(viewer, loadout.weapon, writer);
    WriteObjectives(viewer, settings_->arena.observation, observation);
    ScanLidar(state, side, slot, observation + Layout::Lidar::Offset);
}

} // namespace ppo::examples::cloudbreak
