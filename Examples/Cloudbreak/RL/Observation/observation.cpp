// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Observation/observation.cpp
 * @brief Fills the observation groups of task.json for one unit.
 * @details One function per group. Observe first sets every value to 0, so that a group writes
 * only what exists: an absent entity, an unknown place or a stage without objective stays at 0,
 * its `present` or `valid` flag included. Apart from flags and shares, a quantity follows one of four rules:
 *
 * - a quantity of the flight: centred on the domain of the aircraft type (obsnorm::Observe);
 * - a signed error or a velocity: divided by a scale, softly saturated (Scaled);
 * - the place of something: exact direction, compressed distance (RangedVector);
 * - an angle that turns all the way round: its sine and its cosine.
 */
#include "observation.hpp"

#include "combat_rules.hpp"
#include "flight_laws.hpp"
#include "missile_rules.hpp"

#include "cloudbreak_layout.hpp"
#include "obsnorm.hpp"
#include "rules.hpp"
#include "threat.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppo::examples::cloudbreak {
namespace {

/** @brief Offsets, sizes and names generated from task.json. */
using Layout = task::TaskLayout::Observation;
using shared::math3d::Rotation;
using shared::obsnorm::Domain;

/** @brief Climb angle, or error of the climb goal, observed as 1, in radians; softly saturated beyond. */
constexpr double GoalClimbScale = 0.35;
/** @brief Error of the airspeed goal observed as 1, in m/s; softly saturated beyond. */
constexpr double GoalAirspeedScale = 60.0;

/**
 * @brief Writes the named features of one observation, group by group.
 * @details The group is a type and the feature one of its own names: a value cannot be written
 *          in another group by mistake, and a feature renamed in task.json stops the build.
 */
class FeatureWriter final
{
public:
    /** @brief Writes in `observation`, which must outlive the writer. */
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
    /** @brief First value of the observation. */
    float* observation_;
};

/** @brief A signed quantity brought to about [-1, 1] by its scale, softly saturated. */
double Scaled(double value, double scale) noexcept
{
    return shared::obsnorm::SoftSaturate(value / scale);
}

/** @brief Scaled, axis by axis: for velocities, whose size stays about that of the scale. */
Vec3 ScaledVector(Vec3 value, double scale) noexcept
{
    return {Scaled(value.x, scale), Scaled(value.y, scale), Scaled(value.z, scale)};
}

/**
 * @brief A range in scales, compressed without ever saturating: unchanged up to 1, then
 *        1 + ln(range), continuous in value and slope at 1. Two far ranges stay distinct.
 */
double CompressedRange(double range) noexcept
{
    return range <= 1.0 ? range : 1.0 + std::log(range);
}

/**
 * @brief The place of something relative to the viewer: its direction kept exactly, its
 *        distance in scales compressed by CompressedRange.
 * @details Scaling each axis apart would bend the bearing of a far object towards the
 * diagonals and make far distances alike; the norm is compressed instead (decision 168: two
 * enemies on nearby bearings, far away, used to be read as one).
 */
Vec3 RangedVector(Vec3 offset, double scale) noexcept
{
    double const distance = shared::math3d::Norm(offset);
    if (distance <= 0.0)
    {
        return {0.0, 0.0, 0.0};
    }
    double const factor = CompressedRange(distance / scale) / distance;
    return {offset.x * factor, offset.y * factor, offset.z * factor};
}

/** @brief Share of its hit points the unit has lost, in [0, 1]. */
double DamageShare(Unit const& unit) noexcept
{
    if (unit.maximumHitPoints <= 0)
    {
        return 0.0;
    }
    return 1.0 - static_cast<double>(unit.hitPoints) / static_cast<double>(unit.maximumHitPoints);
}

/**
 * @brief The frame the copilot observes in: level, along the aircraft's heading (forward and
 *        right horizontal, up vertical), whatever its bank and pitch.
 * @details The copilot does not fly the aircraft: it observes no attitude, so the offsets it
 * reads must not turn with the bank. At 45 degrees of bank, the body axes would put 71 % of a
 * sideways offset in "up", and the network could not tell why (decision 145).
 */
Rotation HeadingFrame(shared::math3d::Attitude const& attitude) noexcept
{
    return Rotation(shared::math3d::Attitude{0.0, 0.0, attitude.heading});
}

/** @brief The observing unit, with what every group needs of it. */
struct Viewer final
{
    /** @brief The game. */
    GameState const& state;
    /** @brief The viewer's team. */
    Team const& team;
    /** @brief The viewer itself, living. */
    Unit const& unit;
    /** @brief The viewer's camp. */
    Side side;
    /** @brief The viewer's place in its team. */
    std::size_t slot;
    /** @brief The viewer's heading frame. */
    Rotation rotation;

    /** @brief A world offset from the viewer, in its heading frame (HeadingFrame). */
    Vec3 ToFrame(Vec3 worldOffset) const noexcept { return rotation.ToBody(worldOffset); }
};

/** @brief Group "flight": the viewer's own motion and its place in the arena. */
void WriteFlight(Viewer const& viewer, AircraftType const& type, FeatureWriter const& writer) noexcept
{
    shared::aircraft3d::AircraftState const& flight = viewer.unit.flight;
    FlightDomains const& domains = type.domains;
    writer.Set<Layout::Flight>(Layout::Flight::Feature::Airspeed, shared::obsnorm::Observe(flight.airspeed, domains.airspeed));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::Altitude, shared::obsnorm::Observe(flight.altitude, domains.altitude));
    // The copilot gives goals and never flies: its flight is speed, height, climb, heading and place.
    writer.Set<Layout::Flight>(Layout::Flight::Feature::ClimbAngle, shared::obsnorm::SoftSaturate(ClimbAngle(flight) / GoalClimbScale));
    // Heading and place in the arena are absolute: expressed in the viewer's camp layout.
    double const heading = shared::world3d::HeadingForSide(flight.attitude.heading, viewer.side);
    writer.Set<Layout::Flight>(Layout::Flight::Feature::HeadingSin, std::sin(heading));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::HeadingCos, std::cos(heading));
    Vec3 const place = shared::world3d::PlaceForSide(flight.position, viewer.side);
    writer.Set<Layout::Flight>(Layout::Flight::Feature::North, Scaled(place.x, viewer.state.arena.halfNorth));
    writer.Set<Layout::Flight>(Layout::Flight::Feature::East, Scaled(place.y, viewer.state.arena.halfEast));
}

/** @brief Share of its missiles the unit still carries; 0 for a loadout without missiles. */
double MissilesLeft(Unit const& unit, MissileType const& missile) noexcept
{
    if (!missile.Carried())
    {
        return 0.0;
    }
    return static_cast<double>(unit.missiles) / static_cast<double>(missile.rounds);
}

/**
 * @brief Group "self": damage, the goal in progress, missiles.
 * @details The goal is what the copilot itself asked last. Shown as what is left to do, it
 *          tells how the pilot is getting on with it before the next one is given.
 *
 *          `missile_available` is more than information: the network uses it as the mask of the
 *          launch action. At 0 the launch is not drawn, and it adds nothing to the probability
 *          of the action or to the entropy: the policy learns nothing from a trigger that had
 *          no effect (decisions 101, 104, 145).
 */
void WriteSelf(Viewer const& viewer, Loadout const& loadout, GameSettings const& settings,
    FeatureWriter const& writer) noexcept
{
    writer.Set<Layout::Self>(Layout::Self::Feature::Damage, DamageShare(viewer.unit));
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
    writer.Set<Layout::Self>(Layout::Self::Feature::Missiles, MissilesLeft(viewer.unit, loadout.missile));
    writer.Set<Layout::Self>(Layout::Self::Feature::MissileAvailable,
        MissileAvailable(viewer.state, viewer.side, viewer.slot, settings) ? 1.0 : 0.0);
    // The warning tells that an enemy missile chases the unit, not where it is: it is time to turn hard.
    writer.Set<Layout::Self>(Layout::Self::Feature::MissileWarning,
        MissileThreat(viewer.state, viewer.side, viewer.slot) != NoMissileTarget ? 1.0 : 0.0);
}

/**
 * @brief Presence of the team's other patrols, in patrol order.
 * @details A learned team flies as one patrol (BluePatrolSize, decision 182), the Blues as a
 *          frozen copy of them: both values are then 0, and so is the patrol index. The
 *          contract keeps them.
 */
void WriteOtherPatrols(Viewer const& viewer, FeatureWriter const& writer) noexcept
{
    using Feature = Layout::Patrol::Feature;
    constexpr std::array<Feature, 2> Present{Feature::OtherPatrol1Present, Feature::OtherPatrol2Present};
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
        ++written;
    }
}

/**
 * @brief Group "patrol": the viewer's role, the racetrack, the lap, its place in the wedge.
 * @details Written in combat too, where the racetrack pays nothing while an enemy is alive: the
 *          place in the wedge is still paid (FormationKeeping).
 */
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
    // The racetrack where it is nearest: how far it is, and which way it goes there.
    TrackProjection const projection = ProjectOnTrack(patrol.track, viewer.unit.flight.position);
    writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::TrackOffsetForward,
        RangedVector(viewer.ToFrame(projection.nearest - viewer.unit.flight.position), scales.trackOffset));
    writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::TrackTangentForward, viewer.ToFrame(projection.tangent));
    writer.Set<Layout::Patrol>(Layout::Patrol::Feature::LapProgress, LapShare(patrol.lap, rules.lap));
    std::optional<Vec3> const place = WedgePlace(viewer.team, viewer.slot, rules);
    if (place)
    {
        writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::SlotOffsetForward,
            RangedVector(viewer.ToFrame(*place - viewer.unit.flight.position), scales.wedgeOffset));
        writer.Set<Layout::Patrol>(Layout::Patrol::Feature::SlotValid, 1.0);
    }
    // The point the unit is paid to fly towards (PatrolTracking, FormationKeeping): ahead on the
    // racetrack for a leader, its wedge place carried ahead for a wingman. Without it the
    // nearest point and the tangent alone do not tell where the lap turns.
    std::optional<Vec3> const guidance = PatrolGuidancePoint(viewer.team, viewer.slot, rules);
    if (guidance)
    {
        writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::GuidanceForward,
            RangedVector(viewer.ToFrame(*guidance - viewer.unit.flight.position), scales.trackOffset));
    }
    // How a wingman's place moves relative to it: zero when it holds its place in a turn too.
    std::optional<Vec3> const placeVelocity = WedgePlaceVelocity(viewer.team, viewer.slot, rules);
    if (placeVelocity)
    {
        writer.SetVector<Layout::Patrol>(Layout::Patrol::Feature::PlaceVelocityForward,
            ScaledVector(viewer.ToFrame(*placeVelocity - viewer.unit.flight.velocity), scales.relativeVelocity));
    }
    WriteOtherPatrols(viewer, writer);
}

/**
 * @brief Risk to the defended objective, independent of the distance between aircraft.
 * @details The highest risk and not the mean: one attacker on the objective is as urgent among
 *          six as alone. It is computed here, enemy by enemy, because the network reads the
 *          enemies through pools: after them, who threatens the objective is mixed with who does
 *          not (decision 186). A close fight far from the base does not raise it (decision 187).
 * @param objective Ground objective of the observing camp.
 * @param enemies Opposing team, including any pending or lost units.
 * @param radius Horizontal threat radius in metres.
 * @return Maximum individual risk in [0, 1], zero without a standing objective or living enemy.
 */
double TeamPressure(Objective const& objective, Team const& enemies, double radius) noexcept
{
    if (!objective.present || !shared::world3d::Alive(objective.target))
    {
        return 0.0;
    }
    double pressure = 0.0;
    for (std::size_t slot = 0; slot < enemies.count && pressure < 1.0; ++slot)
    {
        pressure = std::max(pressure, ObjectiveThreatRisk(enemies.units[slot], objective, radius));
    }
    return pressure;
}

/**
 * @brief Groups "clock" and "team": the time left, who is alive, the threat to the objective.
 * @details The clock is needed because reaching the limit costs the team (Timeout): without it
 *          the same situation would be worth more or less for no visible reason.
 */
void WriteClockAndTeam(Viewer const& viewer, GameSettings const& settings, FeatureWriter const& writer) noexcept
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
    Objective const& objective = viewer.state.objectives[TeamIndex(viewer.side)];
    writer.Set<Layout::Team>(Layout::Team::Feature::Pressure,
        TeamPressure(objective, enemies, settings.arena.objective.threatRadius));
}

/**
 * @brief The living teammates, one entity each, in slot order; lost ones are left masked.
 * @details The viewer is skipped, a lost mate is not: each mate keeps its entity all along the
 *          episode. Velocities are relative too, which makes a collision course readable: a
 *          mate that comes nearer has a velocity opposite to its place.
 */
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
            RangedVector(viewer.ToFrame(mate.flight.position - viewer.unit.flight.position), scales.relativePosition);
        Vec3 const velocity =
            ScaledVector(viewer.ToFrame(mate.flight.velocity - viewer.unit.flight.velocity), scales.relativeVelocity);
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
 * damage, and its aspect: the cosine of the angle between its nose and the line from the
 * viewer to it, 1 when the viewer is in its six o'clock, -1 when it faces the viewer;
 * whether a missile launched now would lock it, and whether a missile of the viewer's team
 * chases it. Nothing about the enemy's type or missiles; missiles are never observed (a
 * missile chasing the viewer sets its warning).
 *
 * The aspect could be worked out from the velocities, but only by joining this group with the
 * viewer's own flight, which the network reads in another block (decision 117). `lockable` and
 * `missile_chasing` say whom a launch would go to, and whether it would be a second missile on
 * the same target: the copilot chooses when to launch, the game chooses the target.
 */
void WriteEnemies(Viewer const& viewer, GameSettings const& settings, float* observation) noexcept
{
    using Feature = Layout::Enemies::Feature;
    ObservationScales const& scales = settings.arena.observation;
    Team const& enemies = viewer.state.TeamOf(shared::world3d::Opponent(viewer.side));
    bool const carriesMissiles = LoadoutOf(settings, viewer.unit).missile.Carried();
    int const lockTarget = carriesMissiles ? LockTarget(viewer.state, viewer.side, viewer.slot, settings) : NoMissileTarget;
    for (std::size_t slot = 0; slot < std::min(enemies.count, std::size_t{Layout::Enemies::Capacity}); ++slot)
    {
        Unit const& enemy = enemies.units[slot];
        if (!enemy.alive)
        {
            continue;
        }
        float* const features = observation + Layout::Enemies::Offset + slot * Layout::Enemies::Features;
        Vec3 const position =
            RangedVector(viewer.ToFrame(enemy.flight.position - viewer.unit.flight.position), scales.relativePosition);
        Vec3 const velocity =
            ScaledVector(viewer.ToFrame(enemy.flight.velocity - viewer.unit.flight.velocity), scales.relativeVelocity);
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
        Vec3 const worldNose = shared::aircraft3d::WorldNose(enemy.flight);
        Vec3 const line = enemy.flight.position - viewer.unit.flight.position;
        double const distance = shared::math3d::Norm(line);
        // Two aircraft at the same place have no line between them: the aspect is then neutral.
        set(Feature::Aspect, distance > 0.0 ? std::clamp(shared::math3d::Dot(worldNose, line) / distance, -1.0, 1.0) : 0.0);
        // The enemy a missile launched now would lock, and whether a missile of the team chases it.
        set(Feature::Lockable, lockTarget == static_cast<int>(slot) ? 1.0 : 0.0);
        set(Feature::MissileChasing, MissileChasing(viewer.state, viewer.side, slot) ? 1.0 : 0.0);
        set(Feature::Present, 1.0);
    }
}

/**
 * @brief The ground objectives: the viewer's own first, then the enemy's; an objective the
 *        stage does not have is left masked. The enemy's is lockable when a missile launched
 *        now would lock it (LockTarget).
 */
void WriteObjectives(Viewer const& viewer, GameSettings const& settings, float* observation) noexcept
{
    using Feature = Layout::Objectives::Feature;
    ObservationScales const& scales = settings.arena.observation;
    bool const carriesMissiles = LoadoutOf(settings, viewer.unit).missile.Carried();
    bool const objectiveLocked = carriesMissiles
        && LockTarget(viewer.state, viewer.side, viewer.slot, settings) == MissileObjectiveTarget;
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
            RangedVector(viewer.ToFrame(objective.target.position - viewer.unit.flight.position), scales.relativePosition);
        auto const set = [features](Feature feature, double value) {
            features[static_cast<std::size_t>(feature)] = static_cast<float>(value);
        };
        set(Feature::Forward, position.x);
        set(Feature::Right, position.y);
        set(Feature::Up, position.z);
        set(Feature::Damage, shared::world3d::DamageShare(objective.target));
        set(Feature::Mine, entity == 0 ? 1.0 : 0.0);
        set(Feature::Lockable, entity == 1 && objectiveLocked ? 1.0 : 0.0);
        set(Feature::Present, 1.0);
    }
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
    // The floor and the ceiling are altitudes; the rays are cast from the world plane, where
    // the aircraft is position.z high: both are moved by the same offset.
    double const worldOffset = unit.flight.position.z - unit.flight.altitude;
    scene.arena.floor += worldOffset;
    scene.arena.ceiling += worldOffset;
    scene.zones = hostile.data();
    scene.zoneCount = hostileCount;
    scene.spheres = mates.data();
    scene.sphereCount = mateCount;
    lidar_.Scan(unit.flight.position, HeadingFrame(unit.flight.attitude), scene, ranges);
}

// The order of the groups does not matter: each writes its own values and reads none of the others'.
void Observer::Observe(GameState const& state, Side side, std::size_t slot, float* observation) const noexcept
{
    std::fill(observation, observation + Layout::Size, 0.0F);
    Team const& team = state.TeamOf(side);
    if (slot >= team.count || !team.units[slot].alive)
    {
        return;
    }
    Viewer const viewer{state, team, team.units[slot], side, slot, HeadingFrame(team.units[slot].flight.attitude)};
    FeatureWriter const writer(observation);
    Loadout const& loadout = LoadoutOf(*settings_, viewer.unit);
    WriteFlight(viewer, loadout.aircraft, writer);
    WriteSelf(viewer, loadout, *settings_, writer);
    WritePatrol(viewer, *settings_, writer);
    WriteClockAndTeam(viewer, *settings_, writer);
    WriteMates(viewer, settings_->arena.observation, observation);
    WriteEnemies(viewer, *settings_, observation);
    WriteObjectives(viewer, *settings_, observation);
    ScanLidar(state, side, slot, observation + Layout::Lidar::Offset);
}

} // namespace ppo::examples::cloudbreak
