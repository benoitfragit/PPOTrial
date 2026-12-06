/**
 * @file Examples/Cloudbreak/Rewards/rewards.cpp
 * @brief One function per reward channel, and the table that maps task.json to them.
 */
#include "rewards.hpp"

#include "combat_rules.hpp"
#include "config_reader.hpp"
#include "obsnorm.hpp"
#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ppo::examples::cloudbreak {
namespace {


constexpr char RewardsSchema[] = "cloudbreak.rewards/1";

Unit const& UnitOf(GameState const& state, Side side, std::size_t slot) noexcept
{
    return state.TeamOf(side).units[slot];
}

/** @brief Whether the context's unit acted in the step: it was alive before it. */
bool Acted(RewardContext const& context) noexcept
{
    return UnitOf(context.before, context.side, context.slot).alive;
}

/** @brief Whether the context's unit was lost during the step. */
bool LostNow(RewardContext const& context) noexcept
{
    return Acted(context) && !UnitOf(context.after, context.side, context.slot).alive;
}

/** @brief Whether an episode in this state is over for good (not by the time limit). */
bool Terminal(GameState const& state) noexcept
{
    return state.outcome == Outcome::Defeat || state.outcome == Outcome::MissionSuccess
        || state.outcome == Outcome::Victory;
}

/** @brief How far a value is outside a band, in the band's unit (0 inside). */
double DistanceOutside(double value, shared::obsnorm::Domain band) noexcept
{
    if (value < band.minimum)
    {
        return band.minimum - value;
    }
    if (value > band.maximum)
    {
        return value - band.maximum;
    }
    return 0.0;
}

// ---- Potentials -----------------------------------------------------------------------

/** @brief -min(deviation from the speed and height band, 1). */
double BandPotential(Unit const& unit, RewardSettings const& rewards) noexcept
{
    double const speed = DistanceOutside(unit.flight.airspeed, rewards.airspeedBand) / rewards.airspeedScale;
    double const height = DistanceOutside(unit.flight.position.z, rewards.altitudeBand) / rewards.altitudeScale;
    return -std::min(std::max(speed, height), 1.0);
}

/** @brief Whether the patrol channels apply: the mission has racetracks and the patrol is not engaged. */
bool PatrolChannelsActive(GameState const& state, Patrol const& patrol) noexcept
{
    return state.mission != Mission::Fly && patrol.mode == PatrolMode::Patrol;
}

/**
 * @brief Whether the racetrack pays the leader (PatrolTracking, LapCompleted): only in a
 *        mission with racetracks, while no enemy is alive, before the step and after it. Once an enemy can be fought the
 *        racetrack is no longer the objective, and the step that sees an enemy appear or
 *        fall earns nothing from it.
 */
bool RacetrackRewarded(RewardContext const& context) noexcept
{
    if (context.after.mission == Mission::Fly)
    {
        // A fly mission asks no lap: its racetracks pay nothing.
        return false;
    }
    Side const enemy = shared::world3d::Opponent(context.side);
    return LivingCount(context.before.TeamOf(enemy)) == 0 && LivingCount(context.after.TeamOf(enemy)) == 0;
}

/** @brief Shortest and longest distance at which a shot of the unit, fired now towards a point, harms. */
struct GunSpan final
{
    double shortest{};
    double longest{};
};

GunSpan GunSpanTowards(GameSettings const& game, Unit const& unit, Vec3 line) noexcept
{
    shared::ballistics::RangeTable const& table = *LoadoutOf(game, unit).weapon.range;
    double const shortest = table.MinimumRange();
    double const longest = table.MaximumRange(unit.flight.airspeed, shared::math3d::ElevationOf(line),
        unit.flight.airDensity);
    return {shortest, std::max(longest, shortest)};
}

/**
 * @brief How near the gun's reach an enemy at `distance` is, in [0, 1]: 1 within the reach,
 *        scale / (scale + metres beyond it) farther, and distance / arming distance closer.
 */
double EngagementProximity(double distance, GunSpan span, double scale) noexcept
{
    if (distance < span.shortest)
    {
        return distance / span.shortest;
    }
    if (distance <= span.longest)
    {
        return 1.0;
    }
    return scale / (scale + distance - span.longest);
}

/** @brief Width of the sharp part of the aim, in radians: about the lead error a trained pilot keeps. */
constexpr double AimSharpness = 3.0 * shared::math3d::Pi / 180.0;
/** @brief Share of the aim left to a nose far off the lead point: the rest is earned in its last degrees. */
constexpr double AimFloor = 0.5;

/**
 * @brief Where to point the nose to hit an enemy, seen from the unit: the enemy where it will
 *        be when a round arrives, the round's drop compensated.
 * @details The straight-line guess of a pilot: the round keeps its muzzle speed (it slows,
 * so the true lead is a little larger), the enemy its velocity. Beyond the reach of the gun
 * the flight time stays that of the reach: the lead is continuous and bounded.
 */
Vec3 LeadLine(GameSettings const& game, Unit const& unit, Unit const& enemy, Vec3 const& line, double reach) noexcept
{
    double const flight = std::min(shared::math3d::Norm(line), reach) / LoadoutOf(game, unit).weapon.gun.muzzleSpeed;
    Vec3 lead = line + (enemy.flight.velocity - unit.flight.velocity) * flight;
    lead.z += 0.5 * shared::math3d::StandardGravity * flight * flight;
    return lead;
}

/**
 * @brief How well the nose points at an enemy, in [0, 1]: linear in the angle off the line of
 *        sight (1 on it, 0 behind), times a sharp bonus around the lead point:
 *        AimFloor + (1 - AimFloor) exp(-(angle off the lead / AimSharpness)^2 / 2).
 * @details The linear part guides from any angle; the sharp part makes the last degrees,
 * those that decide a hit, pay most: 3 degrees off the lead keep about 0.8, 6 degrees 0.55,
 * 10 degrees and more about half of the linear part.
 */
double Aim(Vec3 const& nose, Vec3 const& line, Vec3 const& lead) noexcept
{
    auto const angle = [&nose](Vec3 const& towards) {
        double const cosine = std::clamp(shared::math3d::Dot(nose, shared::math3d::Normalized(towards)), -1.0, 1.0);
        return std::acos(cosine);
    };
    double const offLead = angle(lead) / AimSharpness;
    return (1.0 - angle(line) / shared::math3d::Pi) * (AimFloor + (1.0 - AimFloor) * std::exp(-0.5 * offLead * offLead));
}

/**
 * @brief The best firing position the unit holds on a living enemy, minus 1, in [-1, 0]: how
 *        near the reach of its gun the enemy is, times how well its nose points at it (Aim).
 * @details The proximity makes the potential continuous at the edge of the reach. The largest
 * value over the enemies: no target is assigned. 0 without a living enemy.
 */
double EngagementPotential(GameState const& state, Side side, Unit const& unit, GameSettings const& game,
    RewardSettings const& rewards) noexcept
{
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    Vec3 const nose = shared::math3d::Rotation(unit.flight.attitude).Forward();
    double best = 0.0;
    bool anyEnemy = false;
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        Unit const& enemy = enemies.units[slot];
        if (!enemy.alive)
        {
            continue;
        }
        Vec3 const line = enemy.flight.position - unit.flight.position;
        double const distance = shared::math3d::Norm(line);
        GunSpan const span = GunSpanTowards(game, unit, line);
        double const proximity = EngagementProximity(distance, span, rewards.engagementScale);
        Vec3 const lead = LeadLine(game, unit, enemy, line, span.longest);
        best = std::max(best, proximity * Aim(nose, line, lead));
        anyEnemy = true;
    }
    // Non-positive, as the patrol's: the victory (a terminal state) on a firing position gives nothing back.
    return anyEnemy ? best - 1.0 : 0.0;
}

/** @brief Metres a unit still has to close before an enemy is within the reach of its gun; 0 within it. */
double DistanceBeyondReach(GameSettings const& game, Unit const& unit, Unit const& enemy) noexcept
{
    Vec3 const line = enemy.flight.position - unit.flight.position;
    return std::max(0.0, shared::math3d::Norm(line) - GunSpanTowards(game, unit, line).longest);
}

/**
 * @brief Progress of the team towards the living enemies, paid at every step: for each enemy
 *        alive before and after the step, the metres by which the aircraft of the team nearest
 *        to a firing distance came nearer to it by its own flight; the mean over those
 *        enemies, over the engagement scale.
 * @details Two distances closed are compared, and the smaller one is paid: the real one,
 * both aircraft where they are, and the team's own, the enemy held where it was before the
 * step. So the progress of an episode never exceeds the distance really closed (following
 * an enemy at the same distance pays nothing, opening out gives back what closing in paid),
 * and what the enemy closes by itself is not the team's: waiting for a pursuer, or fleeing
 * one that catches up, earns nothing. Nothing more is earned once within the gun's reach. No
 * target is assigned: the aircraft of the team compete to be the nearest, and the same value
 * goes to each of them. 0 without a living enemy.
 */
double PursuitProgress(RewardContext const& context) noexcept
{
    Team const& before = context.before.TeamOf(context.side);
    Team const& after = context.after.TeamOf(context.side);
    Side const enemySide = shared::world3d::Opponent(context.side);
    Team const& enemiesBefore = context.before.TeamOf(enemySide);
    Team const& enemiesAfter = context.after.TeamOf(enemySide);
    double gained = 0.0;
    std::size_t pursued = 0;
    for (std::size_t enemy = 0; enemy < enemiesBefore.count; ++enemy)
    {
        if (!enemiesBefore.units[enemy].alive || !enemiesAfter.units[enemy].alive)
        {
            continue;
        }
        double nearestBefore = std::numeric_limits<double>::infinity();
        double nearestAfter = std::numeric_limits<double>::infinity();
        // The nearest after the step had the enemy not moved: the team's own part of the closing.
        double nearestAfterHeld = std::numeric_limits<double>::infinity();
        for (std::size_t slot = 0; slot < before.count; ++slot)
        {
            // An aircraft counts when it flew the whole step.
            if (!before.units[slot].alive || !after.units[slot].alive)
            {
                continue;
            }
            nearestBefore = std::min(nearestBefore,
                DistanceBeyondReach(context.game, before.units[slot], enemiesBefore.units[enemy]));
            nearestAfter = std::min(nearestAfter,
                DistanceBeyondReach(context.game, after.units[slot], enemiesAfter.units[enemy]));
            nearestAfterHeld = std::min(nearestAfterHeld,
                DistanceBeyondReach(context.game, after.units[slot], enemiesBefore.units[enemy]));
        }
        if (std::isfinite(nearestBefore))
        {
            gained += std::min(nearestBefore - nearestAfter, nearestBefore - nearestAfterHeld);
            ++pursued;
        }
    }
    return pursued == 0 ? 0.0 : gained / (static_cast<double>(pursued) * context.rewards.engagementScale);
}

/** @brief Height of energy of a unit, in metres, its speed and height taken within the band asked of it. */
double BandEnergyHeight(Unit const& unit, RewardSettings const& rewards) noexcept
{
    double const speed = std::clamp(unit.flight.airspeed, rewards.airspeedBand.minimum, rewards.airspeedBand.maximum);
    double const height = std::clamp(unit.flight.position.z, rewards.altitudeBand.minimum, rewards.altitudeBand.maximum);
    return height + speed * speed / (2.0 * shared::math3d::StandardGravity);
}

/**
 * @brief The energy the unit holds over its nearest living enemy, in [-1, 1]: the difference
 *        of their heights of energy (height + speed squared / 2g) over the energy scale.
 * @details Speeds and heights count within the band of SpeedAltitudeBand only: nothing is
 * gained by climbing or accelerating out of it. 0 without a living enemy.
 */
double EnergyPotential(GameState const& state, Side side, Unit const& unit, RewardSettings const& rewards) noexcept
{
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    Unit const* nearest = nullptr;
    double nearestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        Unit const& enemy = enemies.units[slot];
        double const distance = shared::math3d::Distance(enemy.flight.position, unit.flight.position);
        if (enemy.alive && distance < nearestDistance)
        {
            nearest = &enemy;
            nearestDistance = distance;
        }
    }
    if (nearest == nullptr)
    {
        return 0.0;
    }
    double const advantage = BandEnergyHeight(unit, rewards) - BandEnergyHeight(*nearest, rewards);
    return std::clamp(advantage / rewards.energyScale, -1.0, 1.0);
}

/** @brief gamma Phi(after) - Phi(before) of a potential channel for the context's unit. */
double Shaping(Channel channel, RewardContext const& context) noexcept
{
    double const before =
        ChannelPotential(channel, context.before, context.side, context.slot, context.game, context.rewards);
    double const after =
        ChannelPotential(channel, context.after, context.side, context.slot, context.game, context.rewards);
    return context.rewards.gamma * after - before;
}

/**
 * @brief Per second, 1 - angle / pi between the velocity of a leader in patrol mode and the
 *        direction of the point of its racetrack a look-ahead further along the lap: 1 when it
 *        flies there, 0 when it flies away from it.
 * @details The direction term of FlightControl3D, linear in the angle so that its slope is the
 * same far from the direction and close to it. It is a reward of the flight itself, not a
 * potential: flying the racetrack is the mission. A leader off the racetrack is paid for
 * flying back to it, one on it for flying along it.
 */
double PatrolDirection(RewardContext const& context) noexcept
{
    GameState const& state = context.after;
    Team const& team = state.TeamOf(context.side);
    Unit const& unit = team.units[context.slot];
    Patrol const& patrol = team.patrols[unit.patrol];
    if (!unit.alive || Terminal(state) || unit.role != Role::Leader || !PatrolChannelsActive(state, patrol))
    {
        return 0.0;
    }
    TrackProjection const projection = ProjectOnTrack(patrol.track, unit.flight.position);
    double const ahead = std::fmod(projection.arc + context.rewards.patrolLookahead, LapLength(patrol.track));
    Vec3 const line = PointOnTrack(patrol.track, ahead) - unit.flight.position;
    double const length = shared::math3d::Norm(line) * shared::math3d::Norm(unit.flight.velocity);
    if (length <= 0.0)
    {
        return 0.0;
    }
    double const angle = std::acos(std::clamp(shared::math3d::Dot(line, unit.flight.velocity) / length, -1.0, 1.0));
    return (1.0 - angle / shared::math3d::Pi) * context.game.arena.timing.DecisionStep();
}

/**
 * @brief Per second, for a wingman in patrol mode: half for flying towards its wedge place
 *        (1 - angle / pi between its velocity and the direction of the place carried a
 *        look-ahead along the leader's heading), half for being near it (scale / (scale +
 *        distance to the place)).
 * @details The wingman is given a place and paid for going to it and for holding it, as the
 * leader is for its racetrack. Aiming at the place carried ahead, a wingman in place flies the
 * leader's heading.
 */
double FormationPlace(RewardContext const& context) noexcept
{
    GameState const& state = context.after;
    Team const& team = state.TeamOf(context.side);
    Unit const& unit = team.units[context.slot];
    if (!unit.alive || Terminal(state) || !PatrolChannelsActive(state, team.patrols[unit.patrol]))
    {
        return 0.0;
    }
    std::optional<Vec3> const place = WedgePlace(team, context.slot, context.game.arena.patrol);
    if (!place)
    {
        return 0.0;
    }
    double const heading = team.units[static_cast<std::size_t>(team.patrols[unit.patrol].leader)].flight.attitude.heading;
    Vec3 const ahead{std::cos(heading), std::sin(heading), 0.0};
    Vec3 const line = *place + ahead * context.rewards.patrolLookahead - unit.flight.position;
    double const length = shared::math3d::Norm(line) * shared::math3d::Norm(unit.flight.velocity);
    double direction = 0.0;
    if (length > 0.0)
    {
        direction = 1.0 - std::acos(std::clamp(shared::math3d::Dot(line, unit.flight.velocity) / length, -1.0, 1.0)) / shared::math3d::Pi;
    }
    double const scale = context.rewards.formationScale;
    double const nearness = scale / (scale + shared::math3d::Distance(unit.flight.position, *place));
    return 0.5 * (direction + nearness) * context.game.arena.timing.DecisionStep();
}

// ---- Events ---------------------------------------------------------------------------

/** @brief -1 when the unit is lost by a collision, shot down or worn away in a hostile zone. */
double OwnLoss(RewardContext const& context) noexcept
{
    LossCause const cause = UnitOf(context.after, context.side, context.slot).loss;
    bool const struck = cause == LossCause::Collision || cause == LossCause::Shot || cause == LossCause::Zone;
    return LostNow(context) && struck ? -1.0 : 0.0;
}

/** @brief -1 when the unit is lost at a limit of the arena; never together with OwnLoss. */
double OutOfArena(RewardContext const& context) noexcept
{
    bool const boundary = UnitOf(context.after, context.side, context.slot).loss == LossCause::Boundary;
    return LostNow(context) && boundary ? -1.0 : 0.0;
}

/**
 * @brief +1 / gates for each gate the unit, a leader in patrol mode, crossed in order in this
 *        step: the +1 of a validated lap, paid gate by gate; a broken lap gives back what its
 *        gates earned, so an incomplete sequence earns nothing in the end.
 */
double LapCompleted(RewardContext const& context) noexcept
{
    int const gates = context.game.arena.patrol.lap.gates;
    UnitStepEvents const& events = UnitOf(context.after, context.side, context.slot).events;
    return static_cast<double>(events.gatesValidated - events.gatesForfeited) / static_cast<double>(gates);
}

/**
 * @brief +1 for a victory or an accomplished mission, -1 for a defeat, to every unit that
 *        acted; a draw is 0. The outcome is told for the learned (blue) team: the other camp
 *        reads it reversed.
 */
double MissionOutcome(RewardContext const& context) noexcept
{
    double blue = 0.0;
    if (context.after.outcome == Outcome::MissionSuccess || context.after.outcome == Outcome::Victory)
    {
        blue = 1.0;
    }
    else if (context.after.outcome == Outcome::Defeat)
    {
        blue = -1.0;
    }
    return context.side == Side::Blue ? blue : -blue;
}

/** @brief +1 per hit of the unit's bullets on an enemy aircraft during the step. */
double HitDealt(RewardContext const& context) noexcept
{
    return static_cast<double>(UnitOf(context.after, context.side, context.slot).events.hitsDealt);
}

/** @brief -1 per hit the unit received during the step. */
double HitTaken(RewardContext const& context) noexcept
{
    return -static_cast<double>(UnitOf(context.after, context.side, context.slot).events.hitsTaken);
}

/** @brief -1 per hit of the unit's bullets on a teammate during the step. */
double FriendlyFire(RewardContext const& context) noexcept
{
    return -static_cast<double>(UnitOf(context.after, context.side, context.slot).events.friendlyHits);
}

/**
 * @brief -1 when a round really left the unit's gun at this step at its pilot's request, in an
 *        episode that has enemies: with no one to shoot at, a shot teaches nothing about
 *        shooting, and a shot of an assisted gun is not the pilot's doing.
 */
double ShotCost(RewardContext const& context) noexcept
{
    if (context.after.TeamOf(shared::world3d::Opponent(context.side)).count == 0)
    {
        return 0.0;
    }
    UnitStepEvents const& events = UnitOf(context.after, context.side, context.slot).events;
    return events.fired && !events.assistedShot ? -1.0 : 0.0;
}

/**
 * @brief Quality of the round the pilot fired at this step (UnitStepEvents::shotQuality): 1
 *        when it will pass on an enemy, one half at the near-miss radius; 0 without a shot
 *        and for a shot of an assisted gun, which is not the pilot's doing.
 */
double NearMiss(RewardContext const& context) noexcept
{
    UnitStepEvents const& events = UnitOf(context.after, context.side, context.slot).events;
    return events.assistedShot ? 0.0 : events.shotQuality;
}

/** @brief +1 per hit of the unit's bullets on the enemy's ground objective during the step. */
double ObjectiveStrike(RewardContext const& context) noexcept
{
    return static_cast<double>(UnitOf(context.after, context.side, context.slot).events.objectiveHits);
}

/** @brief -1 to the whole team at the step its ground objective is destroyed. */
double ObjectiveSurvival(RewardContext const& context) noexcept
{
    Objective const& before = context.before.objectives[TeamIndex(context.side)];
    Objective const& after = context.after.objectives[TeamIndex(context.side)];
    bool const destroyedNow = after.present && shared::world3d::Alive(before.target) && !shared::world3d::Alive(after.target);
    return destroyedNow ? -1.0 : 0.0;
}

/** @brief Enemies put out of the game during the step over the enemies of the episode, to the whole team. */
double RedNeutralization(RewardContext const& context) noexcept
{
    Team const& enemies = context.after.TeamOf(shared::world3d::Opponent(context.side));
    if (enemies.count == 0)
    {
        return 0.0;
    }
    return static_cast<double>(enemies.lossesThisStep) / static_cast<double>(enemies.count);
}

/** @brief -1 at the time limit when the stage had a mission and it is not accomplished. */
double Timeout(RewardContext const& context) noexcept
{
    bool const hadMission = context.after.mission != Mission::Fly;
    return context.after.outcome == Outcome::TimeLimit && hadMission ? -1.0 : 0.0;
}

// ---- Running costs --------------------------------------------------------------------

/**
 * @brief -(how deep the deepest living enemy is within the threat radius of the team's
 *        objective) per second: 0 on the edge of the radius or without objective, 1 above it.
 */
double ThreatContainment(RewardContext const& context) noexcept
{
    Objective const& objective = context.after.objectives[TeamIndex(context.side)];
    if (!objective.present || !shared::world3d::Alive(objective.target))
    {
        return 0.0;
    }
    Team const& enemies = context.after.TeamOf(shared::world3d::Opponent(context.side));
    double const radius = context.game.arena.objective.threatRadius;
    double deepest = 0.0;
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        if (!enemies.units[slot].alive)
        {
            continue;
        }
        double const distance =
            shared::math3d::HorizontalNorm(enemies.units[slot].flight.position - objective.target.position);
        deepest = std::max(deepest, 1.0 - distance / radius);
    }
    return -deepest * context.game.arena.timing.DecisionStep();
}

/** @brief -(depth of the unit in the hostile zone it is deepest in) per second; 0 outside every zone hostile to it. */
double RedZoneDepth(RewardContext const& context) noexcept
{
    Unit const& unit = UnitOf(context.after, context.side, context.slot);
    if (!unit.alive)
    {
        return 0.0;
    }
    double deepest = 0.0;
    for (std::size_t index = 0; index < context.after.zoneCount; ++index)
    {
        shared::world3d::CylinderZone const& zone = context.after.zones[index];
        if (zone.hostileTo == context.side)
        {
            deepest = std::max(deepest, shared::world3d::NormalizedDepth(zone, unit.flight.position));
        }
    }
    return -deepest * context.game.arena.timing.DecisionStep();
}

/**
 * @brief Closest distance two aircraft reach within `horizon` seconds on straight paths.
 * @param offset, closing Position and velocity of the other aircraft relative to the unit.
 */
double ClosestApproach(Vec3 offset, Vec3 closing, double horizon) noexcept
{
    double const speedSquared = shared::math3d::Dot(closing, closing);
    double time = 0.0;
    if (speedSquared > 0.0)
    {
        time = std::clamp(-shared::math3d::Dot(offset, closing) / speedSquared, 0.0, horizon);
    }
    return shared::math3d::Norm(offset + closing * time);
}

/** @brief -risk of coming closer than the minimum to a living teammate within the horizon, per second. */
double Separation(RewardContext const& context) noexcept
{
    Team const& team = context.after.TeamOf(context.side);
    Unit const& unit = team.units[context.slot];
    if (!unit.alive)
    {
        return 0.0;
    }
    double risk = 0.0;
    for (std::size_t other = 0; other < team.count; ++other)
    {
        Unit const& mate = team.units[other];
        if (other == context.slot || !mate.alive)
        {
            continue;
        }
        double const closest = ClosestApproach(mate.flight.position - unit.flight.position,
            mate.flight.velocity - unit.flight.velocity, context.rewards.separationHorizon);
        double const shortfall = (context.rewards.separationMinimum - closest) / context.rewards.separationMinimum;
        risk = std::max(risk, std::clamp(shortfall, 0.0, 1.0));
    }
    return -risk * context.game.arena.timing.DecisionStep();
}

} // namespace

RewardSettings LoadRewardSettings(std::filesystem::path const& project)
{
    std::filesystem::path const file = project / "config" / "rewards.json";
    nlohmann::json const document = ReadJsonFile(file);
    ConfigNode root(document, file.filename().string(), "");
    std::string const schema = root.Text("schema");
    if (schema != RewardsSchema)
    {
        root.Fail("schema", "'" + schema + "' is not '" + RewardsSchema + "'");
    }
    RewardSettings settings{};
    settings.gamma = root.Number("gamma", 0.5, 1.0);
    settings.stepClamp = root.Number("step_clamp", 1.0, 1e6);
    ConfigNode band = root.Object("band");
    settings.airspeedBand = band.Domain("airspeed_mps", 0.0, 1000.0);
    settings.altitudeBand = band.Domain("altitude_m", 0.0, 20000.0);
    settings.airspeedScale = band.Number("airspeed_scale_mps", 1.0, 1000.0);
    settings.altitudeScale = band.Number("altitude_scale_m", 1.0, 20000.0);
    band.Finish();
    settings.patrolLookahead = root.Number("patrol_lookahead_m", 10.0, 100000.0);
    settings.formationScale = root.Number("formation_scale_m", 1.0, 10000.0);
    settings.engagementScale = root.Number("engagement_scale_m", 1.0, 100000.0);
    settings.energyScale = root.Number("energy_scale_m", 1.0, 100000.0);
    ConfigNode separation = root.Object("separation");
    settings.separationHorizon = separation.Number("horizon_s", 0.1, 120.0);
    settings.separationMinimum = separation.Number("minimum_m", 1.0, 10000.0);
    separation.Finish();
    root.Finish();
    return settings;
}

double ChannelPotential(Channel channel, GameState const& state, Side side, std::size_t slot,
    GameSettings const& game, RewardSettings const& rewards) noexcept
{
    Team const& team = state.TeamOf(side);
    if (slot >= team.count || !team.units[slot].alive || Terminal(state))
    {
        return 0.0;
    }
    switch (channel)
    {
    case Channel::SpeedAltitudeBand: return BandPotential(team.units[slot], rewards);
    case Channel::Engagement: return EngagementPotential(state, side, team.units[slot], game, rewards);
    case Channel::EnergyAdvantage: return EnergyPotential(state, side, team.units[slot], rewards);
    default: return 0.0;
    }
}

double ChannelValue(Channel channel, RewardContext const& context) noexcept
{
    if (context.slot >= context.before.TeamOf(context.side).count || !Acted(context))
    {
        return 0.0;
    }
    switch (channel)
    {
    case Channel::OwnLoss: return OwnLoss(context);
    case Channel::OutOfArena: return OutOfArena(context);
    case Channel::PatrolTracking: return RacetrackRewarded(context) ? PatrolDirection(context) : 0.0;
    case Channel::FormationKeeping: return FormationPlace(context);
    case Channel::SpeedAltitudeBand:
    case Channel::EnergyAdvantage: return Shaping(channel, context);
    // The distance closed, from anywhere in the arena, and the firing position gained.
    case Channel::Engagement: return PursuitProgress(context) + Shaping(channel, context);
    case Channel::LapCompleted: return RacetrackRewarded(context) ? LapCompleted(context) : 0.0;
    case Channel::Separation: return Separation(context);
    case Channel::MissionOutcome: return MissionOutcome(context);
    case Channel::Timeout: return Timeout(context);
    case Channel::HitDealt: return HitDealt(context);
    case Channel::RedNeutralization: return RedNeutralization(context);
    case Channel::HitTaken: return HitTaken(context);
    case Channel::FriendlyFire: return FriendlyFire(context);
    case Channel::ShotCost: return ShotCost(context);
    case Channel::NearMiss: return NearMiss(context);
    case Channel::ObjectiveStrike: return ObjectiveStrike(context);
    case Channel::ThreatContainment: return ThreatContainment(context);
    case Channel::ObjectiveSurvival: return ObjectiveSurvival(context);
    case Channel::RedZoneDepth: return RedZoneDepth(context);
    case Channel::Count: return 0.0;
    }
    return 0.0;
}

ChannelValues AllChannels(RewardContext const& context) noexcept
{
    ChannelValues values{};
    for (std::size_t channel = 0; channel < ChannelCount; ++channel)
    {
        values[channel] = ChannelValue(static_cast<Channel>(channel), context);
    }
    return values;
}

double WeightedReward(ChannelValues const& raw, std::array<double, ChannelCount> const& weights,
    RewardSettings const& rewards) noexcept
{
    double total = 0.0;
    for (std::size_t channel = 0; channel < ChannelCount; ++channel)
    {
        total += weights[channel] * raw[channel];
    }
    return std::clamp(total, -rewards.stepClamp, rewards.stepClamp);
}

} // namespace ppo::examples::cloudbreak
