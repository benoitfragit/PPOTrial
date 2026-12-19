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

/**
 * @brief Whether an episode in this state is over: lost, won, or out of time.
 * @details The time limit ends the mission like the other outcomes (the environment reports
 * it as a termination): nothing is paid for a state nobody acts from, and a potential is zero there.
 */
bool Terminal(GameState const& state) noexcept
{
    return state.outcome != Outcome::Running;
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
    double const height = DistanceOutside(unit.flight.altitude, rewards.altitudeBand) / rewards.altitudeScale;
    return -std::min(std::max(speed, height), 1.0);
}

/**
 * @brief Whether the patrol pays (PatrolTracking, LapCompleted, FormationKeeping): only in a
 *        mission with racetracks, while no enemy is alive, before the step and after it. Once
 *        an enemy can be fought the racetrack and the wedge are no longer the objective, and
 *        the step that sees an enemy appear or fall earns nothing from them. No aircraft
 *        chooses a mode: each one fights as it sees fit.
 */
bool PatrolRewarded(RewardContext const& context) noexcept
{
    if (context.after.mission == Mission::Fly)
    {
        // A fly mission asks no lap: its racetracks pay nothing.
        return false;
    }
    Side const enemy = shared::world3d::Opponent(context.side);
    return LivingCount(context.before.TeamOf(enemy)) == 0 && LivingCount(context.after.TeamOf(enemy)) == 0;
}

/**
 * @brief How near the launch distance of the unit's missile an enemy at `distance` is, in
 *        [0, 1]: 1 within it, scale / (scale + metres beyond it) farther.
 */
double EngagementProximity(double distance, double launch, double scale) noexcept
{
    return distance <= launch ? 1.0 : scale / (scale + distance - launch);
}

/** @brief How well the nose points at an enemy, in [0, 1]: linear in the angle off the line of sight, 1 on it, 0 behind. */
double Aim(Vec3 const& nose, Vec3 const& line) noexcept
{
    double const cosine = std::clamp(shared::math3d::Dot(nose, shared::math3d::Normalized(line)), -1.0, 1.0);
    return 1.0 - std::acos(cosine) / shared::math3d::Pi;
}

/**
 * @brief The best launch position the unit holds on a living enemy, minus 1, in [-1, 0]: how
 *        near the launch distance of its missile the enemy is, times how well its nose points
 *        at it (Aim): the missile locks the enemy nearest the nose.
 * @details The proximity makes the potential continuous at the launch distance. The largest
 * value over the enemies: no target is assigned. 0 without a living enemy or without missiles.
 */
double EngagementPotential(GameState const& state, Side side, Unit const& unit, GameSettings const& game,
    RewardSettings const& rewards) noexcept
{
    MissileType const& missile = LoadoutOf(game, unit).missile;
    if (!missile.Carried())
    {
        return 0.0;
    }
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    Vec3 const nose = shared::aircraft3d::WorldNose(unit.flight);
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
        double const proximity =
            EngagementProximity(shared::math3d::Norm(line), missile.launchDistance, rewards.engagementScale);
        best = std::max(best, proximity * Aim(nose, line));
        anyEnemy = true;
    }
    // Non-positive, as the patrol's: the victory (a terminal state) on a launch position gives nothing back.
    return anyEnemy ? best - 1.0 : 0.0;
}

/**
 * @brief Metres a unit still has to close before an enemy is within the launch distance of
 *        its missile; 0 within it, and for a unit without missiles.
 */
double DistanceBeyondReach(GameSettings const& game, Unit const& unit, Unit const& enemy) noexcept
{
    MissileType const& missile = LoadoutOf(game, unit).missile;
    if (!missile.Carried())
    {
        return 0.0;
    }
    double const distance = shared::math3d::Norm(enemy.flight.position - unit.flight.position);
    return std::max(0.0, distance - missile.launchDistance);
}

/**
 * @brief Progress of the team towards the living enemies, paid at every step: for each enemy
 *        alive before and after the step, the metres by which the aircraft of the team nearest
 *        to its launch distance came nearer to it by its own flight; the mean over those
 *        enemies, over the engagement scale.
 * @details Two distances closed are compared, and the smaller one is paid: the real one,
 * both aircraft where they are, and the team's own, the enemy held where it was before the
 * step. So the progress of an episode never exceeds the distance really closed (following
 * an enemy at the same distance pays nothing, opening out gives back what closing in paid),
 * and what the enemy closes by itself is not the team's: waiting for a pursuer, or fleeing
 * one that catches up, earns nothing. Nothing more is earned once within the launch distance. No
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
    double const height = std::clamp(unit.flight.altitude, rewards.altitudeBand.minimum, rewards.altitudeBand.maximum);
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
 * @brief Signed progress of an aircraft towards a point during a step: the metres by which it
 *        came nearer, over the longest stride of a step, within [-1, 1].
 * @details The point is held where it was before the step, so only the aircraft's own flight
 * counts: 1 flying straight at the point at full speed, 0 across the line to it, negative
 * flying away. Coming back gives back what going away cost: a come and go earns nothing.
 * @param before Position of the aircraft before the step.
 * @param after Position of the aircraft after the step.
 * @param point The point flown to, as it was before the step.
 * @param stride Longest distance an aircraft is asked to fly in a step, in metres.
 */
double SignedProgress(Vec3 const& before, Vec3 const& after, Vec3 const& point, double stride) noexcept
{
    double const closed = shared::math3d::Distance(point, before) - shared::math3d::Distance(point, after);
    return std::clamp(closed / stride, -1.0, 1.0);
}

/**
 * @brief Per second, the signed progress of a patrol leader towards the point of its
 *        racetrack a look-ahead further along the lap than where it was before the step.
 * @details The progress term of BlueDefense's patrol, in three dimensions: the stride is the
 * top of the airspeed band flown for a step. It is a reward of the flight itself, not a
 * potential: flying the racetrack is the mission. A leader off the racetrack is paid for
 * flying back to it, one on it for flying along it; turning in place, across the line to the
 * point as often as along it, earns nothing.
 *
 * The progress along the lap is paid only where the lap is validated (BlueDefense's track
 * gate): gate = 1 - distance to the racetrack / half-width of the lap's corridor, in [0, 1],
 * measured before the step, height difference included as in the lap rule. The step earns
 * gate * progress to the look-ahead point + (1 - gate) * metres closed on the racetrack itself.
 * A leader circling beside or above its racetrack, out of the corridor, closes nothing and
 * earns nothing; it is paid again as it comes back in.
 */
double PatrolProgress(RewardContext const& context) noexcept
{
    Team const& team = context.after.TeamOf(context.side);
    Unit const& unit = team.units[context.slot];
    Unit const& unitBefore = context.before.TeamOf(context.side).units[context.slot];
    if (!unit.alive || !unitBefore.alive || Terminal(context.after) || unit.role != Role::Leader)
    {
        return 0.0;
    }
    // The racetrack of a patrol does not change during an episode: the point is the one aimed at before the step.
    Patrol const& patrol = team.patrols[unit.patrol];
    TrackProjection const projection = ProjectOnTrack(patrol.track, unitBefore.flight.position);
    Vec3 const aimed = TrackGuidancePoint(patrol.track, unitBefore.flight.position, context.game.arena.patrol.lookahead);
    double const step = context.game.arena.timing.DecisionStep();
    double const stride = context.rewards.airspeedBand.maximum * step;
    double const gate = std::clamp(1.0 - projection.distance / context.game.arena.patrol.lap.corridorHalfWidth, 0.0, 1.0);
    double const along = SignedProgress(unitBefore.flight.position, unit.flight.position, aimed, stride);
    double const closed = projection.distance - ProjectOnTrack(patrol.track, unit.flight.position).distance;
    double const back = std::clamp(closed / stride, -1.0, 1.0);
    return (gate * along + (1.0 - gate) * back) * step;
}

/**
 * @brief Per second, for a wingman: half for flying towards its wedge place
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
    if (!unit.alive || Terminal(state))
    {
        return 0.0;
    }
    std::optional<Vec3> const place = WedgePlace(team, context.slot, context.game.arena.patrol);
    std::optional<Vec3> const anticipated = AnticipatedWedgePlace(team, context.slot, context.game.arena.patrol);
    if (!place || !anticipated)
    {
        return 0.0;
    }
    Vec3 const line = *anticipated - unit.flight.position;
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

/**
 * @brief Share of FormationKeeping a wingman keeps while enemies are alive, in [0.25, 1]:
 *        BlueDefense's cooperation weight (1 - 0.75 e)^(1 + e d). The engagement e grows
 *        from 0 with the nearest living enemy at twice the range to 1 at the range; the
 *        dispersion d is the largest distance between two living enemies over the range. The
 *        range is the lock range of the wingman's missile: the distance at which the fight
 *        starts. A single enemy keeps a quarter of the wedge at close range; enemies spread
 *        apart relax it further. Pending enemies, not alive yet, count for nothing.
 */
double CooperationWeight(RewardContext const& context) noexcept
{
    GameState const& state = context.after;
    Team const& team = state.TeamOf(context.side);
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(context.side));
    double const range = LoadoutOf(context.game, team.units[context.slot]).missile.lockRange;
    double nearest = std::numeric_limits<double>::infinity();
    double spread = 0.0;
    for (std::size_t enemy = 0; enemy < enemies.count; ++enemy)
    {
        if (!enemies.units[enemy].alive)
        {
            continue;
        }
        Vec3 const position = enemies.units[enemy].flight.position;
        for (std::size_t blue = 0; blue < team.count; ++blue)
        {
            if (team.units[blue].alive)
            {
                nearest = std::min(nearest, shared::math3d::Distance(position, team.units[blue].flight.position));
            }
        }
        for (std::size_t other = enemy + 1; other < enemies.count; ++other)
        {
            if (enemies.units[other].alive)
            {
                spread = std::max(spread, shared::math3d::Distance(position, enemies.units[other].flight.position));
            }
        }
    }
    if (!(range > 0.0) || !std::isfinite(nearest))
    {
        return 1.0;
    }
    double const engagement = std::clamp((2.0 * range - nearest) / range, 0.0, 1.0);
    double const dispersion = std::clamp(spread / range, 0.0, 1.0);
    return std::pow(1.0 - 0.75 * engagement, 1.0 + engagement * dispersion);
}

/**
 * @brief FormationKeeping: FormationPlace while the patrol pays; in a fight, for a wingman,
 *        FormationPlace scaled by CooperationWeight (the step that sees an enemy appear or
 *        fall excepted, as for the patrol). The leader's racetrack pays nothing in a fight.
 */
double FormationKeeping(RewardContext const& context) noexcept
{
    if (PatrolRewarded(context))
    {
        return FormationPlace(context);
    }
    if (context.after.mission == Mission::Fly)
    {
        return 0.0;
    }
    Side const enemy = shared::world3d::Opponent(context.side);
    if (LivingCount(context.before.TeamOf(enemy)) == 0 || LivingCount(context.after.TeamOf(enemy)) == 0)
    {
        return 0.0;
    }
    return FormationPlace(context) * CooperationWeight(context);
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

/** @brief +1 per hit of the unit's missiles on an enemy aircraft during the step. */
double HitDealt(RewardContext const& context) noexcept
{
    return static_cast<double>(UnitOf(context.after, context.side, context.slot).events.hitsDealt);
}

/** @brief -1 per hit the unit received during the step. */
double HitTaken(RewardContext const& context) noexcept
{
    return -static_cast<double>(UnitOf(context.after, context.side, context.slot).events.hitsTaken);
}

/** @brief +1 per hit of the unit's missiles on the enemy's ground objective during the step. */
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

/**
 * @brief BlueDefense ObjectiveThreatRisk transposed: danger an enemy brings to the team's
 *        objective, in [0, 1]: 1 within the threat radius; outside, the largest of its
 *        proximity (activation risk 0.25 at 2.5 radii rising to 1 at the radius, x0.15 when it
 *        is not closing) and its time to intrusion (1 now, 0 at 120 s or more).
 */
double ObjectiveThreatRisk(Unit const& enemy, Objective const& objective, double radius) noexcept
{
    if (!enemy.alive || !objective.present || !shared::world3d::Alive(objective.target))
    {
        return 0.0;
    }
    Vec3 toObjective = objective.target.position - enemy.flight.position;
    toObjective.z = 0.0;
    double const distance = shared::math3d::Norm(toObjective);
    if (distance <= radius)
    {
        return 1.0;
    }
    Vec3 velocity = enemy.flight.velocity;
    velocity.z = 0.0;
    double const closing = shared::math3d::Dot(velocity, toObjective) / distance;
    double const activation = 2.5 * radius;
    double distanceRisk = 0.0;
    if (distance < activation)
    {
        distanceRisk = 0.25 + 0.75 * (1.0 - (distance - radius) / (activation - radius));
    }
    double const approach = closing > 0.0 ? 1.0 : 0.15;
    double timeRisk = 0.0;
    if (closing > 1.0)
    {
        timeRisk = 1.0 - std::clamp((distance - radius) / closing / 120.0, 0.0, 1.0);
    }
    return std::clamp(std::max(distanceRisk * approach, timeRisk), 0.0, 1.0);
}

/** @brief Mean ObjectiveThreatRisk of the enemies over the enemies of the episode (lost ones count 0). */
double ObjectiveThreatLevel(GameState const& state, Side side, double radius) noexcept
{
    Objective const& objective = state.objectives[TeamIndex(side)];
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(side));
    if (enemies.count == 0)
    {
        return 0.0;
    }
    double risk = 0.0;
    for (std::size_t slot = 0; slot < enemies.count; ++slot)
    {
        risk += ObjectiveThreatRisk(enemies.units[slot], objective, radius);
    }
    return risk / static_cast<double>(enemies.count);
}

/**
 * @brief Enemies put out of the game during the step over the enemies of the episode, to the
 *        whole team, each worth 1 + the danger it brought to the objective (BlueDefense).
 */
double RedNeutralization(RewardContext const& context) noexcept
{
    Team const& before = context.before.TeamOf(shared::world3d::Opponent(context.side));
    Team const& after = context.after.TeamOf(shared::world3d::Opponent(context.side));
    if (after.count == 0)
    {
        return 0.0;
    }
    Objective const& objective = context.before.objectives[TeamIndex(context.side)];
    double const radius = context.game.arena.objective.threatRadius;
    double credit = 0.0;
    for (std::size_t slot = 0; slot < after.count; ++slot)
    {
        if (before.units[slot].alive && !after.units[slot].alive)
        {
            credit += 1.0 + ObjectiveThreatRisk(before.units[slot], objective, radius);
        }
    }
    return credit / static_cast<double>(after.count);
}

/** @brief -1 at the time limit when the stage had a mission and it is not accomplished. */
double Timeout(RewardContext const& context) noexcept
{
    bool const hadMission = context.after.mission != Mission::Fly;
    return context.after.outcome == Outcome::TimeLimit && hadMission ? -1.0 : 0.0;
}

// ---- Running costs --------------------------------------------------------------------

/**
 * @brief BlueDefense: drop of the objective threat level over the step, in [-1, 1]: positive
 *        when the enemies are pushed back or put out of the game, negative when they close in.
 */
double ThreatContainment(RewardContext const& context) noexcept
{
    Objective const& objective = context.after.objectives[TeamIndex(context.side)];
    if (!objective.present || !shared::world3d::Alive(objective.target))
    {
        return 0.0;
    }
    double const radius = context.game.arena.objective.threatRadius;
    return std::clamp(ObjectiveThreatLevel(context.before, context.side, radius)
            - ObjectiveThreatLevel(context.after, context.side, radius),
        -1.0, 1.0);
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
    case Channel::PatrolTracking: return PatrolRewarded(context) ? PatrolProgress(context) : 0.0;
    case Channel::FormationKeeping: return FormationKeeping(context);
    case Channel::SpeedAltitudeBand:
    case Channel::EnergyAdvantage: return Shaping(channel, context);
    // The distance closed, from anywhere in the arena, and the launch position gained.
    case Channel::Engagement: return PursuitProgress(context) + Shaping(channel, context);
    case Channel::LapCompleted: return PatrolRewarded(context) ? LapCompleted(context) : 0.0;
    case Channel::Separation: return Separation(context);
    case Channel::MissionOutcome: return MissionOutcome(context);
    case Channel::Timeout: return Timeout(context);
    case Channel::HitDealt: return HitDealt(context);
    case Channel::RedNeutralization: return RedNeutralization(context);
    case Channel::HitTaken: return HitTaken(context);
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
