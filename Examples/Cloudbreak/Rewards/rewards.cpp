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
    double const height = DistanceOutside(unit.flight.position.z, rewards.altitudeBand) / rewards.altitudeScale;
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

// ---- Patrol convergence: BlueDefense's unified shaping, in three dimensions ------------

/**
 * @brief Progress of an aircraft that flies straight at its point at the reference speed.
 * @details BlueDefense's: its gain of 2 on a closing counted over the top speed (750 m/s) gives
 * 0.8 at its cruise speed (300 m/s). The same gain here, where the patrol speed is three
 * quarters of the top of the band, would saturate below the slowest flight asked and pay a
 * loose flight like an exact one: the gain is taken so that the patrol speed earns that 0.8.
 */
constexpr double ReferenceSpeedProgress = 0.8;
/** @brief Largest cost of a speed away from the reference, reached far from it. */
constexpr double SpeedPenaltyWeight = 0.4;
/** @brief Share of the bounded tracking cost taken from the qualified advance. */
constexpr double TrackingCostWeight = 0.15;
/** @brief Shares of the position, speed and direction errors in the bounded tracking cost. */
constexpr double PositionCostShare = 0.5;
constexpr double SpeedCostShare = 0.3;
constexpr double DirectionCostShare = 0.2;
/** @brief Forward arc of a step beyond which a projection is a jump, in strides of the top speed. */
constexpr double JumpStrides = 1.5;

/** @brief Where a patrol aircraft should be, and how it should fly there. */
struct PatrolReference final
{
    Vec3 position{};
    /** @brief Unit direction of flight at the place, world frame. */
    Vec3 direction{};
    /** @brief Speed held at the place, in m/s. */
    double speed{};
    /** @brief Distance to the place that counts for a full position error, in metres. */
    double tolerance{};
};

/** @brief What the convergence of one aircraft reads for one step. */
struct PatrolTarget final
{
    /** @brief The point aimed at beyond the place, as it was before the step: what an aircraft in place flies to. */
    Vec3 waypointBefore{};
    /**
     * @brief What an aircraft out of place rejoins, before the step and after it. A wingman
     *        rejoins its place, which flies with its leader: the two differ, and only the gap
     *        really closed counts. A leader rejoins its racetrack by the point aimed at, held
     *        (the same twice): the nearest point of a racetrack would pay nothing for flying
     *        along it, and a leader starts kilometres from it.
     */
    Vec3 rejoinedBefore{};
    Vec3 rejoinedAfter{};
    /** @brief The place after the step: the errors of the aircraft are measured against it. */
    PatrolReference after{};
    /** @brief Qualified forward arc of the step along the racetrack, in [0, 1]; 0 for a wingman. */
    double advance{};
};

/** @brief Errors of an aircraft against its reference, each 1 at its tolerance; 0 is perfect. */
struct PatrolError final
{
    double position{};
    double speed{};
    double direction{};
};

/** @brief Speed a patrol is asked to hold: the middle of the airspeed band. */
double PatrolSpeed(RewardSettings const& rewards) noexcept
{
    return 0.5 * (rewards.airspeedBand.minimum + rewards.airspeedBand.maximum);
}

/** @brief Gain of a closing counted over the stride of the top speed: ReferenceSpeedProgress at the patrol speed. */
double ProgressGain(RewardSettings const& rewards) noexcept
{
    return ReferenceSpeedProgress * rewards.airspeedBand.maximum / PatrolSpeed(rewards);
}

/** @brief e / (1 + e): a cost that grows with the error and never exceeds 1. */
double Saturated(double error) noexcept
{
    return error / (1.0 + error);
}

/**
 * @brief Errors of a flight against a reference: the distance to the place in space, the
 *        difference of speeds, and the angle in space between the velocity and the direction
 *        of the place, each over its tolerance.
 */
PatrolError TrackingError(shared::aircraft3d::AircraftState const& flight, PatrolReference const& reference,
    RewardSettings const& rewards) noexcept
{
    PatrolError error{};
    error.position = shared::math3d::Distance(flight.position, reference.position) / reference.tolerance;
    double const speed = shared::math3d::Norm(flight.velocity);
    // A place that hardly moves (a leader about to stall) is held to the tolerance of the slowest flight asked.
    double const toleratedSpeed = rewards.patrolSpeedTolerance * std::max(reference.speed, rewards.airspeedBand.minimum);
    error.speed = std::abs(speed - reference.speed) / toleratedSpeed;
    double angle = shared::math3d::Pi;
    if (speed > 0.0)
    {
        double const cosine = shared::math3d::Dot(flight.velocity, reference.direction) / speed;
        angle = std::acos(std::clamp(cosine, -1.0, 1.0));
    }
    error.direction = angle / rewards.patrolDirectionTolerance;
    return error;
}

/**
 * @brief Signed convergence of an aircraft to its patrol target during a step, in [-1, 1]:
 *        BlueDefense's GeneralizedUnifiedPatrolConvergenceShaping with distances, errors and
 *        directions taken in space.
 * @details Out of place the aircraft is paid for the distance it closes on what it rejoins
 * (PatrolTarget: a wingman trailing its place at the leader's speed closes nothing and earns
 * nothing); within the tolerance, more and more for closing on the point aimed at beyond the
 * place, held where it was before the step, so only the aircraft's own flight counts. A come
 * and go earns nothing. A progress flown faster than the reference is worth less, a speed away from
 * the reference costs, and a small share pays the arc really flown along the racetrack by an
 * aircraft that is in place, aligned and at the right speed, less a bounded tracking cost.
 * @param stride Longest distance an aircraft is asked to fly in a step, in metres.
 */
double PatrolConvergence(shared::aircraft3d::AircraftState const& before, shared::aircraft3d::AircraftState const& after,
    PatrolTarget const& target, RewardSettings const& rewards, double stride) noexcept
{
    PatrolError const error = TrackingError(after, target.after, rewards);
    double const placeGate = std::clamp(1.0 - error.position, 0.0, 1.0);
    double const rejoined = shared::math3d::Distance(before.position, target.rejoinedBefore)
        - shared::math3d::Distance(after.position, target.rejoinedAfter);
    double const closing = placeGate * SignedProgress(before.position, after.position, target.waypointBefore, stride)
        + (1.0 - placeGate) * std::clamp(rejoined / stride, -1.0, 1.0);
    double const speed = shared::math3d::Norm(after.velocity);
    double const speedRatio = target.after.speed > 0.0 ? std::min(1.0, target.after.speed / std::max(speed, target.after.speed)) : 0.0;
    double const speedGate = speedRatio * speedRatio;
    double progress = std::clamp(ProgressGain(rewards) * closing, -1.0, 1.0);
    if (progress > 0.0)
    {
        // The speed of the place is asked of an aircraft as far as it is in place: one that rejoins
        // has to fly faster than its place. A retreat is never discounted: flying away too fast costs in full.
        progress *= 1.0 - placeGate * (1.0 - speedGate);
    }
    double const speedPenalty = placeGate * SpeedPenaltyWeight * Saturated(error.speed);
    double const alignment = std::clamp(1.0 - std::max(error.speed, error.direction), 0.0, 1.0);
    double const cost = PositionCostShare * Saturated(error.position) + SpeedCostShare * Saturated(error.speed)
        + DirectionCostShare * Saturated(error.direction);
    double const qualified = target.advance * placeGate * alignment * speedGate - TrackingCostWeight * cost;
    return std::clamp(progress - speedPenalty + rewards.patrolAdvanceScale * qualified, -1.0, 1.0);
}


/**
 * @brief Arc flown forwards along the racetrack during a step over the arc of a step at the
 *        patrol speed, in [0, 1]; 0 for a step backwards, in place, or a jump of the projection.
 */
double PatrolAdvance(Racetrack const& track, double arcBefore, double arcAfter, double stride, double patrolStride) noexcept
{
    double forward = arcAfter - arcBefore;
    if (forward < 0.0)
    {
        forward += LapLength(track);
    }
    if (forward <= 0.0 || forward > JumpStrides * stride)
    {
        return 0.0;
    }
    return std::min(forward / patrolStride, 1.0);
}

/**
 * @brief Target of a leader: the nearest point of its racetrack, flown along its tangent at
 *        the patrol speed; the point aimed at is a look-ahead further along the lap.
 */
PatrolTarget LeaderTarget(RewardContext const& context, Racetrack const& track, Unit const& before, Unit const& after,
    double stride) noexcept
{
    TrackProjection const from = ProjectOnTrack(track, before.flight.position);
    TrackProjection const to = ProjectOnTrack(track, after.flight.position);
    double const speed = PatrolSpeed(context.rewards);
    PatrolTarget target{};
    target.waypointBefore = PointOnTrack(track, from.arc + context.rewards.patrolLookahead);
    target.rejoinedBefore = target.waypointBefore;
    target.rejoinedAfter = target.waypointBefore;
    target.after = {to.nearest, to.tangent, speed, context.game.arena.patrol.lap.corridorHalfWidth};
    target.advance = PatrolAdvance(track, from.arc, to.arc, stride, speed * context.game.arena.timing.DecisionStep());
    return target;
}

/**
 * @brief Target of a wingman: its place in the wedge of its leader. The place turns with the
 *        leader, so on the outside of a turn it flies faster than the leader and on the inside
 *        slower; the point aimed at is the place carried a look-ahead along the leader's heading.
 * @return Nothing when the wingman has no place: no living leader before or after the step.
 */
std::optional<PatrolTarget> WingmanTarget(RewardContext const& context) noexcept
{
    Team const& teamBefore = context.before.TeamOf(context.side);
    Team const& teamAfter = context.after.TeamOf(context.side);
    std::optional<Vec3> const placeBefore = WedgePlace(teamBefore, context.slot, context.game.arena.patrol);
    std::optional<Vec3> const placeAfter = WedgePlace(teamAfter, context.slot, context.game.arena.patrol);
    int const leader = teamBefore.patrols[teamBefore.units[context.slot].patrol].leader;
    if (!placeBefore || !placeAfter || leader != teamAfter.patrols[teamAfter.units[context.slot].patrol].leader)
    {
        return std::nullopt;
    }
    shared::aircraft3d::AircraftState const& leadBefore = teamBefore.units[static_cast<std::size_t>(leader)].flight;
    shared::aircraft3d::AircraftState const& leadAfter = teamAfter.units[static_cast<std::size_t>(leader)].flight;
    double const step = context.game.arena.timing.DecisionStep();
    // Velocity of a point carried by the leader's wedge: the leader's, plus its turn about the vertical.
    double const turnRate = shared::math3d::WrapAngle(leadAfter.attitude.heading - leadBefore.attitude.heading) / step;
    Vec3 const arm = *placeAfter - leadAfter.position;
    Vec3 const velocity{leadAfter.velocity.x - turnRate * arm.y, leadAfter.velocity.y + turnRate * arm.x, leadAfter.velocity.z};
    Vec3 const ahead{std::cos(leadBefore.attitude.heading), std::sin(leadBefore.attitude.heading), 0.0};
    PatrolTarget target{};
    target.waypointBefore = *placeBefore + ahead * context.rewards.patrolLookahead;
    target.rejoinedBefore = *placeBefore;
    target.rejoinedAfter = *placeAfter;
    target.after = {*placeAfter, shared::math3d::Normalized(velocity, ahead), shared::math3d::Norm(velocity),
        context.rewards.formationScale};
    return target;
}

/**
 * @brief Per second, the convergence of a patrol aircraft to its target: its racetrack for a
 *        leader (PatrolTracking), its wedge place for a wingman (FormationKeeping).
 * @details The role is the one the aircraft held before the step, the one it acted in. It is a
 * reward of the flight itself, not a potential: flying the racetrack in formation is the mission.
 * @param role The role the channel pays.
 */
double PatrolFlight(RewardContext const& context, Role role) noexcept
{
    Unit const& before = context.before.TeamOf(context.side).units[context.slot];
    Unit const& after = context.after.TeamOf(context.side).units[context.slot];
    if (!before.alive || !after.alive || Terminal(context.after) || before.role != role)
    {
        return 0.0;
    }
    double const step = context.game.arena.timing.DecisionStep();
    double const stride = context.rewards.airspeedBand.maximum * step;
    if (role == Role::Leader)
    {
        // The racetrack of a patrol does not change during an episode.
        Racetrack const& track = context.before.TeamOf(context.side).patrols[before.patrol].track;
        PatrolTarget const target = LeaderTarget(context, track, before, after, stride);
        return PatrolConvergence(before.flight, after.flight, target, context.rewards, stride) * step;
    }
    std::optional<PatrolTarget> const target = WingmanTarget(context);
    return target ? PatrolConvergence(before.flight, after.flight, *target, context.rewards, stride) * step : 0.0;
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
    ConfigNode patrol = root.Object("patrol");
    settings.patrolLookahead = patrol.Number("lookahead_m", 10.0, 100000.0);
    settings.patrolSpeedTolerance = patrol.Number("speed_tolerance", 0.01, 1.0);
    settings.patrolDirectionTolerance = patrol.Number("direction_tolerance_rad", 0.01, 3.2);
    settings.patrolAdvanceScale = patrol.Number("advance_scale", 0.0, 0.02);
    patrol.Finish();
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
    case Channel::PatrolTracking: return PatrolRewarded(context) ? PatrolFlight(context, Role::Leader) : 0.0;
    case Channel::FormationKeeping: return PatrolRewarded(context) ? PatrolFlight(context, Role::Wingman) : 0.0;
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
