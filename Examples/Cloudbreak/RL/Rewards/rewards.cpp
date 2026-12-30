// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/RL/Rewards/rewards.cpp
 * @brief One function per reward channel, and the table that maps task.json to them.
 * @details Sections: potentials and the terms of patrol and pursuit, events, then the terms
 * paid per second or over the step. ChannelValue, at the end, is the table: it also holds the
 * conditions common to a channel (a unit that did not act earns nothing). Why each channel
 * exists is in rewards.hpp.
 */
#include "rewards.hpp"

#include "combat_rules.hpp"
#include "config_reader.hpp"
#include "obsnorm.hpp"
#include "rules.hpp"
#include "threat.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ppo::examples::cloudbreak {
namespace {


/** @brief "schema" of config/rewards.json. */
constexpr char RewardsSchema[] = "cloudbreak.rewards/1";

/** @brief The unit `slot` of a camp in a state. */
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

/**
 * @brief -min(deviation from the speed and height band, 1): 0 within the band, -1 one scale out.
 * @details The larger of the two deviations, not their sum: correcting the smaller one while
 *          the other grows earns nothing.
 */
double BandPotential(Unit const& unit, RewardSettings const& rewards) noexcept
{
    double const speed = DistanceOutside(unit.flight.airspeed, rewards.airspeedBand) / rewards.airspeedScale;
    double const height = DistanceOutside(unit.flight.altitude, rewards.altitudeBand) / rewards.altitudeScale;
    return -std::min(std::max(speed, height), 1.0);
}

/**
 * @brief Whether the patrol pays in full (PatrolTracking, LapCompleted, FormationKeeping): in a
 *        patrol or combat mission, while no enemy is alive, before the step and after it. Once
 *        an enemy can be fought the racetrack pays nothing and the wedge only a share
 *        (FormationKeeping); the step that sees an enemy appear or fall earns nothing from
 *        either. No aircraft chooses a mode: each one fights as it sees fit.
 */
bool PatrolRewarded(RewardContext const& context) noexcept
{
    if (context.after.mission == Mission::Fly)
    {
        // A fly mission asks no lap: its racetracks pay nothing.
        return false;
    }
    // Before and after: the step of a kill, or of an arrival, belongs to the fight.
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

/**
 * @brief How well the nose points at an enemy, in [0, 1]: linear in the angle off the line of
 *        sight, 1 on it, 0 behind.
 * @details Linear in the angle and not its cosine: each degree turned towards the enemy is worth
 *          the same, whereas a cosine is flat where the nose is nearly on it.
 */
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
    // At most 0: a state that ends the episode has a potential of 0, so leaving a launch position
    // by a victory never costs anything (decision 123).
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
        // The smaller of the two closings (decision 116). An enemy that comes alone gives the
        // first, not the second; an enemy that flees as fast as it is followed, the second only.
        if (std::isfinite(nearestBefore))
        {
            gained += std::min(nearestBefore - nearestAfter, nearestBefore - nearestAfterHeld);
            ++pursued;
        }
    }
    // The mean: closing in on one enemy among six is worth a sixth of closing in on a lone one.
    return pursued == 0 ? 0.0 : gained / (static_cast<double>(pursued) * context.rewards.engagementScale);
}

/**
 * @brief Height of energy of a unit, in metres, its speed and height taken within the band asked of it.
 * @details h + v^2 / 2g: the height the aircraft would reach by trading all its speed for it.
 *          Speed and height are two forms of one reserve, and a turning fight spends it.
 */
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

/**
 * @brief gamma Phi(after) - Phi(before) of a potential channel for the context's unit.
 * @details Over an episode the sum is gamma^T Phi_T - Phi_0 with Phi_T = 0, whatever was flown
 *          in between: the channel tells sooner which way is better and changes no optimal
 *          policy. ChannelPotential gives the 0 of a lost unit and of an ended episode.
 */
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
    // The racetrack of a patrol does not change during an episode: the point is the one aimed at
    // before the step. The observation shows this very point (group patrol, "guidance").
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
 *        (1 - angle / pi between its velocity and the direction of the place as it will be when
 *        the leader has flown a look-ahead, along its turn: AnticipatedWedgePlace), half for
 *        being near it (scale / (scale + distance to the place)).
 * @details The wingman is given a place and paid for going to it and for holding it, as the
 * leader is for its racetrack. Aiming at the place carried ahead, a wingman in place behind
 * a leader that flies straight flies the leader's heading.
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
 * @brief Share of FormationKeeping a wingman keeps while enemies are alive, in [0.0625, 1]:
 *        BlueDefense's cooperation weight (1 - 0.75 e)^(1 + e d).
 * @details The engagement e grows from 0, with the nearest living enemy at twice the range from
 *          any aircraft of the team, to 1 at the range (threat.hpp); the dispersion d is the
 *          largest distance between two living enemies over the range, at most 1. The range is
 *          the lock range of the wingman's missile: the distance at which the fight starts. A
 *          single enemy keeps a quarter of the wedge at close range (e = 1, d = 0); enemies
 *          spread apart relax it down to a sixteenth (e = 1, d = 1). Pending enemies, not alive
 *          yet, count for nothing (decision 179).
 */
double CooperationWeight(RewardContext const& context) noexcept
{
    GameState const& state = context.after;
    Team const& team = state.TeamOf(context.side);
    Team const& enemies = state.TeamOf(shared::world3d::Opponent(context.side));
    double const range = LoadoutOf(context.game, team.units[context.slot]).missile.lockRange;
    // The team's proximity of threat.hpp, not the one of a missile's launch above. It is 0 for an
    // aircraft without missiles (range 0) too, which keeps the division below safe.
    double const engagement = EngagementProximity(team, enemies, range);
    if (engagement == 0.0)
    {
        return 1.0;
    }
    double spread = 0.0;
    for (std::size_t enemy = 0; enemy < enemies.count; ++enemy)
    {
        if (!enemies.units[enemy].alive)
        {
            continue;
        }
        Vec3 const position = enemies.units[enemy].flight.position;
        for (std::size_t other = enemy + 1; other < enemies.count; ++other)
        {
            if (enemies.units[other].alive)
            {
                spread = std::max(spread, shared::math3d::Distance(position, enemies.units[other].flight.position));
            }
        }
    }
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

/**
 * @brief -1 when the unit is lost at a limit of the arena; never together with OwnLoss.
 * @details A flight that is no longer finite is lost at the boundary too (decision 23).
 */
double OutOfArena(RewardContext const& context) noexcept
{
    bool const boundary = UnitOf(context.after, context.side, context.slot).loss == LossCause::Boundary;
    return LostNow(context) && boundary ? -1.0 : 0.0;
}

/**
 * @brief +1 / gates for each gate the unit, a patrol leader, crossed in order in this step: the
 *        +1 of a validated lap, paid gate by gate; a broken lap gives back what its gates
 *        earned, so a broken sequence earns nothing in the end.
 * @details A lap still in progress when an enemy appears or the episode ends keeps what it
 *          earned: only a broken lap gives back.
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

/** @brief +1 per hit of the unit's weapons on an enemy aircraft during the step. */
double HitDealt(RewardContext const& context) noexcept
{
    return static_cast<double>(UnitOf(context.after, context.side, context.slot).events.hitsDealt);
}

/** @brief -1 per hit the unit received during the step. */
double HitTaken(RewardContext const& context) noexcept
{
    return -static_cast<double>(UnitOf(context.after, context.side, context.slot).events.hitsTaken);
}

/** @brief +1 per hit of the unit's weapons on the enemy's ground objective during the step. */
double ObjectiveStrike(RewardContext const& context) noexcept
{
    return static_cast<double>(UnitOf(context.after, context.side, context.slot).events.objectiveHits);
}

/** @brief -1 to the whole team at the step its ground objective is destroyed. */
double ObjectiveSurvival(RewardContext const& context) noexcept
{
    Objective const& before = context.before.objectives[TeamIndex(context.side)];
    Objective const& after = context.after.objectives[TeamIndex(context.side)];
    bool const destroyedNow = before.present && after.present
        && shared::world3d::Alive(before.target) && !shared::world3d::Alive(after.target);
    return destroyedNow ? -1.0 : 0.0;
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
 * @details Divided by the enemies of the episode, so that clearing the sky is worth the same
 *          against one or six. The danger is read before the step: a lost enemy threatens
 *          nothing any more.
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

/**
 * @brief -1 at the time limit when the stage had a mission and it is not accomplished.
 * @details In a fly mission, reaching the time limit is what was asked.
 */
double Timeout(RewardContext const& context) noexcept
{
    bool const hadMission = context.after.mission != Mission::Fly;
    return context.after.outcome == Outcome::TimeLimit && hadMission ? -1.0 : 0.0;
}

// ---- Terms of every step --------------------------------------------------------------

/**
 * @brief BlueDefense: drop of the objective threat level over the step, in [-1, 1]: positive
 *        when the enemies are pushed back or put out of the game, negative when they close in.
 * @details The sum over an episode is the first threat level minus the last one: letting an
 *          enemy in to push it back out earns nothing. Not discounted, so not exactly a potential
 *          shaping. An enemy that arrives already threatening counts as one that closed in.
 */
double ThreatContainment(RewardContext const& context) noexcept
{
    Objective const& before = context.before.objectives[TeamIndex(context.side)];
    Objective const& after = context.after.objectives[TeamIndex(context.side)];
    if (!before.present || !after.present || !shared::world3d::Alive(before.target) || !shared::world3d::Alive(after.target))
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
 * @details |offset + closing t| is smallest at t = -offset . closing / |closing|^2, brought back
 *          within [0, horizon]: 0 when they already move apart, the horizon when they would
 *          meet later than it.
 * @param offset Position of the other aircraft relative to the unit, in metres.
 * @param closing Velocity of the other aircraft relative to the unit, in m/s.
 * @param horizon How far ahead to look, in seconds.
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

/**
 * @brief -risk of coming closer than the minimum to a living teammate within the horizon, per second.
 * @details risk = (minimum - closest approach) / minimum, in [0, 1], for the worst teammate. Two
 *          wingmen on parallel paths beyond the minimum pay nothing however long they stay so.
 */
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
    // The clamp is on the total and not on each channel: it is a guard against an outlying step,
    // and the balance between channels stays that of the weights.
    double total = 0.0;
    for (std::size_t channel = 0; channel < ChannelCount; ++channel)
    {
        total += weights[channel] * raw[channel];
    }
    return std::clamp(total, -rewards.stepClamp, rewards.stepClamp);
}

} // namespace ppo::examples::cloudbreak
