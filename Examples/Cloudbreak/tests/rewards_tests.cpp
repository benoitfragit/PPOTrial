/**
 * @file Examples/Cloudbreak/tests/rewards_tests.cpp
 * @brief Regressions of the reward channels on states built by hand: one test per channel
 *        of the flight, patrol and combat stages, then the coherence of the whole: potentials
 *        telescope and stay within their weight, running costs are bounded, the expected
 *        behaviour pays more than its shortcuts, both camps are valued alike, the step
 *        clamp, and the discount shared with training.json.
 */
#include "mission_control.hpp"
#include "rewards.hpp"

#include "check.hpp"
#include "rules.hpp"
#include "test_state.hpp"

#include <cmath>
#include <fstream>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();
RewardSettings const Rewards = LoadRewardSettings(RepositoryProject());
double const Step = Settings->arena.timing.DecisionStep();
/** @brief Per second, what an aircraft earns flying straight at its point at the patrol speed (100 m/s here). */
constexpr double AtPatrolSpeed = 0.8;
/** @brief Gain of a closing counted over the stride of the top of the band. */
double const Gain = AtPatrolSpeed * Rewards.airspeedBand.maximum / 100.0;

double Value(Channel channel, GameState const& before, GameState const& after, Side side, std::size_t slot)
{
    return ChannelValue(channel, RewardContext{before, after, side, slot, *Settings, Rewards});
}

double Potential(Channel channel, GameState const& state, std::size_t slot)
{
    return ChannelPotential(channel, state, Side::Blue, slot, *Settings, Rewards);
}

/** @brief A three-Blue patrol in the speed and height band, leader on its racetrack, wingmen in place. */
GameState PatrolInPlace()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    Patrol const& patrol = team.patrols[0];
    Unit& leader = team.units[0];
    leader.flight.position = PointOnTrack(patrol.track, 500.0);
    leader.flight.attitude.heading = patrol.track.heading;
    leader.flight.velocity = {0.0, 100.0, 0.0};
    for (std::size_t slot : {std::size_t{1}, std::size_t{2}})
    {
        team.units[slot].flight.position = *WedgePlace(team, slot, Settings->arena.patrol);
        team.units[slot].flight.velocity = leader.flight.velocity;
        team.units[slot].flight.attitude.heading = leader.flight.attitude.heading;
    }
    return state;
}

void OwnLossAndOutOfArena()
{
    GameState const before = PatrolInPlace();
    GameState collided = before;
    LoseUnit(collided.TeamOf(Side::Blue), 1, LossCause::Collision);
    Check(Near(Value(Channel::OwnLoss, before, collided, Side::Blue, 1), -1.0), "a collision is an own loss");
    Check(Near(Value(Channel::OutOfArena, before, collided, Side::Blue, 1), 0.0), "a collision is not an arena exit");
    GameState outside = before;
    LoseUnit(outside.TeamOf(Side::Blue), 1, LossCause::Boundary);
    Check(Near(Value(Channel::OutOfArena, before, outside, Side::Blue, 1), -1.0), "a limit crossed is an arena exit");
    Check(Near(Value(Channel::OwnLoss, before, outside, Side::Blue, 1), 0.0), "never both for one loss");
    Check(Near(Value(Channel::OwnLoss, before, collided, Side::Blue, 0), 0.0), "a teammate's loss is not mine");
    // The step after the loss: the unit no longer acts and receives nothing.
    for (std::size_t channel = 0; channel < ChannelCount; ++channel)
    {
        Check(Value(static_cast<Channel>(channel), collided, collided, Side::Blue, 1) == 0.0,
            "a unit that did not act receives nothing");
        Check(Value(static_cast<Channel>(channel), before, before, Side::Blue, 7) == 0.0,
            "an absent slot receives nothing");
    }
}

void SpeedAltitudeBand()
{
    GameState const inside = PatrolInPlace();
    Check(Near(Potential(Channel::SpeedAltitudeBand, inside, 0), 0.0), "inside the band the potential is 0");
    GameState slow = inside;
    slow.TeamOf(Side::Blue).units[0].flight.airspeed = Rewards.airspeedBand.minimum - 0.5 * Rewards.airspeedScale;
    Check(Near(Potential(Channel::SpeedAltitudeBand, slow, 0), -0.5, 1e-12), "half a scale below the band: -0.5");
    GameState low = inside;
    low.TeamOf(Side::Blue).units[0].flight.position.z = Rewards.altitudeBand.minimum - 3.0 * Rewards.altitudeScale;
    Check(Near(Potential(Channel::SpeedAltitudeBand, low, 0), -1.0, 1e-12), "the potential is bounded by -1");
    // Coming back into the band is rewarded, leaving it is charged, with the learner's discount.
    Check(Near(Value(Channel::SpeedAltitudeBand, slow, inside, Side::Blue, 0), 0.5, 1e-12), "back in the band: +0.5");
    Check(Near(Value(Channel::SpeedAltitudeBand, inside, slow, Side::Blue, 0), -0.5 * Rewards.gamma, 1e-12),
        "out of the band: -gamma x 0.5");
    // A lost unit and a terminal state carry no potential.
    GameState lost = slow;
    LoseUnit(lost.TeamOf(Side::Blue), 0, LossCause::Boundary);
    Check(Near(Potential(Channel::SpeedAltitudeBand, lost, 0), 0.0), "a lost unit has no potential");
    GameState ended = slow;
    ended.outcome = Outcome::MissionSuccess;
    Check(Near(Potential(Channel::SpeedAltitudeBand, ended, 0), 0.0), "a terminal state has no potential");
    // The time limit ends the mission like a success or a defeat: the learner gets no value after it.
    ended.outcome = Outcome::TimeLimit;
    Check(Near(Potential(Channel::SpeedAltitudeBand, ended, 0), 0.0), "the time limit has no potential either");
}

/** @brief Moves unit `slot` of the blue team by `metres` along its velocity. */
void Fly(GameState& state, std::size_t slot, double metres)
{
    Unit& unit = state.TeamOf(Side::Blue).units[slot];
    unit.flight.position = unit.flight.position + ppo::shared::math3d::Normalized(unit.flight.velocity) * metres;
}

/** @brief The state after every Blue of `state` flew one step along its velocity. */
GameState AfterOneStep(GameState const& state)
{
    GameState after = state;
    Team const& team = state.TeamOf(Side::Blue);
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Fly(after, slot, ppo::shared::math3d::Norm(team.units[slot].flight.velocity) * Step);
    }
    return after;
}

/** @brief Value of the leader's racetrack channel for one step flown from `state`, per second. */
double LeaderRate(GameState const& state)
{
    return Value(Channel::PatrolTracking, state, AfterOneStep(state), Side::Blue, 0) / Step;
}

/** @brief Value of the wedge channel of wingman `slot` for one step flown from `state`, per second. */
double WingmanRate(GameState const& state, std::size_t slot = 1)
{
    return Value(Channel::FormationKeeping, state, AfterOneStep(state), Side::Blue, slot) / Step;
}

void PatrolTrackingAndLap()
{
    GameState const onTrack = PatrolInPlace();
    GameState const along = AfterOneStep(onTrack);
    Check(Near(LeaderRate(onTrack), AtPatrolSpeed + Rewards.patrolAdvanceScale, 1e-9),
        "a leader on its racetrack, along it at the patrol speed, earns the progress of that speed and its qualified advance");
    Check(Near(Value(Channel::PatrolTracking, onTrack, along, Side::Blue, 1), 0.0), "a wingman earns nothing from the racetrack");
    Check(Near(Value(Channel::PatrolTracking, onTrack, onTrack, Side::Blue, 0), 0.0, 1e-12), "a leader that does not move earns nothing");
    Check(Near(Value(Channel::PatrolTracking, along, onTrack, Side::Blue, 0), -AtPatrolSpeed * Step, 1e-9),
        "flying the racetrack backwards costs the progress flying it pays");
    // A leader lost during the step, or one that was not there before it, has no progress.
    GameState lost = along;
    LoseUnit(lost.TeamOf(Side::Blue), 0, LossCause::Boundary);
    Check(Near(Value(Channel::PatrolTracking, onTrack, lost, Side::Blue, 0), 0.0), "a leader lost during the step earns nothing");
    GameState flying = onTrack;
    flying.mission = Mission::Fly;
    Check(Near(Value(Channel::PatrolTracking, flying, AfterOneStep(flying), Side::Blue, 0), 0.0), "a stage without mission pays no racetrack");
    GameState ended = along;
    ended.outcome = Outcome::MissionSuccess;
    Check(Near(Value(Channel::PatrolTracking, onTrack, ended, Side::Blue, 0), 0.0), "the step that ends the mission pays no racetrack");
    GameState gate = onTrack;
    gate.TeamOf(Side::Blue).units[0].events.gatesValidated = 1;
    double const gateShare = 1.0 / Settings->arena.patrol.lap.gates;
    Check(Near(Value(Channel::LapCompleted, onTrack, gate, Side::Blue, 0), gateShare),
        "a gate crossed in order is its share of the lap's +1 for the leader");
    Check(Near(Value(Channel::LapCompleted, onTrack, gate, Side::Blue, 1), 0.0), "and nothing for its wingmen");
    // The racetrack pays only while no enemy is alive: once one can be fought, it is not the objective.
    GameState const contested = CombatState(*Settings, 3, 1);
    GameState contestedAway = contested;
    contestedAway.TeamOf(Side::Blue).units[0].flight.position.x += 1500.0;
    GameState contestedGate = contested;
    contestedGate.TeamOf(Side::Blue).units[0].events.gatesValidated = 1;
    Check(Near(Value(Channel::PatrolTracking, contestedAway, contested, Side::Blue, 0), 0.0)
            && Near(Value(Channel::LapCompleted, contested, contestedGate, Side::Blue, 0), 0.0),
        "with a living enemy the racetrack pays its leader nothing");
    GameState cleared = contested;
    LoseUnit(cleared.TeamOf(Side::Red), 0, LossCause::Shot);
    GameState clearedGate = cleared;
    clearedGate.TeamOf(Side::Blue).units[0].events.gatesValidated = 1;
    Check(Near(Value(Channel::LapCompleted, contested, clearedGate, Side::Blue, 0), 0.0)
            && Near(Value(Channel::PatrolTracking, contested, cleared, Side::Blue, 0), 0.0),
        "the step that sees the last enemy fall earns nothing from the racetrack");
    Check(Near(Value(Channel::LapCompleted, cleared, clearedGate, Side::Blue, 0), gateShare),
        "with every enemy lost the racetrack pays again");
}

/** @brief The leader's convergence to its racetrack: each error alone, and the order of the behaviours. */
void LeaderConvergence()
{
    GameState const onTrack = PatrolInPlace();
    double const corridor = Settings->arena.patrol.lap.corridorHalfWidth;
    Vec3 const east{0.0, 1.0, 0.0};
    auto const leaderOf = [](GameState& state) -> Unit& { return state.TeamOf(Side::Blue).units[0]; };
    // Away from the racetrack, on the side of the leg the leader flies: the other leg lies the other way.
    Vec3 const leaderPlace = onTrack.TeamOf(Side::Blue).units[0].flight.position;
    Vec3 const north{leaderPlace.x < onTrack.TeamOf(Side::Blue).patrols[0].track.center.x ? 1.0 : -1.0, 0.0, 0.0};

    // Position errors alone, beside the racetrack and above it: the same distance, the same value.
    GameState beside = onTrack;
    leaderOf(beside).flight.position = leaderOf(beside).flight.position - north * (0.5 * corridor);
    GameState above = onTrack;
    leaderOf(above).flight.position.z += 0.5 * corridor;
    Check(LeaderRate(beside) > 0.0 && LeaderRate(beside) < LeaderRate(onTrack),
        "parallel to the racetrack half a corridor beside it: paid, less than on it");
    Check(Near(LeaderRate(above), LeaderRate(beside), 1e-9), "the height counts as the side does: the distance is taken in space");
    // Converging and diverging from outside the corridor: the nearest point of the racetrack is the target.
    GameState converging = onTrack;
    leaderOf(converging).flight.position = leaderOf(converging).flight.position - north * (3.0 * corridor);
    leaderOf(converging).flight.velocity = north * 100.0;
    GameState diverging = converging;
    leaderOf(diverging).flight.velocity = north * -100.0;
    GameState climbing = onTrack;
    leaderOf(climbing).flight.position.z -= 3.0 * corridor;
    leaderOf(climbing).flight.velocity = Vec3{0.0, 0.0, 100.0};
    Check(LeaderRate(converging) > 0.6 && LeaderRate(converging) < AtPatrolSpeed,
        "far from the racetrack, flying back to it closes on the point aimed at, ahead on the lap");
    Check(Near(LeaderRate(diverging), -LeaderRate(converging), 2e-3), "and flying away from it costs as much");
    Check(LeaderRate(climbing) > 0.5, "below the racetrack, climbing back to it is paid too");
    GameState parallelFar = converging;
    leaderOf(parallelFar).flight.velocity = east * 100.0;
    Check(LeaderRate(parallelFar) > 0.2 && LeaderRate(parallelFar) < LeaderRate(converging),
        "far from the racetrack, flying along it closes on the point ahead, less than flying back to the racetrack");
    // Straight at the point aimed at, from far: the progress of the patrol speed, as on the racetrack.
    GameState aiming = converging;
    Vec3 const aimed = PointOnTrack(onTrack.TeamOf(Side::Blue).patrols[0].track,
        ProjectOnTrack(onTrack.TeamOf(Side::Blue).patrols[0].track, leaderOf(aiming).flight.position).arc + Rewards.patrolLookahead);
    leaderOf(aiming).flight.velocity = ppo::shared::math3d::Normalized(aimed - leaderOf(aiming).flight.position) * 100.0;
    Check(Near(LeaderRate(aiming), AtPatrolSpeed, 2e-3), "a leader far from its racetrack is paid in full for flying to the point aimed at");

    // Speed error alone: faster than the patrol speed, the progress is worth less and the speed costs.
    GameState fast = onTrack;
    leaderOf(fast).flight.velocity = east * 130.0;
    double const speedError = 30.0 / (Rewards.patrolSpeedTolerance * 100.0);
    double const gate = (100.0 / 130.0) * (100.0 / 130.0);
    double const cost = 0.15 * 0.3 * speedError / (1.0 + speedError);
    Check(Near(LeaderRate(fast), gate - 0.4 * speedError / (1.0 + speedError) - Rewards.patrolAdvanceScale * cost, 1e-9),
        "at the top of the band: the progress times (100/130) squared, less the speed cost");
    GameState slow = onTrack;
    leaderOf(slow).flight.velocity = east * 70.0;
    Check(LeaderRate(slow) < LeaderRate(onTrack) && LeaderRate(slow) > LeaderRate(fast) - 0.5, "slower than the patrol speed costs too");
    // Direction error alone: across the racetrack nothing is closed on the point ahead.
    GameState across = onTrack;
    leaderOf(across).flight.velocity = north * 100.0;
    Check(std::abs(LeaderRate(across)) < 0.05, "across the racetrack: no progress");
    GameState reversed = onTrack;
    leaderOf(reversed).flight.velocity = east * -100.0;
    Check(Near(LeaderRate(reversed), -AtPatrolSpeed, 2e-3), "the racetrack flown the wrong way costs what flying it pays");
    // The order of the behaviours: followed, approximate, aimless, reversed.
    Check(LeaderRate(onTrack) > LeaderRate(beside) && LeaderRate(beside) > LeaderRate(across)
            && LeaderRate(across) > LeaderRate(reversed),
        "a followed racetrack pays more than an approximate one, an aimless flight, a reversed one");
    // A come and go earns nothing: what the step away costs, the step back pays.
    GameState const there = AfterOneStep(onTrack);
    Check(Near(Value(Channel::PatrolTracking, onTrack, there, Side::Blue, 0)
            + Value(Channel::PatrolTracking, there, onTrack, Side::Blue, 0), Rewards.patrolAdvanceScale * Step, 1e-9),
        "a come and go on the racetrack earns no progress: only the qualified advance of its forward step");
    // A jump of the projection (a shortcut across the racetrack) has no qualified advance, and its progress is one stride at most.
    GameState jump = onTrack;
    leaderOf(jump).flight.position = PointOnTrack(onTrack.TeamOf(Side::Blue).patrols[0].track, 2500.0);
    Check(Value(Channel::PatrolTracking, onTrack, jump, Side::Blue, 0) <= Step, "a leap is bounded by the stride of a step");

    // Every junction of the racetrack (leg to turn, turn to leg, the wrap of the lap): the same second.
    Racetrack const& track = onTrack.TeamOf(Side::Blue).patrols[0].track;
    double const lap = LapLength(track);
    for (double arc : {track.straight - 4.0, track.straight + 0.5 * ppo::shared::math3d::Pi * track.turnRadius,
             track.straight + ppo::shared::math3d::Pi * track.turnRadius - 4.0, lap - 4.0})
    {
        GameState before = onTrack;
        GameState after = onTrack;
        leaderOf(before).flight.position = PointOnTrack(track, arc);
        leaderOf(after).flight.position = PointOnTrack(track, arc + 100.0 * Step);
        leaderOf(after).flight.velocity = ProjectOnTrack(track, leaderOf(after).flight.position).tangent * 100.0;
        double const rate = Value(Channel::PatrolTracking, before, after, Side::Blue, 0) / Step;
        // In a turn the point aimed at lies across the chord, half a radian off the tangent: the cosine of it is earned.
        Check(rate > AtPatrolSpeed * std::cos(0.65) && rate <= AtPatrolSpeed + Rewards.patrolAdvanceScale + 1e-9,
            "the racetrack pays on its legs, in its turns and across their junctions, with no break");
    }

    // With no vertical component the value is BlueDefense's plane formula, computed here by hand.
    {
        GameState before = onTrack;
        leaderOf(before).flight.position = leaderOf(before).flight.position - north * 200.0;
        leaderOf(before).flight.velocity = Vec3{20.0, 110.0, 0.0};
        GameState const after = AfterOneStep(before);
        Vec3 const from = leaderOf(before).flight.position;
        Vec3 const to = after.TeamOf(Side::Blue).units[0].flight.position;
        TrackProjection const projection = ProjectOnTrack(track, from);
        TrackProjection const reached = ProjectOnTrack(track, to);
        Vec3 const waypoint = PointOnTrack(track, projection.arc + Rewards.patrolLookahead);
        auto const plane = [](Vec3 const& left, Vec3 const& right) { return std::hypot(left.x - right.x, left.y - right.y); };
        double const stride = Rewards.airspeedBand.maximum * Step;
        double const speed = std::hypot(20.0, 110.0);
        double const position = plane(to, reached.nearest) / corridor;
        double const speedMiss = std::abs(speed - 100.0) / (Rewards.patrolSpeedTolerance * 100.0);
        double const directionMiss = std::acos((20.0 * reached.tangent.x + 110.0 * reached.tangent.y) / speed) / Rewards.patrolDirectionTolerance;
        double const placeGate = 1.0 - position;
        double const closing = placeGate * (plane(from, waypoint) - plane(to, waypoint)) / stride
            + (1.0 - placeGate) * (plane(from, waypoint) - plane(to, waypoint)) / stride;
        double const speedGate = (100.0 / speed) * (100.0 / speed);
        double const advance = std::min((reached.arc - projection.arc) / (100.0 * Step), 1.0);
        double const bounded = 0.5 * position / (1.0 + position) + 0.3 * speedMiss / (1.0 + speedMiss)
            + 0.2 * directionMiss / (1.0 + directionMiss);
        // Out of place, the speed of the place is asked less: the only departure from BlueDefense's formula.
        double const expected = std::min(Gain * closing, 1.0) * (1.0 - placeGate * (1.0 - speedGate))
            - placeGate * 0.4 * speedMiss / (1.0 + speedMiss)
            + Rewards.patrolAdvanceScale * (advance * placeGate * std::max(0.0, 1.0 - std::max(speedMiss, directionMiss)) * speedGate
                - 0.15 * bounded);
        Check(Near(LeaderRate(before), expected, 1e-9), "level flight: the value of BlueDefense's plane formula");
    }
}

/** @brief The same patrol flown on a racetrack turned and moved, or decided at another rate, is paid alike. */
void PatrolInvariance()
{
    GameState reference = PatrolInPlace();
    Team& team = reference.TeamOf(Side::Blue);
    team.units[0].flight.position.z += 120.0;
    team.units[0].flight.velocity = Vec3{15.0, 105.0, 2.0};
    team.units[1].flight.position = team.units[1].flight.position + Vec3{-60.0, 30.0, 25.0};
    team.units[1].flight.velocity = Vec3{5.0, 112.0, -1.0};
    double const leader = LeaderRate(reference);
    double const wingman = WingmanRate(reference);
    // Turned by an angle about the centre of the racetrack, then moved.
    double const angle = 1.1;
    Vec3 const shift{700.0, -400.0, 300.0};
    GameState moved = reference;
    Team& movedTeam = moved.TeamOf(Side::Blue);
    Racetrack& track = movedTeam.patrols[0].track;
    Vec3 const centre = track.center;
    auto const turn = [angle](Vec3 const& vector) {
        return Vec3{vector.x * std::cos(angle) - vector.y * std::sin(angle), vector.x * std::sin(angle) + vector.y * std::cos(angle), vector.z};
    };
    for (std::size_t slot = 0; slot < movedTeam.count; ++slot)
    {
        ppo::shared::aircraft3d::AircraftState& flight = movedTeam.units[slot].flight;
        flight.position = centre + turn(flight.position - centre) + shift;
        flight.velocity = turn(flight.velocity);
        flight.attitude.heading += angle;
    }
    track.center = centre + shift;
    track.heading += angle;
    Check(Near(LeaderRate(moved), leader, 1e-7) && Near(WingmanRate(moved), wingman, 1e-7),
        "a patrol turned and moved with its racetrack is paid alike");
    // Decided twice as slowly: each step flies twice as far, and a second is worth the same.
    GameSettings slower = *Settings;
    slower.arena.timing.substeps = Settings->arena.timing.substeps * 2;
    double const slowStep = slower.arena.timing.DecisionStep();
    GameState after = reference;
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        Fly(after, slot, ppo::shared::math3d::Norm(team.units[slot].flight.velocity) * slowStep);
    }
    double const slowLeader =
        ChannelValue(Channel::PatrolTracking, RewardContext{reference, after, Side::Blue, 0, slower, Rewards}) / slowStep;
    double const slowWingman =
        ChannelValue(Channel::FormationKeeping, RewardContext{reference, after, Side::Blue, 1, slower, Rewards}) / slowStep;
    // The errors are read at the end of the step: a wingman drifting from its place is a little further after a longer one.
    Check(Near(slowLeader, leader, 2e-3) && Near(slowWingman, wingman, 2e-2), "a second of the same flight is worth the same at another decision rate");
    // Whatever the flight, the values are finite and within a second: on the place, stopped, far away, straight up.
    for (Vec3 const& velocity : {Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 130.0}, Vec3{-300.0, 0.0, 0.0}, Vec3{1e-9, 0.0, 0.0}})
    {
        for (double offset : {0.0, 1e-6, 150.0, 1e5})
        {
            GameState odd = PatrolInPlace();
            for (std::size_t slot : {std::size_t{0}, std::size_t{1}})
            {
                odd.TeamOf(Side::Blue).units[slot].flight.velocity = velocity;
                odd.TeamOf(Side::Blue).units[slot].flight.position.z += offset;
            }
            for (double rate : {LeaderRate(odd), WingmanRate(odd), Value(Channel::PatrolTracking, odd, odd, Side::Blue, 0) / Step,
                     Value(Channel::FormationKeeping, odd, odd, Side::Blue, 1) / Step})
            {
                Check(std::isfinite(rate) && rate >= -1.0 && rate <= 1.0, "the patrol channels stay finite and within a second");
            }
        }
    }
    Check(Near(Value(Channel::FormationKeeping, reference, reference, Side::Blue, 7), 0.0)
            && Near(Value(Channel::PatrolTracking, reference, reference, Side::Blue, 7), 0.0),
        "a slot without aircraft earns nothing");
}

void FormationKeeping()
{
    GameState const inPlace = PatrolInPlace();
    Check(Near(WingmanRate(inPlace, 1), AtPatrolSpeed, 1e-9) && Near(WingmanRate(inPlace, 2), AtPatrolSpeed, 1e-9),
        "a wingman in place, flying with its leader, earns the progress of the patrol speed, as the leader does");
    Check(Near(Value(Channel::FormationKeeping, inPlace, AfterOneStep(inPlace), Side::Blue, 0), 0.0), "a leader has no place to hold");
    auto const wingmanOf = [](GameState& state) -> Unit& { return state.TeamOf(Side::Blue).units[1]; };
    double const scale = Rewards.formationScale;
    // Errors of the place alone: behind, beside and below by the same distance are paid alike when flown alike.
    GameState below = inPlace;
    wingmanOf(below).flight.position.z -= 0.5 * scale;
    GameState beside = inPlace;
    wingmanOf(beside).flight.position.x -= 0.5 * scale;
    Check(WingmanRate(below) > 0.0 && WingmanRate(below) < 1.0, "half a tolerance below its place, flying level: paid, less than in place");
    Check(Near(WingmanRate(below), WingmanRate(beside), 1e-6), "the height counts as the side does");
    // A wingman far from its place is paid for the gap it closes, whatever the direction, and pays for opening it.
    Vec3 const leaderVelocity = inPlace.TeamOf(Side::Blue).units[0].flight.velocity;
    for (Vec3 const& offset : {Vec3{0.0, -2000.0, 0.0}, Vec3{-2000.0, 0.0, 0.0}, Vec3{0.0, 0.0, -600.0}, Vec3{1200.0, 900.0, 300.0}})
    {
        GameState far = inPlace;
        wingmanOf(far).flight.position = wingmanOf(far).flight.position + offset;
        GameState rejoining = far;
        wingmanOf(rejoining).flight.velocity = leaderVelocity - ppo::shared::math3d::Normalized(offset) * 30.0;
        GameState leaving = far;
        wingmanOf(leaving).flight.velocity = leaderVelocity + ppo::shared::math3d::Normalized(offset) * 30.0;
        double const closed = Gain * 30.0 / Rewards.airspeedBand.maximum;
        Check(Near(WingmanRate(rejoining), closed, 2e-3) && Near(WingmanRate(leaving), -closed, 2e-3),
            "a far wingman is paid for the gap it closes on its place and pays for the gap it opens");
    }
    // A badly held formation is never paid for nothing: far, flying the leader's heading without closing.
    GameState trailing = inPlace;
    wingmanOf(trailing).flight.position.x -= 2000.0;
    Check(WingmanRate(trailing) < 0.05, "far beside its place, flying parallel without closing: nothing");
    // Trailing far behind its place at the leader's speed closes nothing: the place flies away as fast.
    GameState behind = inPlace;
    wingmanOf(behind).flight.position.y -= 2000.0;
    Check(std::abs(WingmanRate(behind)) < 0.01, "far behind its place at the leader's speed, never closing: nothing");
    GameState catching = behind;
    wingmanOf(catching).flight.velocity = Vec3{0.0, 130.0, 0.0};
    Check(WingmanRate(catching) > 0.1, "and catching it up is paid, as fast as the gap closes");
    GameState wrongWay = inPlace;
    wingmanOf(wrongWay).flight.velocity = Vec3{0.0, -100.0, 0.0};
    Check(WingmanRate(wrongWay) < 0.0, "in place but flying the other way costs");
    Check(WingmanRate(inPlace) > WingmanRate(below) && WingmanRate(below) > WingmanRate(trailing)
            && WingmanRate(trailing) > WingmanRate(wrongWay),
        "a held formation pays more than an approximate one, a loose one, a reversed one");
    // In a turn the place flies faster on the outside: a wingman holding it is not charged for that speed.
    GameState turning = inPlace;
    GameState turned = AfterOneStep(turning);
    double const turnRate = 100.0 / 1000.0;
    Team& turnedTeam = turned.TeamOf(Side::Blue);
    turnedTeam.units[0].flight.attitude.heading += turnRate * Step;
    for (std::size_t slot : {std::size_t{1}, std::size_t{2}})
    {
        Vec3 const place = *WedgePlace(turnedTeam, slot, Settings->arena.patrol);
        Vec3 const arm = place - turnedTeam.units[0].flight.position;
        Vec3 const leaderVelocityNow = turnedTeam.units[0].flight.velocity;
        turnedTeam.units[slot].flight.position = place;
        turnedTeam.units[slot].flight.velocity =
            Vec3{leaderVelocityNow.x - turnRate * arm.y, leaderVelocityNow.y + turnRate * arm.x, leaderVelocityNow.z};
        // The progress follows the speed of the place: 15 % less inside the turn, 15 % more outside, and no speed cost.
        double const held = Value(Channel::FormationKeeping, turning, turned, Side::Blue, slot) / Step;
        Check(held > 0.8 * AtPatrolSpeed && held < 1.2 * AtPatrolSpeed,
            "a wingman that holds its place through a turn of the leader is paid for the speed of its place, inside and outside");
    }
    GameState const contested = CombatState(*Settings, 3, 1);
    Check(Near(Value(Channel::FormationKeeping, contested, AfterOneStep(contested), Side::Blue, 1), 0.0)
            && Near(Value(Channel::FormationKeeping, inPlace, contested, Side::Blue, 1), 0.0),
        "with a living enemy the wedge pays nothing: each aircraft fights as it sees fit");
    // A wingman lost: the other keeps its place and its pay; the lost one earns nothing.
    GameState oneLost = inPlace;
    LoseUnit(oneLost.TeamOf(Side::Blue), 2, LossCause::Collision);
    Check(Near(WingmanRate(oneLost, 1), AtPatrolSpeed, 1e-9) && Near(WingmanRate(oneLost, 2), 0.0), "a lost wingman does not change the place of the other");
    Check(Near(LeaderRate(oneLost), LeaderRate(inPlace), 1e-12), "nor the leader's racetrack");
    GameState losing = AfterOneStep(inPlace);
    LoseUnit(losing.TeamOf(Side::Blue), 2, LossCause::Collision);
    Check(Near(Value(Channel::PatrolTracking, inPlace, losing, Side::Blue, 0) / Step, AtPatrolSpeed + Rewards.patrolAdvanceScale, 1e-9),
        "the leader is paid for its racetrack whatever its wingmen do");
    // The leader lost during a step: the wingman who takes over has no place for that step, then the racetrack pays it.
    GameState promoted = inPlace;
    LoseUnit(promoted.TeamOf(Side::Blue), 0, LossCause::Boundary);
    PromoteLeaders(promoted.TeamOf(Side::Blue));
    Check(Near(Value(Channel::FormationKeeping, inPlace, promoted, Side::Blue, 1), 0.0)
            && Near(Value(Channel::PatrolTracking, inPlace, promoted, Side::Blue, 1), 0.0),
        "the step that loses the leader pays its successor neither a place nor the racetrack");
    Check(Near(Value(Channel::FormationKeeping, promoted, AfterOneStep(promoted), Side::Blue, 1), 0.0), "the new leader has no place to hold");
    Check(Value(Channel::PatrolTracking, promoted, AfterOneStep(promoted), Side::Blue, 1) > 0.0, "it is paid by the racetrack instead");
}

void Separation()
{
    GameState const before = PatrolInPlace();
    Check(Near(Value(Channel::Separation, before, before, Side::Blue, 0), 0.0),
        "a wedge at its distances holds no separation risk");
    GameState converging = before;
    Team& team = converging.TeamOf(Side::Blue);
    // Slot 1 400 m ahead of slot 0, flying straight back at it: they meet in two seconds.
    team.units[1].flight.position = team.units[0].flight.position + Vec3{0.0, 400.0, 0.0};
    team.units[1].flight.velocity = {0.0, -100.0, 0.0};
    Check(Near(Value(Channel::Separation, before, converging, Side::Blue, 0), -Step, 1e-12),
        "a collision course within the horizon is the full risk");
    Check(Near(Value(Channel::Separation, before, converging, Side::Blue, 1), -Step, 1e-12), "for both aircraft");
    // Passing 75 m beside: half the minimum, half the risk.
    team.units[1].flight.position = team.units[0].flight.position + Vec3{75.0, 400.0, 0.0};
    Check(Near(Value(Channel::Separation, before, converging, Side::Blue, 0), -0.5 * Step, 1e-9),
        "a pass at half the minimum is half the risk");
    // The same geometry 30 s away is beyond the horizon.
    team.units[1].flight.position = team.units[0].flight.position + Vec3{0.0, 6000.0, 0.0};
    Check(Near(Value(Channel::Separation, before, converging, Side::Blue, 0), 0.0), "beyond the horizon: no risk");
    team.units[1].flight.position = team.units[0].flight.position + Vec3{0.0, 400.0, 0.0};
    LoseUnit(team, 1, LossCause::Boundary);
    Check(Near(Value(Channel::Separation, before, converging, Side::Blue, 0), 0.0), "a lost teammate is no risk");
}

void MissionOutcomeAndTimeout()
{
    GameState const before = PatrolInPlace();
    GameState success = before;
    success.outcome = Outcome::MissionSuccess;
    GameState defeat = before;
    defeat.outcome = Outcome::Defeat;
    GameState timeLimit = before;
    timeLimit.outcome = Outcome::TimeLimit;
    for (std::size_t slot = 0; slot < 3; ++slot)
    {
        Check(Near(Value(Channel::MissionOutcome, before, success, Side::Blue, slot), 1.0), "success: +1 for the team");
        Check(Near(Value(Channel::MissionOutcome, before, defeat, Side::Blue, slot), -1.0), "defeat: -1 for the team");
        Check(Near(Value(Channel::MissionOutcome, before, timeLimit, Side::Blue, slot), 0.0), "a draw: 0");
        Check(Near(Value(Channel::Timeout, before, timeLimit, Side::Blue, slot), -1.0),
            "time limit without the mission accomplished: -1");
        Check(Near(Value(Channel::Timeout, before, success, Side::Blue, slot), 0.0), "no timeout on a success");
    }
    GameState flight = before;
    flight.mission = Mission::Fly;
    flight.outcome = Outcome::TimeLimit;
    Check(Near(Value(Channel::Timeout, before, flight, Side::Blue, 0), 0.0),
        "a stage without mission is not penalized at the time limit");
}

/** @brief Discounted sum of a channel along a sequence of states. */
double DiscountedSum(Channel channel, std::vector<GameState> const& states, std::size_t slot)
{
    double sum = 0.0;
    double discount = 1.0;
    for (std::size_t index = 0; index + 1 < states.size(); ++index)
    {
        sum += discount * Value(channel, states[index], states[index + 1], Side::Blue, slot);
        discount *= Rewards.gamma;
    }
    return sum;
}

/** @brief Potentials telescope: their discounted sum depends on the ends only and is bounded by 1. */
void PotentialsTelescope()
{
    std::vector<GameState> states;
    GameState state = PatrolInPlace();
    for (int step = 0; step < 400; ++step)
    {
        Team& team = state.TeamOf(Side::Blue);
        // An erratic flight: positions, speeds and heights wander in and out of every band.
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            double const phase = 0.07 * step + 1.7 * static_cast<double>(slot);
            team.units[slot].flight.position = team.units[slot].flight.position
                + Vec3{90.0 * std::sin(phase), 70.0 * std::cos(1.3 * phase), 40.0 * std::sin(0.5 * phase)};
            team.units[slot].flight.airspeed = 100.0 + 60.0 * std::sin(0.9 * phase);
        }
        states.push_back(state);
    }
    for (Channel const channel : {Channel::SpeedAltitudeBand})
    {
        for (std::size_t slot = 0; slot < 3; ++slot)
        {
            double const sum = DiscountedSum(channel, states, slot);
            double const ends = std::pow(Rewards.gamma, static_cast<double>(states.size() - 1))
                * Potential(channel, states.back(), slot) - Potential(channel, states.front(), slot);
            Check(Near(sum, ends, 1e-9), "the discounted sum of a potential channel depends on its ends only");
            Check(std::abs(sum) <= 1.0 + 1e-9, "so it stays within the channel's weight");
        }
    }
}

/**
 * @brief With the lap within the learner's horizon, finishing it pays more than orbiting on
 *        the racetrack or flying the same path just above the floor.
 * @details The comparison uses the discounted return, the quantity PPO maximizes. A lap lasts
 * about two minutes, longer than the discount's horizon, so the three flights start with
 * every gate but the last already crossed.
 */
void ExpectedBehaviourPaysMore()
{
    std::array<double, ChannelCount> const weights = task::TaskLayout::Reward::DefaultWeights;
    auto const discountedReturn = [&weights](std::vector<GameState> const& states) {
        double sum = 0.0;
        double discount = 1.0;
        for (std::size_t index = 0; index + 1 < states.size(); ++index)
        {
            RewardContext const context{states[index], states[index + 1], Side::Blue, 0, *Settings, Rewards};
            sum += discount * WeightedReward(AllChannels(context), weights, Rewards);
            discount *= Rewards.gamma;
        }
        return sum;
    };
    constexpr double Spacing = 10.0;
    constexpr int Steps = 300;
    // The leader has flown the racetrack up to 300 m before the gate that closes its lap.
    GameState start = StateWithTeam(*Settings, Side::Blue, 1);
    Team& team = start.TeamOf(Side::Blue);
    Racetrack const track = team.patrols[0].track;
    double const gateSpacing = LapLength(track) / Settings->arena.patrol.lap.gates;
    double const startArc = gateSpacing + LapLength(track) - 300.0;
    for (double arc = 0.0; arc <= startArc; arc += Spacing)
    {
        team.units[0].flight.position = PointOnTrack(track, arc);
        TrackLaps(team, Settings->arena.patrol);
    }
    Check(team.patrols[0].laps == 0 && team.patrols[0].lap.gatesCrossed == Settings->arena.patrol.lap.gates - 1,
        "every gate but the last is crossed");
    std::vector<GameState> lapping{start};
    std::vector<GameState> orbiting{start};
    std::vector<GameState> skimming{start};
    Vec3 const from = team.units[0].flight.position;
    for (int step = 1; step <= Steps; ++step)
    {
        if (lapping.back().outcome == Outcome::Running)
        {
            GameState next = lapping.back();
            Team& lappingTeam = next.TeamOf(Side::Blue);
            lappingTeam.units[0].events = UnitStepEvents{};
            lappingTeam.units[0].flight.position = PointOnTrack(track, startArc + Spacing * step);
            TrackLaps(lappingTeam, Settings->arena.patrol);
            DecideOutcome(next, Settings->arena.patrol);
            lapping.push_back(next);
        }
        // A tight orbit that touches the racetrack where the three flights start.
        GameState orbit = orbiting.back();
        orbit.TeamOf(Side::Blue).units[0].events = UnitStepEvents{};
        orbit.TeamOf(Side::Blue).units[0].flight.position =
            from + Vec3{-300.0 * (1.0 - std::cos(0.03 * step)), 300.0 * std::sin(0.03 * step), 0.0};
        TrackLaps(orbit.TeamOf(Side::Blue), Settings->arena.patrol);
        orbiting.push_back(orbit);
        // The lap's path, flown 20 m above the floor: outside the racetrack's corridor.
        GameState skim = skimming.back();
        Vec3 low = PointOnTrack(track, startArc + Spacing * step);
        low.z = start.arena.floor + 20.0;
        skim.TeamOf(Side::Blue).units[0].events = UnitStepEvents{};
        skim.TeamOf(Side::Blue).units[0].flight.position = low;
        TrackLaps(skim.TeamOf(Side::Blue), Settings->arena.patrol);
        skimming.push_back(skim);
    }
    Check(lapping.back().outcome == Outcome::MissionSuccess, "finishing the lap accomplishes the mission");
    // The lap's +1 is paid gate by gate: only the forward flight inside the corridor earns any of it.
    auto const lapChannel = [&](std::vector<GameState> const& states) {
        double sum = 0.0;
        for (std::size_t index = 0; index + 1 < states.size(); ++index)
        {
            RewardContext const context{states[index], states[index + 1], Side::Blue, 0, *Settings, Rewards};
            sum += ChannelValue(Channel::LapCompleted, context);
        }
        return sum;
    };
    Check(Near(lapChannel(lapping), 1.0 / Settings->arena.patrol.lap.gates), "the gate that closes the lap pays its share");
    // The gates of the broken lap had been paid while it was flown: they are given back.
    double const broken = -static_cast<double>(Settings->arena.patrol.lap.gates - 1) / Settings->arena.patrol.lap.gates;
    Check(Near(lapChannel(orbiting), broken) && Near(lapChannel(skimming), broken),
        "an orbit and a path outside the corridor break the lap and give back what its gates earned");
    Check(orbiting.back().TeamOf(Side::Blue).patrols[0].laps == 0, "the orbit validates no lap");
    Check(skimming.back().TeamOf(Side::Blue).patrols[0].laps == 0, "a lap under the corridor is not validated");
    double const lap = discountedReturn(lapping);
    Check(lap > discountedReturn(orbiting) + 5.0, "finishing the lap pays more than orbiting on the racetrack");
    Check(lap > discountedReturn(skimming) + 5.0, "and more than the same path flown just above the floor");
}

/** @brief The same events, seen from the half-turned game by the red camp, have the same value. */
void BothCampsAreValuedAlike()
{
    GameState blueBefore = PatrolInPlace();
    GameState blueAfter = blueBefore;
    Team& blues = blueAfter.TeamOf(Side::Blue);
    blues.units[0].flight.position = blues.units[0].flight.position + Vec3{15.0, 9.0, -3.0};
    blues.units[1].flight.position = blues.units[1].flight.position + Vec3{-40.0, 30.0, 60.0};
    blues.units[1].flight.airspeed = 55.0;
    blues.units[0].action = {0.3, -0.2, 0.0, 0.1};
    blues.units[0].events.gatesValidated = 1;
    LoseUnit(blues, 2, LossCause::Collision);
    auto const mirror = [](GameState const& state) {
        GameState mirrored = state;
        mirrored.teams[TeamIndex(Side::Red)] = state.TeamOf(Side::Blue);
        mirrored.teams[TeamIndex(Side::Blue)] = Team{};
        Team& reds = mirrored.TeamOf(Side::Red);
        for (std::size_t slot = 0; slot < reds.count; ++slot)
        {
            reds.units[slot].flight.position = ppo::shared::math3d::HalfTurn(reds.units[slot].flight.position);
            reds.units[slot].flight.velocity = ppo::shared::math3d::HalfTurn(reds.units[slot].flight.velocity);
            reds.units[slot].flight.attitude.heading =
                ppo::shared::math3d::HalfTurnHeading(reds.units[slot].flight.attitude.heading);
        }
        for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
        {
            reds.patrols[patrol].track = MakeRacetrack(Settings->arena.patrol, mirrored.arena, Side::Red, patrol);
        }
        return mirrored;
    };
    GameState const redBefore = mirror(blueBefore);
    GameState const redAfter = mirror(blueAfter);
    for (std::size_t slot = 0; slot < 3; ++slot)
    {
        for (std::size_t channel = 0; channel < ChannelCount; ++channel)
        {
            Check(Near(Value(static_cast<Channel>(channel), blueBefore, blueAfter, Side::Blue, slot),
                      Value(static_cast<Channel>(channel), redBefore, redAfter, Side::Red, slot), 1e-9),
                std::string("channel ") + task::TaskLayout::Reward::Names[channel] + " values both camps alike");
        }
    }
}

/** @brief A two-against-two combat: the first Blue on the first Red's tail, within the reach of its gun. */
GameState Dogfight()
{
    GameState state = CombatState(*Settings, 2, 2);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Unit& red = state.TeamOf(Side::Red).units[0];
    blue.flight.position = {0.0, 0.0, 1500.0};
    blue.flight.attitude = {0.0, 0.0, 0.0};
    blue.flight.velocity = {100.0, 0.0, 0.0};
    red.flight.position = {500.0, 0.0, 1500.0};
    red.flight.attitude = {0.0, 0.0, 0.0};
    red.flight.velocity = {100.0, 0.0, 0.0};
    return state;
}

/** @brief The events of the missiles: hits dealt and taken, a Red out of the game. */
void CombatEvents()
{
    GameState const before = Dogfight();
    GameState after = before;
    Team& blues = after.TeamOf(Side::Blue);
    blues.units[0].events.hitsDealt = 1;
    blues.units[0].events.missileHits = 1;
    blues.units[1].events.hitsTaken = 1;
    Check(Near(Value(Channel::HitDealt, before, after, Side::Blue, 0), 1.0), "+1 per missile hit on an enemy aircraft");
    Check(Near(Value(Channel::HitDealt, before, after, Side::Blue, 1), 0.0), "a teammate's hits are not mine");
    Check(Near(Value(Channel::HitTaken, before, after, Side::Blue, 1), -1.0), "-1 per hit received");
    Check(Near(Value(Channel::HitTaken, before, after, Side::Blue, 0), 0.0), "the launcher did not receive the hit");
    Check(Near(Value(Channel::RedNeutralization, before, after, Side::Blue, 0), 0.0), "no Red lost, nothing");

    GameState down = before;
    LoseUnit(down.TeamOf(Side::Red), 0, LossCause::Shot);
    Check(Near(Value(Channel::RedNeutralization, before, down, Side::Blue, 0), 0.5)
            && Near(Value(Channel::RedNeutralization, before, down, Side::Blue, 1), 0.5),
        "a Red out of the game pays 1 / Reds to every Blue that acted");
    GameState next = down;
    next.TeamOf(Side::Red).lossesThisStep = 0;
    Check(Near(Value(Channel::RedNeutralization, down, next, Side::Blue, 0), 0.0), "the loss pays at the step it happened, once");
    GameState shotDown = before;
    LoseUnit(shotDown.TeamOf(Side::Blue), 1, LossCause::Shot);
    Check(Near(Value(Channel::OwnLoss, before, shotDown, Side::Blue, 1), -1.0)
            && Near(Value(Channel::OutOfArena, before, shotDown, Side::Blue, 1), 0.0),
        "being shot down is an own loss, not an arena exit");
    GameState won = before;
    won.outcome = Outcome::Victory;
    Check(Near(Value(Channel::MissionOutcome, before, won, Side::Blue, 0), 1.0), "+1 for a victory");
    Check(Near(Value(Channel::Timeout, before, won, Side::Blue, 0), 0.0), "no timeout penalty on a victory");
    GameState draw = before;
    draw.outcome = Outcome::TimeLimit;
    Check(Near(Value(Channel::Timeout, before, draw, Side::Blue, 0), -1.0)
            && Near(Value(Channel::MissionOutcome, before, draw, Side::Blue, 0), 0.0),
        "a draw at the time limit: the timeout penalty, no outcome");
}

/** @brief The launch position of the Blue of slot `slot`, in [0, 1]: Engagement's potential plus 1, while an enemy is alive. */
double LaunchPosition(GameState const& state, std::size_t slot)
{
    return Potential(Channel::Engagement, state, slot) + 1.0;
}

/** @brief The distance under which the reference launches the Blues' missile. */
double LaunchDistance()
{
    return Settings->blue.missile.launchDistance;
}

/** @brief The pursuit part of Engagement: the channel without the shaping of its launch-position potential. */
double Pursuit(GameState const& before, GameState const& after, std::size_t slot)
{
    return Value(Channel::Engagement, before, after, Side::Blue, slot)
        - (Rewards.gamma * Potential(Channel::Engagement, after, slot) - Potential(Channel::Engagement, before, slot));
}

/**
 * @brief Pursuit, the other part of Engagement: the metres the team really closes on the living
 *        enemies, down to the launch distance of its missiles; no target is assigned.
 */
void PursuitProgress()
{
    double const scale = Rewards.engagementScale;
    // One Blue and one Red, 6 km ahead and 500 m higher: far beyond any launch position.
    GameState far = CombatState(*Settings, 1, 1);
    Unit& hunter = far.TeamOf(Side::Blue).units[0];
    hunter.flight.position = {0.0, 0.0, 1500.0};
    hunter.flight.attitude = {0.0, 0.0, 0.0};
    far.TeamOf(Side::Red).units[0].flight.position = {6000.0, 0.0, 2000.0};
    GameState closer = far;
    closer.TeamOf(Side::Blue).units[0].flight.position = {12.0, 0.0, 1500.0};
    double const gained = std::hypot(6000.0, 500.0) - std::hypot(5988.0, 500.0);
    double const tolerance = 1e-9;
    Check(Near(Pursuit(far, closer, 0), gained / scale, tolerance), "closing on a distant enemy pays the metres closed over the scale");
    Check(Near(Pursuit(closer, far, 0), -Pursuit(far, closer, 0), 1e-9), "opening out gives back what closing in paid");
    GameState higher = far;
    higher.TeamOf(Side::Blue).units[0].flight.position = {0.0, 0.0, 1512.0};
    Check(Pursuit(far, higher, 0) > 0.0, "climbing towards a higher enemy is progress: the distance is in three dimensions");
    // The enemy is taken where it really is: following it at the same distance pays nothing.
    GameState followed = closer;
    followed.TeamOf(Side::Red).units[0].flight.position = {6012.0, 0.0, 2000.0};
    Check(Near(Pursuit(far, followed, 0), 0.0, 1e-9), "following an enemy at the same distance pays nothing");
    GameState fallen = closer;
    LoseUnit(fallen.TeamOf(Side::Red), 0, LossCause::Shot);
    Check(Near(Pursuit(far, fallen, 0), 0.0, 1e-12), "an enemy lost during the step is not pursued");
    Check(Near(Pursuit(fallen, fallen, 0), 0.0, 1e-12), "without a living enemy there is no pursuit");
    // Within the launch distance there is nothing left to close.
    GameState within = far;
    within.TeamOf(Side::Red).units[0].flight.position = {400.0, 0.0, 1500.0};
    GameState nearer = within;
    nearer.TeamOf(Side::Blue).units[0].flight.position = {12.0, 0.0, 1500.0};
    Check(Near(Pursuit(within, nearer, 0), 0.0, 1e-12), "within the launch distance, coming nearer pays nothing more");
    // A whole approach pays the distance closed down to the launch distance, whatever the path: about 4.8 km here.
    std::vector<GameState> approach{far};
    for (int step = 0; step < 500; ++step)
    {
        GameState next = approach.back();
        next.TeamOf(Side::Blue).units[0].flight.position.x += 11.0 + 6.0 * std::sin(0.3 * step);
        next.TeamOf(Side::Blue).units[0].flight.position.z += 1.0;
        approach.push_back(next);
    }
    double paid = 0.0;
    for (std::size_t index = 0; index + 1 < approach.size(); ++index)
    {
        paid += Pursuit(approach[index], approach[index + 1], 0);
    }
    double const reach = LaunchDistance();
    Check(paid > (std::hypot(6000.0, 500.0) - reach - 200.0) / scale && paid < std::hypot(6000.0, 500.0) / scale,
        "an approach pays the distance closed down to the launch distance, once");

    // What the enemy closes by itself is not the team's: a Blue that waits earns nothing, one
    // that flees a faster pursuer pays what it opened by itself, one that meets it has its own part.
    GameState oncoming = far;
    oncoming.TeamOf(Side::Red).units[0].flight.position.x -= 10.0;
    Check(Near(Pursuit(far, oncoming, 0), 0.0, 1e-9), "an enemy that comes by itself pays nothing");
    GameState fleeing = oncoming;
    fleeing.TeamOf(Side::Blue).units[0].flight.position.x -= 6.0;
    double const fled = std::hypot(6006.0, 500.0) - std::hypot(6000.0, 500.0);
    Check(Near(Pursuit(far, fleeing, 0), -fled / scale, tolerance), "fleeing a pursuer that catches up costs the metres fled");
    GameState meeting = oncoming;
    meeting.TeamOf(Side::Blue).units[0].flight.position.x += 10.0;
    double const met = std::hypot(6000.0, 500.0) - std::hypot(5990.0, 500.0);
    Check(Near(Pursuit(far, meeting, 0), met / scale, tolerance), "meeting it pays the Blue's own metres, not the enemy's");
    GameState outrun = far;
    outrun.TeamOf(Side::Blue).units[0].flight.position.x += 10.0;
    outrun.TeamOf(Side::Red).units[0].flight.position.x += 14.0;
    double const opened = std::hypot(6004.0, 500.0) - std::hypot(6000.0, 500.0);
    Check(Near(Pursuit(far, outrun, 0), -opened / scale, tolerance), "an enemy that opens out gives back what closing in paid");

    // Two Blues and two Reds: each enemy counts the Blue nearest to it, the value is the mean, shared by the team.
    GameState team = CombatState(*Settings, 2, 2);
    team.TeamOf(Side::Blue).units[0].flight.position = {0.0, 0.0, 1500.0};
    team.TeamOf(Side::Blue).units[1].flight.position = {0.0, 4000.0, 1500.0};
    team.TeamOf(Side::Red).units[0].flight.position = {6000.0, 0.0, 1500.0};
    team.TeamOf(Side::Red).units[1].flight.position = {6000.0, 4000.0, 1500.0};
    GameState oneCloses = team;
    oneCloses.TeamOf(Side::Blue).units[0].flight.position = {10.0, 0.0, 1500.0};
    double const first = Pursuit(team, oneCloses, 0);
    Check(Near(first, 0.5 * 10.0 / scale, 1e-9), "one enemy closed on out of two: half the progress");
    Check(Near(Pursuit(team, oneCloses, 1), first, 1e-9), "the progress of the team goes to each of its aircraft");
    GameState bothClose = oneCloses;
    bothClose.TeamOf(Side::Blue).units[1].flight.position = {10.0, 4000.0, 1500.0};
    Check(Near(Pursuit(team, bothClose, 0), 10.0 / scale, 1e-9), "both enemies closed on: the whole progress");
}

/**
 * @brief Pursuit cannot be earned without closing in: a step across the line of sight, a come
 *        and go, an enemy that is not there yet, the loss of the nearest aircraft and the size
 *        of the team leave nothing to collect.
 */
void PursuitPaysTheApproachOnly()
{
    double const scale = Rewards.engagementScale;
    double const stride = 12.0;
    GameState far = CombatState(*Settings, 1, 1);
    far.TeamOf(Side::Blue).units[0].flight.position = {0.0, 0.0, 1500.0};
    far.TeamOf(Side::Blue).units[0].flight.attitude = {0.0, 0.0, 0.0};
    far.TeamOf(Side::Red).units[0].flight.position = {6000.0, 0.0, 1500.0};

    // Across the line of sight nothing is closed: the step opens the distance by a second-order amount.
    GameState across = far;
    across.TeamOf(Side::Blue).units[0].flight.position.y += stride;
    double const opened = std::hypot(6000.0, stride) - 6000.0;
    Check(Near(Pursuit(far, across, 0), -opened / scale, 1e-9), "a step across the line of sight pays nothing");
    Check(Pursuit(far, across, 0) <= 0.0 && Pursuit(far, across, 0) > -0.01 * stride / scale, "and costs next to nothing");

    // A come and go gives back what it took: only the discount separates the two halves.
    std::vector<GameState> swinging{far};
    std::vector<GameState> closing{far};
    int const steps = 300;
    for (int step = 0; step < steps; ++step)
    {
        GameState next = swinging.back();
        next.TeamOf(Side::Blue).units[0].flight.position.x += (step % 2 == 0) ? stride : -stride;
        swinging.push_back(next);
        GameState nearer = closing.back();
        nearer.TeamOf(Side::Blue).units[0].flight.position.x += stride;
        closing.push_back(nearer);
    }
    double swung = 0.0;
    double swungDiscounted = 0.0;
    double closedDiscounted = 0.0;
    double discount = 1.0;
    for (int step = 0; step < steps; ++step)
    {
        double const value = Pursuit(swinging[step], swinging[step + 1], 0);
        swung += value;
        swungDiscounted += discount * value;
        closedDiscounted += discount * Pursuit(closing[step], closing[step + 1], 0);
        discount *= Rewards.gamma;
    }
    Check(Near(swung, 0.0, 1e-9), "a come and go pays nothing in the end");
    double const cycles = 0.5 * steps;
    Check(swungDiscounted >= 0.0 && swungDiscounted <= cycles * (1.0 - Rewards.gamma) * stride / scale + 1e-12,
        "discounted, each come and go keeps at most the discount of one step on its stride");
    Check(swungDiscounted < 0.01 * closedDiscounted, "a hundred times less than the same steps spent closing in");

    // A Red that has not arrived is in no rule: nothing is pursued before it comes, nor at the step it comes.
    GameState awaited = far;
    Unit& late = awaited.TeamOf(Side::Red).units[0];
    late.present = false;
    late.alive = false;
    late.pending = true;
    GameState awaitedNearer = awaited;
    awaitedNearer.TeamOf(Side::Blue).units[0].flight.position.x += stride;
    Check(Pursuit(awaited, awaitedNearer, 0) == 0.0, "a Red that has not arrived is not pursued");
    GameState arrived = far;
    arrived.TeamOf(Side::Blue).units[0].flight.position.x += stride;
    Check(Pursuit(awaited, arrived, 0) == 0.0, "its arrival is no distance closed or opened");
    Check(Near(Pursuit(far, arrived, 0), stride / scale, 1e-9), "from the next step on it is pursued like any other");

    // The nearest Blue lost during the step: its mate, farther, did not move, so nothing was opened.
    GameState pair = CombatState(*Settings, 2, 1);
    pair.TeamOf(Side::Blue).units[0].flight.position = {3000.0, 0.0, 1500.0};
    pair.TeamOf(Side::Blue).units[1].flight.position = {0.0, 0.0, 1500.0};
    pair.TeamOf(Side::Red).units[0].flight.position = {6000.0, 0.0, 1500.0};
    GameState bereft = pair;
    LoseUnit(bereft.TeamOf(Side::Blue), 0, LossCause::Shot);
    Check(Pursuit(pair, bereft, 1) == 0.0, "the loss of the nearest aircraft is not read as distance opened");
    GameState alone = bereft;
    alone.TeamOf(Side::Blue).units[1].flight.position.x += stride;
    Check(Near(Pursuit(bereft, alone, 1), stride / scale, 1e-9), "the aircraft left takes the pursuit over from where it is");

    // The same metres closed by the nearest aircraft pay the same in a team of one, two or four.
    for (std::size_t blues : {std::size_t{2}, std::size_t{4}})
    {
        GameState team = CombatState(*Settings, blues, 1);
        for (std::size_t slot = 0; slot < blues; ++slot)
        {
            team.TeamOf(Side::Blue).units[slot].flight.position = {-500.0 * static_cast<double>(slot), 0.0, 1500.0};
        }
        team.TeamOf(Side::Red).units[0].flight.position = {6000.0, 0.0, 1500.0};
        GameState nearer = team;
        nearer.TeamOf(Side::Blue).units[0].flight.position.x += stride;
        Check(Near(Pursuit(team, nearer, blues - 1), stride / scale, 1e-9), "the size of the team does not change what an approach pays");
    }
}

/**
 * @brief The launch position of Engagement: how near the launch distance of the missile the
 *        best enemy is, times how well the nose points at it; a potential, no target is assigned.
 */
void EngagementShaping()
{
    // The second Red of the dogfight is out of the game: one enemy, on the nose, within the launch distance.
    GameState single = Dogfight();
    LoseUnit(single.TeamOf(Side::Red), 1, LossCause::Shot);
    GameState const tail = single;
    double const onNose = LaunchPosition(tail, 0);
    Check(Near(onNose, 1.0, 1e-6), "nose on an enemy within the launch distance: 1");
    GameState aside = tail;
    aside.TeamOf(Side::Blue).units[0].flight.attitude.heading = 0.5;
    Check(Near(LaunchPosition(aside, 0), 1.0 - 0.5 / ppo::shared::math3d::Pi, 1e-3), "linear in the angle off the line of sight");
    GameState behind = tail;
    behind.TeamOf(Side::Blue).units[0].flight.attitude.heading = ppo::shared::math3d::Pi;
    Check(Near(LaunchPosition(behind, 0), 0.0, 1e-6), "an enemy behind: 0");
    // Beyond the launch distance the potential decreases with the metres left to close: one half one scale away.
    GameState far = tail;
    far.TeamOf(Side::Red).units[0].flight.position = {LaunchDistance() + Rewards.engagementScale, 0.0, 1500.0};
    Check(Near(LaunchPosition(far, 0), 0.5 * onNose, 0.01), "one scale beyond the launch distance: one half");
    GameState farther = tail;
    farther.TeamOf(Side::Red).units[0].flight.position = {LaunchDistance() + 6.0 * Rewards.engagementScale, 0.0, 1500.0};
    Check(LaunchPosition(farther, 0) > 0.0 && LaunchPosition(farther, 0) < LaunchPosition(far, 0),
        "an enemy across the arena still has a potential, a smaller one");
    // The best of the enemies counts: a second Red, off the nose, changes nothing.
    GameState two = Dogfight();
    two.TeamOf(Side::Red).units[1].flight.position = {300.0, 300.0, 1500.0};
    Check(Near(LaunchPosition(two, 0), onNose, 1e-9), "the best enemy is the one that counts");
    GameState lost = tail;
    LoseUnit(lost.TeamOf(Side::Red), 0, LossCause::Shot);
    Check(Potential(Channel::Engagement, lost, 0) == 0.0, "a lost enemy is no target");
    // The shaping telescopes like every potential: closing in pays, breaking away costs.
    Check(Value(Channel::Engagement, far, tail, Side::Blue, 0) > 0.4 && Value(Channel::Engagement, tail, far, Side::Blue, 0) < -0.4,
        "gaining a launch position pays what losing it costs");
    GameState over = tail;
    over.outcome = Outcome::Victory;
    Check(Near(Value(Channel::Engagement, tail, over, Side::Blue, 0), 1.0 - onNose, 1e-9), "a terminal state carries no potential: the potential held is given back");

    // Following an enemy at a constant distance pays nothing: only the distance closed does.
    GameState chase = CombatState(*Settings, 1, 1);
    chase.TeamOf(Side::Blue).units[0].flight.position = {0.0, 0.0, 1500.0};
    chase.TeamOf(Side::Blue).units[0].flight.attitude = {0.0, 0.0, 0.0};
    chase.TeamOf(Side::Red).units[0].flight.position = {4000.0, 0.0, 1500.0};
    std::vector<GameState> following{chase};
    std::vector<GameState> closing{chase};
    for (int step = 0; step < 600; ++step)
    {
        GameState next = following.back();
        next.TeamOf(Side::Blue).units[0].flight.position.x += 10.0;
        next.TeamOf(Side::Red).units[0].flight.position.x += 10.0;
        following.push_back(next);
        GameState nearer = closing.back();
        nearer.TeamOf(Side::Blue).units[0].flight.position.x += 13.0;
        nearer.TeamOf(Side::Red).units[0].flight.position.x += 10.0;
        closing.push_back(nearer);
    }
    // Its shaping telescopes to gamma^T Phi_T - Phi_0, whatever the path: no pursuit is paid on top.
    double const shaping = std::pow(Rewards.gamma, static_cast<double>(following.size() - 1)) * Potential(Channel::Engagement, following.back(), 0)
        - Potential(Channel::Engagement, following.front(), 0);
    Check(Near(DiscountedSum(Channel::Engagement, following, 0), shaping, 1e-9),
        "a minute behind an enemy at the same distance earns its potential's shaping only");
    Check(DiscountedSum(Channel::Engagement, closing, 0) > DiscountedSum(Channel::Engagement, following, 0) + 0.05,
        "the same minute spent closing in pays more");
    Check(Value(Channel::Engagement, chase, closing[1], Side::Blue, 0) > Value(Channel::Engagement, chase, following[1], Side::Blue, 0),
        "and so does each of its steps");
}

/** @brief EnergyAdvantage: the height of energy held over the nearest enemy, speeds and heights taken within the band. */
void EnergyAdvantage()
{
    GameState const level = Dogfight();
    Check(Near(Potential(Channel::EnergyAdvantage, level, 0), 0.0, 1e-9), "same height and speed as the enemy: 0");
    GameState higher = level;
    higher.TeamOf(Side::Blue).units[0].flight.position.z += 0.5 * Rewards.energyScale;
    Check(Near(Potential(Channel::EnergyAdvantage, higher, 0), 0.5, 1e-9), "half a scale higher than the enemy: 0.5");
    Check(Near(ChannelPotential(Channel::EnergyAdvantage, higher, Side::Red, 0, *Settings, Rewards), -0.5, 1e-9),
        "the enemy reads the same difference reversed");
    GameState faster = level;
    faster.TeamOf(Side::Blue).units[0].flight.airspeed = 120.0;
    double const gain = (120.0 * 120.0 - 100.0 * 100.0) / (2.0 * ppo::shared::math3d::StandardGravity);
    Check(Near(Potential(Channel::EnergyAdvantage, faster, 0), gain / Rewards.energyScale, 1e-9),
        "speed counts as the height it would give: v squared / 2g");
    // Nothing is gained outside the band asked of the aircraft.
    GameState top = level;
    top.TeamOf(Side::Blue).units[0].flight.position.z = Rewards.altitudeBand.maximum;
    top.TeamOf(Side::Blue).units[0].flight.airspeed = Rewards.airspeedBand.maximum;
    GameState beyond = top;
    beyond.TeamOf(Side::Blue).units[0].flight.position.z += 800.0;
    beyond.TeamOf(Side::Blue).units[0].flight.airspeed += 40.0;
    Check(Near(Potential(Channel::EnergyAdvantage, beyond, 0), Potential(Channel::EnergyAdvantage, top, 0), 1e-12),
        "climbing or accelerating out of the band adds nothing");
    Check(Potential(Channel::EnergyAdvantage, top, 0) <= 1.0, "the advantage is bounded by 1");
    GameState low = level;
    low.TeamOf(Side::Blue).units[0].flight.position.z = Rewards.altitudeBand.minimum;
    low.TeamOf(Side::Red).units[0].flight.position.z = Rewards.altitudeBand.maximum;
    low.TeamOf(Side::Red).units[1].flight.position.z = Rewards.altitudeBand.maximum;
    Check(Near(Potential(Channel::EnergyAdvantage, low, 0), -1.0, 1e-9), "and by -1");
    // The nearest living enemy is the one compared with.
    GameState two = level;
    two.TeamOf(Side::Red).units[1].flight.position = {200.0, 0.0, 1500.0 + 0.3 * Rewards.energyScale};
    Check(Near(Potential(Channel::EnergyAdvantage, two, 0), -0.3, 1e-9), "the nearest enemy is the one compared with");
    LoseUnit(two.TeamOf(Side::Red), 1, LossCause::Shot);
    Check(Near(Potential(Channel::EnergyAdvantage, two, 0), 0.0, 1e-9), "a lost enemy is not compared with");
    LoseUnit(two.TeamOf(Side::Red), 0, LossCause::Shot);
    Check(Potential(Channel::EnergyAdvantage, two, 0) == 0.0, "without a living enemy there is no advantage");
    GameState const patrol = PatrolInPlace();
    Check(Value(Channel::EnergyAdvantage, patrol, patrol, Side::Blue, 0) == 0.0, "nor in a stage without enemies");
    Check(Near(Value(Channel::EnergyAdvantage, level, higher, Side::Blue, 0), 0.5 * Rewards.gamma, 1e-9)
            && Near(Value(Channel::EnergyAdvantage, higher, level, Side::Blue, 0), -0.5, 1e-9),
        "gaining the advantage pays what losing it costs");
}

/** @brief EnergyAdvantage telescopes over an erratic combat: no flight earns more than its weight. */
void EnergyAdvantageTelescopes()
{
    std::vector<GameState> states;
    GameState state = Dogfight();
    for (int step = 0; step < 400; ++step)
    {
        for (Side const side : {Side::Blue, Side::Red})
        {
            Team& team = state.TeamOf(side);
            for (std::size_t slot = 0; slot < team.count; ++slot)
            {
                double const phase = 0.05 * step + 1.3 * static_cast<double>(slot) + (side == Side::Red ? 0.7 : 0.0);
                team.units[slot].flight.position = team.units[slot].flight.position
                    + Vec3{60.0 * std::sin(phase), 80.0 * std::cos(0.8 * phase), 30.0 * std::sin(0.6 * phase)};
                team.units[slot].flight.airspeed = 100.0 + 50.0 * std::sin(1.1 * phase);
                team.units[slot].flight.attitude.heading = 2.0 * std::sin(0.4 * phase);
            }
        }
        if (step == 250)
        {
            LoseUnit(state.TeamOf(Side::Red), 0, LossCause::Shot);
        }
        states.push_back(state);
    }
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        double const sum = DiscountedSum(Channel::EnergyAdvantage, states, slot);
        double const ends = std::pow(Rewards.gamma, static_cast<double>(states.size() - 1))
            * Potential(Channel::EnergyAdvantage, states.back(), slot) - Potential(Channel::EnergyAdvantage, states.front(), slot);
        Check(Near(sum, ends, 1e-9), "the discounted sum of the energy advantage depends on its ends only");
        Check(std::abs(sum) <= 2.0 + 1e-9, "so it stays within twice the channel's weight");
    }
}

/** @brief The combat channels weigh against each other as intended (default weights of task.json). */
void CombatCoherence()
{
    auto const weight = [](Channel channel) { return task::TaskLayout::Reward::DefaultWeights[static_cast<std::size_t>(channel)]; };
    // An elimination, the missile's hit and the Red's neutralization, is worth more than all
    // the Engagement shaping of an episode, whose discounted sum is bounded by its weight.
    double const elimination = weight(Channel::HitDealt) + weight(Channel::RedNeutralization);
    Check(elimination > weight(Channel::Engagement), "an elimination outweighs the Engagement shaping of an episode");
    // A trade, one Blue for one Red in a 2v2, pays the team at least what it costs: the launcher
    // has the hit and half the neutralization, its teammate the other half; the lost Blue has
    // its loss and the hit it took. Otherwise avoiding every fight is the better policy.
    double const loss = weight(Channel::OwnLoss) + weight(Channel::HitTaken);
    Check(elimination >= loss, "an elimination pays the team at least what the loss of a Blue costs it");
    // A draw at the time limit, without a fight, costs nearly a defeat: waiting is not a way out.
    Check(weight(Channel::Timeout) >= 0.75 * weight(Channel::MissionOutcome), "a draw costs nearly as much as a defeat");
    Check(weight(Channel::Timeout) < weight(Channel::MissionOutcome), "but less than a defeat");
    // The pursuit is the dense part of a combat, as in BlueDefense: it pays the distance closed
    // once and gives it back to who opens out (PursuitPaysTheApproachOnly), so it cannot be
    // collected instead of the win. A team that closes in and never eliminates ends on the
    // time limit: the elimination, the outcome and the draw avoided separate it from the winner.
    Check(elimination + weight(Channel::MissionOutcome) + weight(Channel::Timeout) > 2.0 * weight(Channel::MissionOutcome),
        "closing in without eliminating leaves more than two outcomes on the table");
}

/** @brief A combat seen from the other camp gives the same values: the functions do not know the camp. */
void CombatSeenByBothCamps()
{
    // Objectives and zones for both camps: a strike, a threat near an objective, a Blue in a zone.
    GameState before = Dogfight();
    before.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, before.arena, Side::Blue)};
    before.objectives[TeamIndex(Side::Red)] = {true, MakeObjective(Settings->arena.objective, before.arena, Side::Red)};
    before.zones[0] = {0.0, 400.0, 1500.0, Side::Blue};
    before.zoneCount = 1;
    GameState after = before;
    Team& blues = after.TeamOf(Side::Blue);
    blues.units[0].flight.attitude.heading = 0.2;
    blues.units[0].events.hitsDealt = 1;
    blues.units[1].events.hitsTaken = 1;
    LoseUnit(after.TeamOf(Side::Red), 1, LossCause::Shot);
    LoseUnit(after.TeamOf(Side::Red), 0, LossCause::Shot);
    after.outcome = Outcome::Victory;
    blues.units[0].events.objectiveHits = 1;
    after.objectives[TeamIndex(Side::Red)].target.hitPoints -= 1;
    GameState const swappedBefore = SwapCamps(*Settings, before);
    GameState const swappedAfter = SwapCamps(*Settings, after);
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        for (std::size_t channel = 0; channel < ChannelCount; ++channel)
        {
            Check(Near(Value(static_cast<Channel>(channel), before, after, Side::Blue, slot),
                      Value(static_cast<Channel>(channel), swappedBefore, swappedAfter, Side::Red, slot), 1e-9),
                std::string("channel ") + task::TaskLayout::Reward::Names[channel] + " values a combat alike for both camps");
        }
    }
    // The losing camp reads the same outcome reversed.
    GameState defeat = before;
    defeat.outcome = Outcome::Victory;
    Check(Near(Value(Channel::MissionOutcome, before, defeat, Side::Red, 0), -1.0), "a blue victory is a red defeat");
}

/** @brief The objective and the zones: a threat near my objective, its destruction, strikes, time in a hostile zone. */
void ObjectiveAndZoneChannels()
{
    GameState before = Dogfight();
    before.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, before.arena, Side::Blue)};
    ppo::shared::world3d::GroundObjective const objective = before.objectives[TeamIndex(Side::Blue)].target;
    double const radius = Settings->arena.objective.threatRadius;
    // No Red within the threat radius: nothing.
    Check(Near(Value(Channel::ThreatContainment, before, before, Side::Blue, 0), 0.0), "no enemy near my objective: no cost");
    GameState threatened = before;
    threatened.TeamOf(Side::Red).units[1].flight.position = {objective.position.x + 0.25 * radius, objective.position.y, 900.0};
    Check(Near(Value(Channel::ThreatContainment, before, threatened, Side::Blue, 0), -0.75 * Step, 1e-9)
            && Near(Value(Channel::ThreatContainment, before, threatened, Side::Blue, 1), -0.75 * Step, 1e-9),
        "an enemy a quarter of the radius from my objective costs 0.75 per second, to the whole team");
    threatened.TeamOf(Side::Red).units[0].flight.position = {objective.position.x, objective.position.y, 700.0};
    Check(Near(Value(Channel::ThreatContainment, before, threatened, Side::Blue, 0), -Step, 1e-9),
        "the deepest enemy counts, at most 1 per second");
    Check(Near(Value(Channel::ThreatContainment, before, threatened, Side::Red, 0), 0.0), "the Reds have no objective to contain a threat to");
    GameState lost = threatened;
    LoseUnit(lost.TeamOf(Side::Red), 0, LossCause::Shot);
    LoseUnit(lost.TeamOf(Side::Red), 1, LossCause::Shot);
    Check(Near(Value(Channel::ThreatContainment, before, lost, Side::Blue, 0), 0.0), "a lost enemy is no threat");

    GameState destroyed = before;
    destroyed.objectives[TeamIndex(Side::Blue)].target.hitPoints = 0;
    destroyed.outcome = Outcome::Defeat;
    Check(Near(Value(Channel::ObjectiveSurvival, before, destroyed, Side::Blue, 0), -1.0)
            && Near(Value(Channel::ObjectiveSurvival, before, destroyed, Side::Blue, 1), -1.0),
        "my objective destroyed: -1 to the whole team");
    Check(Near(Value(Channel::ObjectiveSurvival, destroyed, destroyed, Side::Blue, 0), 0.0), "once, at the step it happens");
    Check(Near(Value(Channel::MissionOutcome, before, destroyed, Side::Blue, 0), -1.0), "and the defeat that goes with it");
    GameState damaged = before;
    damaged.objectives[TeamIndex(Side::Blue)].target.hitPoints -= 3;
    Check(Near(Value(Channel::ObjectiveSurvival, before, damaged, Side::Blue, 0), 0.0), "a damaged objective is not a destroyed one");
    Check(Near(Value(Channel::ThreatContainment, before, destroyed, Side::Blue, 0), 0.0), "nothing left to contain a threat to");

    GameState strike = before;
    strike.TeamOf(Side::Red).units[0].events.objectiveHits = 2;
    Check(Near(Value(Channel::ObjectiveStrike, before, strike, Side::Red, 0), 2.0)
            && Near(Value(Channel::ObjectiveStrike, before, strike, Side::Red, 1), 0.0),
        "+1 per hit on the enemy's objective, for the shooter");

    // A hostile zone: the cost grows with the depth; the zone's damage is the game's, not this channel's.
    GameState zoned = before;
    zoned.zones[0] = {2000.0, 3000.0, Settings->arena.hostileZones.radius, Side::Blue};
    zoned.zoneCount = 1;
    GameState inside = zoned;
    inside.TeamOf(Side::Blue).units[0].flight.position = {2000.0, 3000.0 + 0.5 * zoned.zones[0].radius, 1500.0};
    Check(Near(Value(Channel::RedZoneDepth, zoned, inside, Side::Blue, 0), -0.5 * Step, 1e-9), "halfway to the axis: 0.5 per second");
    inside.TeamOf(Side::Blue).units[0].flight.position = {2000.0, 3000.0, 3500.0};
    Check(Near(Value(Channel::RedZoneDepth, zoned, inside, Side::Blue, 0), -Step, 1e-9), "on the axis, at any height: 1 per second");
    Check(Near(Value(Channel::RedZoneDepth, zoned, inside, Side::Blue, 1), 0.0), "a teammate outside pays nothing");
    GameState redInside = zoned;
    redInside.TeamOf(Side::Red).units[0].flight.position = {2000.0, 3000.0, 1500.0};
    Check(Near(Value(Channel::RedZoneDepth, zoned, redInside, Side::Red, 0), 0.0), "a zone hostile to the Blues costs a Red nothing");
    GameState worn = inside;
    LoseUnit(worn.TeamOf(Side::Blue), 0, LossCause::Zone);
    Check(Near(Value(Channel::OwnLoss, zoned, worn, Side::Blue, 0), -1.0), "an aircraft worn away in a zone is an own loss");
    // Staying in a hostile zone or letting an enemy sit on the objective pays less than not doing so.
    auto const total = [&](GameState const& from, GameState const& to) {
        RewardContext const context{from, to, Side::Blue, 0, *Settings, Rewards};
        return WeightedReward(AllChannels(context), task::TaskLayout::Reward::DefaultWeights, Rewards);
    };
    Check(total(zoned, inside) < total(zoned, zoned), "a step in a hostile zone pays less than the same step outside");
    Check(total(before, threatened) < total(before, before), "a step with an enemy on my objective pays less than without");
}

/** @brief The step's total is clamped; the discount is the learner's. */
void ClampAndDiscount()
{
    ChannelValues raw{};
    raw[static_cast<std::size_t>(Channel::OwnLoss)] = -1.0;
    raw[static_cast<std::size_t>(Channel::MissionOutcome)] = -1.0;
    std::array<double, ChannelCount> weights = task::TaskLayout::Reward::DefaultWeights;
    Check(Near(WeightedReward(raw, weights, Rewards), -20.0), "the reward is the weighted sum of the channels");
    weights[static_cast<std::size_t>(Channel::OwnLoss)] = 1e6;
    Check(Near(WeightedReward(raw, weights, Rewards), -Rewards.stepClamp), "a step's total is clamped");
    std::ifstream training(RepositoryProject() / "training.json");
    nlohmann::json const plan = nlohmann::json::parse(training);
    // A copilot decision spans k steps of the game whose rewards are summed with the step's
    // discount: the learner's discount is that of k steps, so that potentials telescope.
    int const steps = LoadMissionControlSettings(RepositoryProject()).pilotSteps;
    Check(Near(plan.at("ppo").at("gamma").get<double>(), std::pow(Rewards.gamma, steps), 1e-12),
        "training.json's discount is rewards.json's to the power of the steps of a decision");
    // A whole episode of every running cost at its worst stays within weight x duration.
    constexpr double LongestEpisodeSeconds = 600.0;
    for (Channel const channel : {Channel::Separation})
    {
        double const weight = task::TaskLayout::Reward::DefaultWeights[static_cast<std::size_t>(channel)];
        double const worst = weight * Step * (LongestEpisodeSeconds / Step);
        Check(worst <= weight * LongestEpisodeSeconds + 1e-9 && worst < 100.0,
            "a running cost at its worst stays within weight x longest episode");
    }
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakRewardsTests", [] {
        OwnLossAndOutOfArena();
        SpeedAltitudeBand();
        PatrolTrackingAndLap();
        LeaderConvergence();
        PatrolInvariance();
        FormationKeeping();
        Separation();
        MissionOutcomeAndTimeout();
        PotentialsTelescope();
        ExpectedBehaviourPaysMore();
        BothCampsAreValuedAlike();
        CombatEvents();
        PursuitProgress();
        PursuitPaysTheApproachOnly();
        EngagementShaping();
        EnergyAdvantage();
        EnergyAdvantageTelescopes();
        CombatCoherence();
        CombatSeenByBothCamps();
        ObjectiveAndZoneChannels();
        ClampAndDiscount();
    });
}
