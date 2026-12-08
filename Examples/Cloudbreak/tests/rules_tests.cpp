/**
 * @file Examples/Cloudbreak/tests/rules_tests.cpp
 * @brief Regressions of the rules on states built by hand: patrols of three and their
 *        leaders (P = 1 and the largest team included), leader succession with a new lap,
 *        the wedge, the course a patrol asks to fly, collisions, arena limits, laps of the
 *        leader alone, the record of a patrol's flight, mission success and outcome.
 */
#include "rules.hpp"

#include "check.hpp"
#include "test_state.hpp"

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();

PatrolSettings const& Patrols()
{
    return Settings->arena.patrol;
}

/** @brief Flies the leader of patrol 0 along its racetrack for `distance` metres from `startArc`. */
void FlyLeaderAlongTrack(GameState& state, double startArc, double distance)
{
    Team& team = state.TeamOf(Side::Blue);
    Patrol const& patrol = team.patrols[0];
    for (double flown = 0.0; flown <= distance; flown += 10.0)
    {
        team.units[static_cast<std::size_t>(patrol.leader)].flight.position =
            PointOnTrack(patrol.track, startArc + flown);
        TrackLaps(team, Patrols());
    }
}

/** @brief Patrols follow the slots; the last one may hold one or two aircraft; one leader each. */
void PatrolComposition()
{
    for (std::size_t const count : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{9}, std::size_t{10}})
    {
        Side const side = count == 10 ? Side::Red : Side::Blue;
        GameState const state = StateWithTeam(*Settings, side, count);
        Team const& team = state.TeamOf(side);
        std::size_t const expected = (count + 2) / 3;
        std::size_t leaders = 0;
        for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
        {
            Check(team.patrols[patrol].present == (patrol < expected), "ceil(N / 3) patrols are formed");
        }
        for (std::size_t slot = 0; slot < count; ++slot)
        {
            Check(team.units[slot].patrol == slot / 3, "patrol p holds slots 3p, 3p+1, 3p+2");
            leaders += team.units[slot].role == Role::Leader ? 1 : 0;
        }
        Check(leaders == expected, "each patrol has exactly one leader");
    }
    // The draw picks the leader among the members of the patrol.
    GameState state = StateWithTeam(*Settings, Side::Blue, 5);
    Team& team = state.TeamOf(Side::Blue);
    FormPatrols(team, Side::Blue, state.arena, Patrols(), {0.99, 0.6, 0.0, 0.0});
    Check(team.patrols[0].leader == 2, "a draw near 1 picks the last member of a full patrol");
    Check(team.patrols[1].leader == 4, "a draw of 0.6 picks the second member of a patrol of two");
    Check(team.units[2].role == Role::Leader && team.units[0].role == Role::Wingman, "roles follow the leader");
    Check(Near(team.patrols[0].track.center.z, Patrols().tracks[0].altitude), "each patrol has its racetrack");
}

/** @brief A lost leader is replaced by the living wingman of smallest slot, with a new lap. */
void LeaderSuccession()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    FormPatrols(team, Side::Blue, state.arena, Patrols(), {0.5, 0.0, 0.0, 0.0});
    Check(team.patrols[0].leader == 1, "slot 1 leads");
    team.patrols[0].laps = 1;
    team.patrols[0].lap.gatesCrossed = 5;
    LoseUnit(team, 1, LossCause::Boundary);
    Check(team.lossesThisStep == 1 && team.units[1].events.lost && team.units[1].loss == LossCause::Boundary,
        "a loss is recorded with its cause");
    PromoteLeaders(team);
    Check(team.patrols[0].leader == 0 && team.units[0].role == Role::Leader, "the smallest living slot takes over");
    Check(team.units[2].role == Role::Wingman, "the other wingman stays a wingman");
    Check(team.patrols[0].laps == 0 && team.patrols[0].lap.gatesCrossed == 0,
        "no lap is kept for a lost leader: the new leader starts from nothing");
    LoseUnit(team, 0, LossCause::Collision);
    LoseUnit(team, 2, LossCause::Collision);
    PromoteLeaders(team);
    Check(team.patrols[0].leader == -1, "a patrol entirely lost has no leader");
    LoseUnit(team, 2, LossCause::Boundary);
    Check(team.lossesThisStep == 3 && team.units[2].loss == LossCause::Collision, "a unit is lost once");
}

/** @brief Wingmen hold the left then the right place behind the leader, at its height. */
void Wedge()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    Unit const& leader = team.units[0];
    Check(!WedgePlace(team, 0, Patrols()), "a leader has no place to hold");
    Vec3 const left = *WedgePlace(team, 1, Patrols());
    Vec3 const right = *WedgePlace(team, 2, Patrols());
    // The leader heads north: behind is south, left is west.
    Check(Near(left.x, leader.flight.position.x - Patrols().wedgeBack, 1e-9)
            && Near(left.y, leader.flight.position.y - Patrols().wedgeSide, 1e-9),
        "the first wingman is behind and to the left");
    Check(Near(right.y, leader.flight.position.y + Patrols().wedgeSide, 1e-9), "the second wingman is to the right");
    Check(Near(left.z, leader.flight.position.z), "the wedge is at the leader's height");
    LoseUnit(team, 1, LossCause::Boundary);
    Vec3 const moved = *WedgePlace(team, 2, Patrols());
    Check(Near(moved.y, left.y, 1e-9), "the remaining wingman takes the first place");
    LoseUnit(team, 0, LossCause::Boundary);
    PromoteLeaders(team);
    Check(!WedgePlace(team, 2, Patrols()), "a wingman who became the leader holds no place");
}

/**
 * @brief The course of a patrol: a leader is sent to the point of its racetrack a look-ahead
 *        further along the lap than its own projection, a wingman to its wedge place carried
 *        as far along the leader's heading.
 */
void Course()
{
    using ppo::shared::math3d::Dot;
    using ppo::shared::math3d::Norm;
    using ppo::shared::math3d::Pi;
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    Racetrack const& track = team.patrols[0].track;
    double const ahead = Patrols().lookahead;
    Unit& leader = team.units[0];
    // Where the course of the leader ends, measured from the track point `arc` it is sent to.
    auto const missesBy = [&](double arc) {
        return Norm(leader.flight.position + PatrolCourse(team, 0, Patrols()) - PointOnTrack(track, arc));
    };
    leader.flight.position = PointOnTrack(track, 500.0);
    Check(Near(missesBy(500.0 + ahead), 0.0, 1e-6), "on a straight leg the course ends a look-ahead further along the leg");
    // The middle of the first turn: the point is further along the arc, so the course is a
    // chord, half the arc's angle inside the tangent.
    double const inTurn = track.straight + 0.5 * Pi * track.turnRadius;
    leader.flight.position = PointOnTrack(track, inTurn);
    Vec3 const chord = PatrolCourse(team, 0, Patrols());
    Vec3 const tangent = ProjectOnTrack(track, leader.flight.position).tangent;
    Check(Near(missesBy(inTurn + ahead), 0.0, 1e-6)
            && Near(std::acos(Dot(chord, tangent) / Norm(chord)), 0.5 * ahead / track.turnRadius, 1e-6),
        "in a turn the course follows the arc: it is not the tangent of the track");
    // Out of the corridor and above the track: the course leads back to the track, ahead of the projection.
    leader.flight.position = PointOnTrack(track, 1500.0) + Vec3{0.0, 0.0, 300.0}
        + (PointOnTrack(track, 1500.0) - track.center) * (900.0 / Norm(PointOnTrack(track, 1500.0) - track.center));
    Check(ProjectOnTrack(track, leader.flight.position).distance > Patrols().lap.corridorHalfWidth
            && Near(missesBy(ProjectOnTrack(track, leader.flight.position).arc + ahead), 0.0, 1e-6)
            && PatrolCourse(team, 0, Patrols()).z < 0.0,
        "outside the corridor the course leads back to the track, ahead of the aircraft");
    // Near the end of the lap the point is on the next lap's first leg.
    leader.flight.position = PointOnTrack(track, LapLength(track) - 200.0);
    Check(Near(missesBy(ahead - 200.0), 0.0, 1e-6), "before the last gate the course ends on the first leg of the next lap");
    // A wingman: its wedge place, carried a look-ahead along the leader's heading.
    leader.flight.attitude.heading = 0.5;
    Vec3 const carried = *WedgePlace(team, 2, Patrols()) + Vec3{std::cos(0.5), std::sin(0.5), 0.0} * ahead;
    Check(Near(Norm(team.units[2].flight.position + PatrolCourse(team, 2, Patrols()) - carried), 0.0, 1e-6),
        "a wingman's course ends at its wedge place carried ahead along the leader's heading");
    LoseUnit(team, 2, LossCause::Boundary);
    Check(Norm(PatrolCourse(team, 2, Patrols())) == 0.0 && Norm(PatrolCourse(team, 7, Patrols())) == 0.0,
        "a lost unit and an absent slot have no course");
}

/** @brief A request for a shot is read in an episode with enemies, unless the gun is assisted. */
void FireAvailability()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    Check(!FireAvailable(state, Side::Blue, 0), "without any enemy in the episode a request for a shot does not matter");
    // One living Red.
    Team& red = state.TeamOf(Side::Red);
    red.count = 1;
    red.units[0] = FlyingUnit({3000.0, 0.0, 1500.0}, ppo::shared::math3d::Pi);
    Check(FireAvailable(state, Side::Blue, 0) && FireAvailable(state, Side::Blue, 1) && FireAvailable(state, Side::Red, 0),
        "in an episode with enemies every pilot's request for a shot is read: no leader allows it");
    Check(!FireAvailable(state, Side::Blue, 5), "a slot outside the team has no gun");
    // Assisted guns: the learned loadout's guns fire by themselves, a red type's gun does not.
    red.units[0].redType = 0;
    state.assistedGuns = true;
    Check(HasAssistedGun(state, team.units[0]) && !HasAssistedGun(state, red.units[0]),
        "the assisted guns are those of the learned team's loadout");
    Check(!FireAvailable(state, Side::Blue, 0) && FireAvailable(state, Side::Red, 0),
        "the request of a pilot whose gun is assisted is not read");
    state.assistedGuns = false;
    Check(!HasAssistedGun(state, team.units[0]), "without assistance no gun is assisted");
}

/** @brief Aircraft closer than the collision distance are lost together; limits eliminate. */
void CollisionsAndLimits()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 4);
    Team& team = state.TeamOf(Side::Blue);
    double const distance = Settings->arena.collisionDistance;
    team.units[1].flight.position = team.units[0].flight.position + Vec3{0.0, distance - 1.0, 0.0};
    team.units[2].flight.position = team.units[0].flight.position + Vec3{0.0, 0.0, distance - 2.0};
    ResolveCollisions(state, distance);
    Check(!team.units[0].alive && !team.units[1].alive && !team.units[2].alive, "three aircraft collide together");
    Check(team.units[3].alive, "an aircraft away from the others is safe");
    Check(team.units[0].loss == LossCause::Collision && team.lossesThisStep == 3, "collisions are recorded");
    // A Blue and a Red collide like two Blues; a lost aircraft collides with nobody.
    Team& red = state.TeamOf(Side::Red);
    red.count = 2;
    red.units[0] = FlyingUnit(team.units[3].flight.position + Vec3{distance - 1.0, 0.0, 0.0}, 0.0);
    red.units[1] = FlyingUnit(team.units[0].flight.position, 0.0);
    ResolveCollisions(state, distance);
    Check(!team.units[3].alive && !red.units[0].alive, "a Blue and a Red collide");
    Check(red.units[1].alive, "a wreck collides with nobody");
    // Limits.
    GameState limits = StateWithTeam(*Settings, Side::Blue, 4);
    Team& blue = limits.TeamOf(Side::Blue);
    blue.units[0].flight.position.z = limits.arena.floor - 1.0;
    blue.units[1].flight.position.x = limits.arena.halfNorth + 1.0;
    blue.units[2].flight.finite = false;
    ResolveArenaLimits(limits);
    Check(!blue.units[0].alive && !blue.units[1].alive && !blue.units[2].alive && blue.units[3].alive,
        "under the floor, past a wall or with a failed flight model an aircraft is lost");
    Check(blue.units[0].loss == LossCause::Boundary, "the cause is the boundary");
    // The limit an aircraft left by is read on the flight state it was lost with.
    Check(LimitLeft(limits.arena, blue.units[0]) == ArenaLimit::Floor, "lost under the floor: it left by the floor");
    Check(LimitLeft(limits.arena, blue.units[1]) == ArenaLimit::Wall, "lost past a wall: it left by a wall");
    Check(LimitLeft(limits.arena, blue.units[2]) == ArenaLimit::Wall,
        "a failed flight model is neither at the floor nor at the ceiling: it counts with the walls");
    Unit high = blue.units[3];
    high.flight.position.z = limits.arena.ceiling + 1.0;
    Check(LimitLeft(limits.arena, high) == ArenaLimit::Ceiling, "above the ceiling: it left by the ceiling");
}

/** @brief The leader validates its lap alone; an engaged patrol validates nothing. */
void LapsAndMission()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    double const lap = LapLength(team.patrols[0].track);
    // Wingmen far from their place, one of them lost: the leader's lap is unaffected.
    team.units[1].flight.position = {6000.0, 6000.0, 3000.0};
    LoseUnit(team, 2, LossCause::Boundary);
    Check(!PatrolMissionAccomplished(team, Patrols()), "no lap yet: the mission is not accomplished");
    FlyLeaderAlongTrack(state, 0.0, 2.0 * lap);
    Check(team.patrols[0].laps == 1, "the leader validates its lap whatever its wingmen do");
    // Gate by gate: the first gate opens the lap, each of the next ones in order counts once.
    GameState counting = StateWithTeam(*Settings, Side::Blue, 1);
    Team& counted = counting.TeamOf(Side::Blue);
    double const spacing = lap / Patrols().lap.gates;
    FlyLeaderAlongTrack(counting, 0.5 * spacing, spacing);
    Check(counted.units[0].events.gatesValidated == 0, "the gate that opens a lap is not counted");
    FlyLeaderAlongTrack(counting, 1.5 * spacing + 10.0, 3.0 * spacing);
    Check(counted.units[0].events.gatesValidated == 3 && counted.patrols[0].lap.gatesCrossed == 3,
        "each gate crossed in order is counted once");
    counted.units[0].events = UnitStepEvents{};
    FlyLeaderAlongTrack(counting, 4.5 * spacing + 20.0, (Patrols().lap.gates - 3) * spacing);
    Check(counted.units[0].events.gatesValidated == Patrols().lap.gates - 3 && counted.patrols[0].laps == 1,
        "a lap counts as many gates as it has, the one that closes it included");
    Check(PatrolMissionAccomplished(team, Patrols()), "one lap by each living leader accomplishes the mission");
    state.mission = Mission::Patrol;
    state.seconds = 100.0;
    DecideOutcome(state, Patrols());
    Check(state.outcome == Outcome::MissionSuccess, "the outcome is a mission success");

    // Two patrols: both leaders must validate; a patrol entirely lost no longer counts.
    GameState two = StateWithTeam(*Settings, Side::Blue, 4);
    Team& pair = two.TeamOf(Side::Blue);
    FlyLeaderAlongTrack(two, 0.0, 2.0 * LapLength(pair.patrols[0].track));
    Check(!PatrolMissionAccomplished(pair, Patrols()), "the second patrol has not flown its lap");
    DecideOutcome(two, Patrols());
    Check(two.outcome == Outcome::Running, "the episode goes on");
    LoseUnit(pair, 3, LossCause::Boundary);
    PromoteLeaders(pair);
    Check(PatrolMissionAccomplished(pair, Patrols()), "a patrol without any aircraft left is not waited for");

}

/**
 * @brief The record of a patrol's flight: where each living leader is relative to its
 *        racetrack, height included, and its gates; it agrees with the lap rule on the corridor.
 */
void PatrolFlightRecord()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    Patrol const& patrol = team.patrols[0];
    Unit& leader = team.units[static_cast<std::size_t>(patrol.leader)];
    Vec3 const onTrack = PointOnTrack(patrol.track, 500.0);
    PatrolFlight flight{};
    // Only the leader is measured: the wingmen may be anywhere.
    team.units[1].flight.position = {6000.0, 6000.0, 3000.0};
    leader.flight.position = onTrack;
    RecordPatrolFlight(team, Patrols(), flight);
    Check(flight.steps == 1 && flight.corridorSteps == 1, "a leader on its racetrack is inside the corridor");
    Check(Near(flight.distanceSum, 0.0, 1e-6) && Near(flight.heightSum, 0.0), "on the racetrack the distance is zero");
    leader.flight.position = onTrack + Vec3{0.0, 0.0, 400.0};
    leader.events.gatesValidated = 2;
    RecordPatrolFlight(team, Patrols(), flight);
    leader.flight.position = onTrack + Vec3{0.0, 0.0, -700.0};
    leader.events = UnitStepEvents{};
    leader.events.gatesForfeited = 2;
    RecordPatrolFlight(team, Patrols(), flight);
    Check(flight.steps == 3 && flight.corridorSteps == 2, "700 m under the racetrack is outside a corridor of 600 m");
    Check(Near(flight.distanceSum, 1100.0, 1e-6) && Near(flight.distanceMaximum, 700.0, 1e-6),
        "the distance to the racetrack counts the height");
    Check(Near(flight.heightSum, -300.0), "the height is counted from the racetrack, negative below it");
    Check(flight.gatesValidated == 2 && flight.gatesForfeited == 2, "the gates of each step are added");
    for (std::size_t slot = 0; slot < team.count; ++slot)
    {
        LoseUnit(team, slot, LossCause::Boundary);
    }
    PromoteLeaders(team);
    RecordPatrolFlight(team, Patrols(), flight);
    Check(flight.steps == 3, "a patrol without a living leader is not measured");

    // The lap rule and the record judge the corridor alike: a lap flown 400 m above the
    // racetrack is validated and recorded inside, the same lap 700 m above is neither.
    for (double const height : {400.0, 700.0})
    {
        GameState flown = StateWithTeam(*Settings, Side::Blue, 1);
        Team& solo = flown.TeamOf(Side::Blue);
        Racetrack const& track = solo.patrols[0].track;
        PatrolFlight record{};
        for (double arc = 0.0; arc <= 2.0 * LapLength(track); arc += 10.0)
        {
            solo.units[0].events = UnitStepEvents{};
            solo.units[0].flight.position = PointOnTrack(track, arc) + Vec3{0.0, 0.0, height};
            TrackLaps(solo, Patrols());
            RecordPatrolFlight(solo, Patrols(), record);
        }
        bool const inside = height <= Patrols().lap.corridorHalfWidth;
        Check(record.corridorSteps == (inside ? record.steps : 0),
            "every step of the lap is on the same side of the corridor");
        Check(solo.patrols[0].laps == (inside ? 1 : 0), "a lap is validated inside the corridor only");
        Check(record.gatesValidated == (inside ? Patrols().lap.gates + solo.patrols[0].lap.gatesCrossed : 0),
            "the record holds the gates of the validated lap and of the lap in progress");
        Check(record.gatesForfeited == 0, "no gate is given back by a lap that is not broken");
        Check(Near(record.heightSum, height * record.steps, 1e-6), "the mean height is the height flown");
    }
}

/** @brief Defeat, time limit and running, in that order of precedence. */
void Outcomes()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 2);
    state.mission = Mission::Fly;
    state.seconds = 10.0;
    DecideOutcome(state, Patrols());
    Check(state.outcome == Outcome::Running, "a flight in progress is running");
    state.seconds = state.limitSeconds;
    DecideOutcome(state, Patrols());
    Check(state.outcome == Outcome::TimeLimit, "the time limit ends the episode as a draw");
    Team& team = state.TeamOf(Side::Blue);
    LoseUnit(team, 0, LossCause::Boundary);
    DecideOutcome(state, Patrols());
    Check(state.outcome == Outcome::TimeLimit, "one Blue left: still the time limit");
    LoseUnit(team, 1, LossCause::Boundary);
    DecideOutcome(state, Patrols());
    Check(state.outcome == Outcome::Defeat, "a team entirely lost is defeated, even at the time limit");
    Check(LivingCount(team) == 0, "nobody is left");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakRulesTests", [] {
        PatrolComposition();
        LeaderSuccession();
        Wedge();
        Course();
        FireAvailability();
        CollisionsAndLimits();
        LapsAndMission();
        PatrolFlightRecord();
        Outcomes();
    });
}
