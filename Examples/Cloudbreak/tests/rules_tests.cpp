// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/rules_tests.cpp
 * @brief Regressions of the rules on states built by hand: patrols of three and their
 *        leaders (P = 1 and the largest team included), leader succession with a new lap,
 *        the wedge, collisions, arena limits, laps of the leader alone, mission success and
 *        outcome.
 *
 * Why it matters: these rules decide who leads, who is lost and how an episode ends, which the
 * observation and the rewards both read.
 */
#include "rules.hpp"

#include "check.hpp"
#include "test_state.hpp"

#include <cmath>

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

/** @brief The Blues fly one patrol (BluePatrolSize); scripted Reds form patrols of three by slots, the last of one or two; one leader each. */
void PatrolComposition()
{
    for (std::size_t const count : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{9}, std::size_t{10}})
    {
        Side const side = count == 10 ? Side::Red : Side::Blue;
        GameState const state = StateWithTeam(*Settings, side, count);
        Team const& team = state.TeamOf(side);
        std::size_t const expected = side == Side::Blue ? 1 : (count + 2) / 3;
        std::size_t leaders = 0;
        for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
        {
            Check(team.patrols[patrol].present == (patrol < expected), "one blue patrol, ceil(N / 3) red patrols");
        }
        for (std::size_t slot = 0; slot < count; ++slot)
        {
            Check(team.units[slot].patrol == (side == Side::Blue ? 0 : slot / 3), "the Blues hold patrol 0; red patrol p holds slots 3p, 3p+1, 3p+2");
            leaders += team.units[slot].role == Role::Leader ? 1 : 0;
        }
        Check(leaders == expected, "each patrol has exactly one leader");
    }
    // The draw picks the leader among the members of the patrol (scripted Reds: patrols of three).
    GameState state = StateWithTeam(*Settings, Side::Red, 5);
    Team& team = state.TeamOf(Side::Red);
    std::array<Racetrack, MaximumPatrols> racetracks = ConfiguredRacetracks(Patrols(), state.arena, Side::Red);
    FormPatrols(team, racetracks, {0.99, 0.6, 0.0, 0.0});
    Check(team.patrols[0].leader == 2, "a draw near 1 picks the last member of a full patrol");
    Check(team.patrols[1].leader == 4, "a draw of 0.6 picks the second member of a patrol of two");
    Check(team.units[2].role == Role::Leader && team.units[0].role == Role::Wingman, "roles follow the leader");
    Check(Near(team.patrols[0].track.center.z, Patrols().tracks[0].altitude), "each patrol has its racetrack");
    // A patrol flies the racetrack it is given.
    std::swap(racetracks[0], racetracks[2]);
    FormPatrols(team, racetracks, {0.0, 0.0, 0.0, 0.0});
    Check(Near(team.patrols[0].track.center.z, Patrols().tracks[2].altitude)
            && Near(team.patrols[1].track.center.z, Patrols().tracks[1].altitude),
        "patrol p flies racetracks[p]");
    // Five Blues: one leader, four wingmen in two rows of the wedge.
    GameState blues = StateWithTeam(*Settings, Side::Blue, 5);
    Team& blue = blues.TeamOf(Side::Blue);
    FormPatrols(blue, ConfiguredRacetracks(Patrols(), blues.arena, Side::Blue), {0.0, 0.0, 0.0, 0.0});
    Check(blue.patrols[0].leader == 0 && !blue.patrols[1].present, "five Blues fly one patrol led by its first member");
    Vec3 const lead = blue.units[0].flight.position;
    double const back = Patrols().wedgeBack;
    double const aside = Patrols().wedgeSide;
    // The leader heads north (x): left is -y, right is +y.
    std::array<Vec3, 4> const expected{Vec3{lead.x - back, lead.y - aside, lead.z}, Vec3{lead.x - back, lead.y + aside, lead.z},
        Vec3{lead.x - 2.0 * back, lead.y - 2.0 * aside, lead.z}, Vec3{lead.x - 2.0 * back, lead.y + 2.0 * aside, lead.z}};
    for (std::size_t slot = 1; slot < 5; ++slot)
    {
        std::optional<Vec3> const place = WedgePlace(blue, slot, Patrols());
        Check(place && Near(place->x, expected[slot - 1].x, 1e-6) && Near(place->y, expected[slot - 1].y, 1e-6),
            "wingman rank r holds row r / 2 + 1 of the wedge, left for even r, right for odd r");
    }
}

/** @brief A lost leader is replaced by the living wingman of smallest slot, with a new lap. */
void LeaderSuccession()
{
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    FormPatrols(team, ConfiguredRacetracks(Patrols(), state.arena, Side::Blue), {0.5, 0.0, 0.0, 0.0});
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
    blue.units[0].flight.altitude = limits.arena.floor - 1.0;
    blue.units[1].flight.position.x = limits.arena.halfNorth + 1.0;
    blue.units[2].flight.finite = false;
    ResolveArenaLimits(limits);
    Check(!blue.units[0].alive && !blue.units[1].alive && !blue.units[2].alive && blue.units[3].alive,
        "under the floor, past a wall or with a failed flight model an aircraft is lost");
    Check(blue.units[0].loss == LossCause::Boundary, "the cause is the boundary");
    // The floor and the ceiling are altitudes: far from the tangent point the world plane passes
    // above the ground, and its height no longer says where the floor is.
    GameState heights = StateWithTeam(*Settings, Side::Blue, 2);
    Team& high = heights.TeamOf(Side::Blue);
    high.units[0].flight.altitude = heights.arena.floor - 1.0;
    high.units[1].flight.position.z = heights.arena.floor - 500.0;
    ResolveArenaLimits(heights);
    Check(!high.units[0].alive && high.units[1].alive, "the floor is met in altitude, not in the world plane");
    // Free flight: no wall, the floor, the ceiling and a failed flight model still lose.
    GameState open = StateWithTeam(*Settings, Side::Blue, 4);
    open.arena.walls = false;
    Team& flying = open.TeamOf(Side::Blue);
    flying.units[0].flight.position.x = 10.0 * open.arena.halfNorth;
    flying.units[1].flight.altitude = open.arena.ceiling + 1.0;
    flying.units[2].flight.finite = false;
    flying.units[3].flight.position.y = -10.0 * open.arena.halfEast;
    flying.units[3].flight.altitude = open.arena.floor - 1.0;
    ResolveArenaLimits(open);
    Check(flying.units[0].alive && !flying.units[1].alive && !flying.units[2].alive && !flying.units[3].alive,
        "without walls an aircraft flies anywhere, and is still lost over the ceiling, under the floor or with a failed flight model");
}

/** @brief The leader validates its lap alone; the mission waits for every leader still alive. */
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

    // Two patrols (patrols of three, as the scripted Reds form): both leaders must validate;
    // a patrol entirely lost no longer counts.
    GameState two = StateWithTeam(*Settings, Side::Blue, 4);
    Team& pair = two.TeamOf(Side::Blue);
    pair.patrolSize = PatrolSize;
    FormPatrols(pair, ConfiguredRacetracks(Patrols(), two.arena, Side::Blue), std::array<double, MaximumPatrols>{});
    FlyLeaderAlongTrack(two, 0.0, 2.0 * LapLength(pair.patrols[0].track));
    Check(!PatrolMissionAccomplished(pair, Patrols()), "the second patrol has not flown its lap");
    DecideOutcome(two, Patrols());
    Check(two.outcome == Outcome::Running, "the episode goes on");
    LoseUnit(pair, 3, LossCause::Boundary);
    PromoteLeaders(pair);
    Check(PatrolMissionAccomplished(pair, Patrols()), "a patrol without any aircraft left is not waited for");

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

/**
 * @brief Kinematics of the wedge place (cloudbreak@8): the heading rate from the body rates,
 *        the place's velocity in a turn, and the place anticipated on the arc of the turn.
 */
void WedgeKinematics()
{
    using ppo::shared::math3d::Pi;
    GameState state = StateWithTeam(*Settings, Side::Blue, 2);
    Team& team = state.TeamOf(Side::Blue);
    Unit& leader = team.units[0];
    double const speed = 300.0;
    leader.flight.velocity = {speed, 0.0, 0.0};
    leader.flight.attitude = {0.0, 0.0, 0.0};
    // Level, wings level: the heading rate is the body yaw rate.
    leader.flight.yawRate = 0.05;
    Check(Near(HeadingRate(leader.flight), 0.05, 1e-12), "wings level, the heading turns at the body yaw rate");
    // Banked 60 degrees in a level coordinated turn: the heading rate is q sin(roll) + r cos(roll).
    double const rate = 0.0536;
    leader.flight.attitude.roll = Pi / 3.0;
    leader.flight.pitchRate = rate * std::sin(Pi / 3.0);
    leader.flight.yawRate = rate * std::cos(Pi / 3.0);
    Check(Near(HeadingRate(leader.flight), rate, 1e-12), "in a banked turn the heading rate is not the body yaw rate");
    Check(std::abs(leader.flight.yawRate - rate) > 0.02, "the body yaw rate alone would be half of it");
    // The place moves with the leader plus the rotation of its offset.
    Vec3 const place = *WedgePlace(team, 1, Patrols());
    Vec3 const velocity = *WedgePlaceVelocity(team, 1, Patrols());
    Vec3 const offset = place - leader.flight.position;
    Check(Near(velocity.x, speed - rate * offset.y, 1e-9) && Near(velocity.y, rate * offset.x, 1e-9) && Near(velocity.z, 0.0),
        "the place's velocity is the leader's plus rate x offset");
    // A numerical check: the place a short time later, the leader turned, matches the velocity.
    double const dt = 1e-3;
    GameState later = state;
    Unit& moved = later.TeamOf(Side::Blue).units[0];
    moved.flight.attitude.heading += rate * dt;
    moved.flight.position.x += speed * dt;
    Vec3 const placeLater = *WedgePlace(later.TeamOf(Side::Blue), 1, Patrols());
    Check(Near((placeLater.x - place.x) / dt, velocity.x, 0.05) && Near((placeLater.y - place.y) / dt, velocity.y, 0.05),
        "the velocity is the derivative of WedgePlace");
    // Anticipated: on the arc of the leader's turn, the wedge turned with it.
    double const lookahead = Patrols().lookahead;
    double const time = lookahead / speed;
    double const turned = rate * time;
    double const radius = speed / rate;
    GameState future = state;
    Unit& ahead = future.TeamOf(Side::Blue).units[0];
    ahead.flight.position = {leader.flight.position.x + radius * std::sin(turned), leader.flight.position.y + radius * (1.0 - std::cos(turned)),
        leader.flight.position.z};
    ahead.flight.attitude.heading = turned;
    Vec3 const expected = *WedgePlace(future.TeamOf(Side::Blue), 1, Patrols());
    Check(ppo::shared::math3d::Distance(*AnticipatedWedgePlace(team, 1, Patrols()), expected) < 1e-6,
        "the anticipated place is the place of the leader that flew the look-ahead on its turn");
    // Straight and level: the place carried the look-ahead along the heading (cloudbreak@7).
    leader.flight.pitchRate = 0.0;
    leader.flight.yawRate = 0.0;
    Vec3 const straight = *AnticipatedWedgePlace(team, 1, Patrols());
    Check(Near(straight.x, place.x + lookahead, 1e-6) && Near(straight.y, place.y, 1e-6) && Near(straight.z, place.z, 1e-9),
        "on a straight level leg the anticipated place is carried the look-ahead along the heading");
    // Climbing: the place anticipated at the height the leader will have, the wedge still level.
    leader.flight.velocity.z = 20.0;
    Check(Near(AnticipatedWedgePlace(team, 1, Patrols())->z, place.z + 20.0 * time, 1e-9), "a climbing leader's place is anticipated higher");
    Check(Near(WedgePlaceVelocity(team, 1, Patrols())->z, 20.0, 1e-12), "the place climbs with the leader");
    Check(!WedgePlaceVelocity(team, 0, Patrols()) && !AnticipatedWedgePlace(team, 0, Patrols()), "a leader has no place");
}

int main()
{
    return ppo::shared::testing::Run("CloudbreakRulesTests", [] {
        PatrolComposition();
        LeaderSuccession();
        Wedge();
        WedgeKinematics();
        FireAvailability();
        CollisionsAndLimits();
        LapsAndMission();
        Outcomes();
    });
}
