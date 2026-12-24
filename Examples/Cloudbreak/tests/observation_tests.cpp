// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/observation_tests.cpp
 * @brief Regressions of the observation: body axes of relative quantities, soft
 *        normalization without clamp, role and patrol fields, masks (P = 1, lost teammates,
 *        no enemy), camp symmetry (a Red observes what a Blue observes in the half-turned
 *        game), finite values, and the lidar's obstacles.
 *
 * Why it matters: a policy cannot tell a wrong observation from a hard task; camp symmetry is
 * also what lets a frozen Blue policy fly the Reds.
 */
#include "observation.hpp"

#include "check.hpp"
#include "cloudbreak_layout.hpp"
#include "missile_rules.hpp"
#include "test_state.hpp"

#include <cmath>
#include <utility>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::math3d::Pi;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using Layout = task::TaskLayout::Observation;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();

template<typename Group>
float Feature(std::vector<float> const& observation, typename Group::Feature feature)
{
    return observation[Group::Offset + static_cast<std::size_t>(feature)];
}

float MateFeature(std::vector<float> const& observation, std::size_t entity, Layout::Mates::Feature feature)
{
    return observation[Layout::Mates::Offset + entity * Layout::Mates::Features + static_cast<std::size_t>(feature)];
}

std::vector<float> ObservationOf(Observer const& observer, GameState const& state, Side side, std::size_t slot)
{
    std::vector<float> observation(ObservationSize(), -7.0F);
    observer.Observe(state, side, slot, observation.data());
    return observation;
}

/** @brief Own flight quantities: normalized on their domain, softly saturated, never clamped. */
void OwnFlight()
{
    Observer const observer(Settings);
    GameState state = StateWithTeam(*Settings, Side::Blue, 1);
    Unit& unit = state.TeamOf(Side::Blue).units[0];
    FlightDomains const& domains = Settings->blue.aircraft.domains;
    unit.flight.airspeed = 0.5 * (domains.airspeed.minimum + domains.airspeed.maximum);
    unit.flight.position = {10000.0, -20000.0, domains.altitude.maximum};
    unit.flight.altitude = domains.altitude.maximum;
    unit.flight.attitude = {0.5, 0.2, Pi / 2.0};
    std::vector<float> observation = ObservationOf(observer, state, Side::Blue, 0);
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::Airspeed), 0.0, 1e-6),
        "the middle of the airspeed domain observes 0");
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::Altitude), 1.0, 1e-6),
        "the top of the altitude domain observes 1");
    unit.flight.velocity = {0.0, 200.0 * std::cos(0.1), 200.0 * std::sin(0.1)};
    unit.flight.localVelocity = unit.flight.velocity;
    Check(Near(Feature<Layout::Flight>(ObservationOf(observer, state, Side::Blue, 0), Layout::Flight::Feature::ClimbAngle),
              ppo::shared::obsnorm::SoftSaturate(0.1 / 0.35), 1e-6),
        "the climb angle of the flight path, over the scale of a goal's climb error");
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::HeadingSin), 1.0, 1e-6),
        "a Blue heading east observes heading sine 1");
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::North), 0.5, 1e-6)
            && Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::East), -1.0, 1e-6),
        "the place is normalized on the current arena");
    // Far outside the domain: above 1, below the soft limit, and still increasing.
    unit.flight.airspeed = domains.airspeed.maximum + 60.0;
    float const above = Feature<Layout::Flight>(ObservationOf(observer, state, Side::Blue, 0), Layout::Flight::Feature::Airspeed);
    unit.flight.airspeed = domains.airspeed.maximum + 600.0;
    float const farAbove = Feature<Layout::Flight>(ObservationOf(observer, state, Side::Blue, 0), Layout::Flight::Feature::Airspeed);
    Check(above > 1.0F && farAbove > above && farAbove <= 2.0F, "outside the domain the value is bent, not clamped");
}

/**
 * @brief Relative quantities are in the level frame of the heading, whatever the bank and the
 *        pitch; role, wedge place and patrol fields follow the rules.
 */
void HeadingFrameAndPatrol()
{
    Observer const observer(Settings);
    GameState state = StateWithTeam(*Settings, Side::Blue, 3);
    Team& team = state.TeamOf(Side::Blue);
    ObservationScales const& scales = Settings->arena.observation;
    // Leader (slot 0) heads north; slot 1 is 1000 m ahead (north), 500 m to its right (east), 200 m above.
    team.units[1].flight.position = team.units[0].flight.position + Vec3{1000.0, 500.0, 200.0};
    std::vector<float> leader = ObservationOf(observer, state, Side::Blue, 0);
    Check(Near(MateFeature(leader, 0, Layout::Mates::Feature::Forward), 1000.0 / scales.relativePosition, 1e-6)
            && Near(MateFeature(leader, 0, Layout::Mates::Feature::Right), 500.0 / scales.relativePosition, 1e-6)
            && Near(MateFeature(leader, 0, Layout::Mates::Feature::Up), 200.0 / scales.relativePosition, 1e-6),
        "a teammate ahead, right and above is observed forward, right and up");
    // The same teammate seen by a leader heading east is on its left; banked right, it appears higher on the left.
    team.units[0].flight.attitude.heading = Pi / 2.0;
    std::vector<float> east = ObservationOf(observer, state, Side::Blue, 0);
    Check(MateFeature(east, 0, Layout::Mates::Feature::Right) < 0.0F
            && Near(MateFeature(east, 0, Layout::Mates::Feature::Forward), 500.0 / scales.relativePosition, 1e-6),
        "heading east, a teammate to the north is on the left");
    // Banked 45 degrees and nose 10 degrees up, as in the racetrack's turn: nothing moves.
    team.units[0].flight.attitude = {Pi / 4.0, 10.0 * Pi / 180.0, 0.0};
    std::vector<float> const banked = ObservationOf(observer, state, Side::Blue, 0);
    for (auto const feature : {Layout::Mates::Feature::Forward, Layout::Mates::Feature::Right, Layout::Mates::Feature::Up})
    {
        Check(Near(MateFeature(banked, 0, feature), MateFeature(leader, 0, feature), 1e-6),
            "bank and pitch do not turn what the copilot observes: the frame is level, along the heading");
    }
    team.units[0].flight.attitude = {0.0, 0.0, 0.0};
    Check(Near(Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::Leader), 1.0)
            && Near(Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::Wingman), 0.0)
            && Near(Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::SlotValid), 0.0),
        "the leader observes its role and no place to hold");
    std::vector<float> wingman = ObservationOf(observer, state, Side::Blue, 2);
    Check(Near(Feature<Layout::Patrol>(wingman, Layout::Patrol::Feature::Wingman), 1.0)
            && Near(Feature<Layout::Patrol>(wingman, Layout::Patrol::Feature::SlotValid), 1.0),
        "a wingman observes its role and a place to hold");
    // Slot 2 is the second living wingman: its place is behind-right of the leader, itself 1000 m east.
    Vec3 const place = *WedgePlace(team, 2, Settings->arena.patrol);
    Vec3 const offset = place - team.units[2].flight.position;
    // Its direction is exact; its distance is in scales, compressed beyond one scale.
    double const slotDistance = ppo::shared::math3d::Norm(offset);
    double const slotRange = slotDistance <= scales.wedgeOffset ? slotDistance / scales.wedgeOffset
                                                                : 1.0 + std::log(slotDistance / scales.wedgeOffset);
    Check(Near(Feature<Layout::Patrol>(wingman, Layout::Patrol::Feature::SlotOffsetForward),
              offset.x / slotDistance * slotRange, 1e-6),
        "the wedge place is observed in body axes, its distance compressed, never saturated");
    Check(Near(MateFeature(wingman, 0, Layout::Mates::Feature::Leader), 1.0)
            && Near(MateFeature(wingman, 0, Layout::Mates::Feature::SamePatrol), 1.0),
        "a wingman sees which teammate leads its patrol");
    // The racetrack's nearest point: exact direction, distance compressed beyond its scale.
    {
        TrackProjection const projection = ProjectOnTrack(team.patrols[team.units[0].patrol].track, team.units[0].flight.position);
        Vec3 const toTrack = projection.nearest - team.units[0].flight.position;
        double const trackDistance = ppo::shared::math3d::Norm(toTrack);
        double const trackRange = trackDistance <= scales.trackOffset ? trackDistance / scales.trackOffset
                                                                      : 1.0 + std::log(trackDistance / scales.trackOffset);
        Check(trackDistance > 0.0
                && Near(Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackOffsetForward),
                    toTrack.x / trackDistance * trackRange, 1e-5)
                && Near(Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackOffsetUp),
                    toTrack.z / trackDistance * trackRange, 1e-5),
            "the racetrack is observed in body axes, its distance compressed, never saturated");
    }
    // The racetrack's direction of flight is a unit vector in body axes.
    float const tangentForward = Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackTangentForward);
    float const tangentRight = Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackTangentRight);
    float const tangentUp = Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackTangentUp);
    Check(Near(tangentForward * tangentForward + tangentRight * tangentRight + tangentUp * tangentUp, 1.0, 1e-5),
        "the track's direction of flight is a unit vector in body axes");
    Check(Near(Feature<Layout::Clock>(leader, Layout::Clock::Feature::TimeRemaining), 1.0),
        "a new episode has all its time left");
    Check(Near(Feature<Layout::Team>(leader, Layout::Team::Feature::MatesAlive), 2.0 / 8.0, 1e-6)
            && Near(Feature<Layout::Team>(leader, Layout::Team::Feature::EnemiesAlive), 0.0),
        "team counts are shares of the capacities");
}

/** @brief Masks: a lone Blue, lost teammates, no enemy, no objective; a lost unit observes zeros. */
void Masks()
{
    Observer const observer(Settings);
    GameState lone = StateWithTeam(*Settings, Side::Blue, 1);
    std::vector<float> alone = ObservationOf(observer, lone, Side::Blue, 0);
    Check(Feature<Layout::Team>(alone, Layout::Team::Feature::Pressure) == 0.0F, "a lone patrol has no pressure");
    for (std::size_t entity = 0; entity < Layout::Mates::Capacity; ++entity)
    {
        Check(MateFeature(alone, entity, Layout::Mates::Feature::Present) == 0.0F, "P = 1: every teammate is masked");
    }
    for (std::size_t index = Layout::Enemies::Offset; index < Layout::Enemies::Offset + Layout::Enemies::Size; ++index)
    {
        Check(alone[index] == 0.0F, "no enemy: the enemies group is zero");
    }
    for (std::size_t index = Layout::Objectives::Offset; index < Layout::Objectives::Offset + Layout::Objectives::Size;
         ++index)
    {
        Check(alone[index] == 0.0F, "no objective: the objectives group is zero");
    }
    GameState full = StateWithTeam(*Settings, Side::Blue, MaximumBlues);
    Team& team = full.TeamOf(Side::Blue);
    LoseUnit(team, 4, LossCause::Boundary);
    std::vector<float> first = ObservationOf(observer, full, Side::Blue, 0);
    std::size_t present = 0;
    for (std::size_t entity = 0; entity < Layout::Mates::Capacity; ++entity)
    {
        present += MateFeature(first, entity, Layout::Mates::Feature::Present) == 1.0F ? 1 : 0;
    }
    Check(present == 7, "of 8 teammates, the lost one is masked");
    Check(MateFeature(first, 3, Layout::Mates::Feature::Present) == 0.0F, "the lost teammate keeps its entity, masked");
    std::vector<float> lost = ObservationOf(observer, full, Side::Blue, 4);
    std::vector<float> absent = ObservationOf(observer, lone, Side::Blue, 3);
    for (std::size_t index = 0; index < lost.size(); ++index)
    {
        Check(lost[index] == 0.0F && absent[index] == 0.0F, "a lost or absent unit observes zeros");
    }
    for (std::size_t slot = 0; slot < MaximumBlues; ++slot)
    {
        for (float const value : ObservationOf(observer, full, Side::Blue, slot))
        {
            // Distances beyond their scale are log-compressed (1 + ln(d / scale)): in this line
            // layout the last wingmen of the nine-aircraft wedge are about 10 km from their places
            // (wedge scale 2275 m), about 2.5; nothing reaches 3.
            Check(std::isfinite(value) && std::abs(value) <= 3.0F, "every observed value is finite and bounded");
        }
    }
}

/** @brief A Red observes exactly what the Blue of the half-turned game observes. */
void CampSymmetry()
{
    Observer const observer(Settings);
    GameState blue = StateWithTeam(*Settings, Side::Blue, 5);
    Team& blues = blue.TeamOf(Side::Blue);
    // An irregular scene: attitudes, speeds, a lost unit, laps in progress.
    blues.units[0].flight.attitude = {0.4, -0.1, 1.1};
    blues.units[0].flight.velocity = {80.0, 160.0, -10.0};
    blues.units[0].flight.localVelocity = blues.units[0].flight.velocity;
    blues.units[1].flight.position = {-3200.0, 8800.0, 5200.0};
    blues.units[1].flight.altitude = 5200.0;
    blues.units[3].flight.attitude = {-0.7, 0.3, -2.0};
    blues.units[3].flight.position = {18400.0, -18700.0, 1300.0};
    blues.units[3].flight.altitude = 1300.0;
    LoseUnit(blues, 2, LossCause::Boundary);
    PromoteLeaders(blues);
    blues.patrols[0].lap.gatesCrossed = 3;
    blue.seconds = 42.0;

    // The same game turned by half a turn, played by the red camp.
    GameState red{};
    red.arena = blue.arena;
    red.mission = blue.mission;
    red.limitSeconds = blue.limitSeconds;
    red.seconds = blue.seconds;
    Team& reds = red.TeamOf(Side::Red);
    reds = blues;
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        ppo::shared::aircraft3d::AircraftState& flight = reds.units[slot].flight;
        flight.position = ppo::shared::math3d::HalfTurn(flight.position);
        flight.velocity = ppo::shared::math3d::HalfTurn(flight.velocity);
        flight.localVelocity = ppo::shared::math3d::HalfTurn(flight.localVelocity);
        flight.attitude.heading = ppo::shared::math3d::HalfTurnHeading(flight.attitude.heading);
        FlightGoal& goal = reds.units[slot].goal;
        goal.heading = ppo::shared::math3d::HalfTurnHeading(goal.heading);
    }
    for (std::size_t patrol = 0; patrol < MaximumPatrols; ++patrol)
    {
        reds.patrols[patrol].track = MakeRacetrack(Settings->arena.patrol, red.arena, Side::Red, patrol);
    }
    for (std::size_t slot = 0; slot < blues.count; ++slot)
    {
        std::vector<float> const seenByBlue = ObservationOf(observer, blue, Side::Blue, slot);
        std::vector<float> const seenByRed = ObservationOf(observer, red, Side::Red, slot);
        for (std::size_t index = 0; index < seenByBlue.size(); ++index)
        {
            Check(Near(seenByBlue[index], seenByRed[index], 2e-5),
                "value " + std::to_string(index) + " of slot " + std::to_string(slot)
                    + " differs between a Blue and the Red of the half-turned game");
        }
    }
}

float EnemyFeature(std::vector<float> const& observation, std::size_t entity, Layout::Enemies::Feature feature)
{
    return observation[Layout::Enemies::Offset + entity * Layout::Enemies::Features + static_cast<std::size_t>(feature)];
}

/** @brief Enemies, own gun and ammunition: perfect information on the living enemies, the reach of my gun on each. */
void EnemiesAndGun()
{
    using Enemy = Layout::Enemies::Feature;
    Observer const observer(Settings);
    GameState state = CombatState(*Settings, 1, 3);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue.flight.position = {0.0, 0.0, 1500.0};
    blue.flight.attitude = {0.0, 0.0, 0.0};
    blue.flight.velocity = {100.0, 0.0, 0.0};
    Team& reds = state.TeamOf(Side::Red);
    // One Red ahead within reach, flying away faster; one lost; one far on the right.
    reds.units[0].flight.position = {600.0, 0.0, 1500.0};
    reds.units[0].flight.velocity = {130.0, 0.0, 0.0};
    reds.units[0].flight.attitude = {0.0, 0.0, 0.0};
    // The third Red flies square to the line between us.
    reds.units[2].flight.attitude = {0.0, 0.0, -std::atan2(0.6, 0.8)};
    reds.units[0].hitPoints = 2;
    LoseUnit(reds, 1, LossCause::Shot);
    reds.units[2].flight.position = {30000.0, 40000.0, 1500.0};
    std::vector<float> const seen = ObservationOf(observer, state, Side::Blue, 0);
    ObservationScales const& scales = Settings->arena.observation;
    Check(EnemyFeature(seen, 0, Enemy::Present) == 1.0F && Near(EnemyFeature(seen, 0, Enemy::Forward), 600.0 / scales.relativePosition, 1e-6)
            && Near(EnemyFeature(seen, 0, Enemy::Right), 0.0, 1e-6),
        "an enemy ahead, in the viewer's body axes");
    Check(Near(EnemyFeature(seen, 0, Enemy::VelocityForward), 30.0 / scales.relativeVelocity, 1e-6), "its relative velocity");
    Check(Near(EnemyFeature(seen, 0, Enemy::Damage), 1.0 / 3.0, 1e-6), "its damage");
    // Its aspect: the first Red flies my heading and I am in its six o'clock; the third, ahead
    // on my right, flies square to our line: I am abeam of it.
    Check(Near(EnemyFeature(seen, 0, Enemy::Aspect), 1.0, 1e-6), "an enemy ahead on my heading: I am in its six o'clock");
    Check(Near(EnemyFeature(seen, 2, Enemy::Aspect), 0.0, 1e-6), "abeam of an enemy: aspect 0");
    {
        GameState facing = state;
        facing.TeamOf(Side::Red).units[0].flight.attitude.heading = ppo::shared::math3d::Pi;
        std::vector<float> const faced = ObservationOf(observer, facing, Side::Blue, 0);
        Check(Near(EnemyFeature(faced, 0, Enemy::Aspect), -1.0, 1e-6), "an enemy that faces me: aspect -1");
        GameState turned = state;
        turned.TeamOf(Side::Blue).units[0].flight.attitude.heading = 0.5 * ppo::shared::math3d::Pi;
        std::vector<float> const sideways = ObservationOf(observer, turned, Side::Blue, 0);
        Check(Near(EnemyFeature(sideways, 0, Enemy::Aspect), 1.0, 1e-6), "the aspect does not depend on where I look");
    }
    for (std::size_t feature = 0; feature < Layout::Enemies::Features; ++feature)
    {
        Check(seen[Layout::Enemies::Offset + Layout::Enemies::Features + feature] == 0.0F, "a lost enemy is masked");
    }
    // 50 km away, well beyond the scale: the distance is compressed, 1 + ln(distance / scale),
    // and the direction is kept exactly, so that a far enemy keeps its bearing and its range.
    double const far = 1.0 + std::log(50000.0 / scales.relativePosition);
    Check(EnemyFeature(seen, 2, Enemy::Present) == 1.0F && Near(EnemyFeature(seen, 2, Enemy::Forward), 0.6 * far, 1e-5)
            && Near(EnemyFeature(seen, 2, Enemy::Right), 0.8 * far, 1e-5) && Near(EnemyFeature(seen, 2, Enemy::Up), 0.0, 1e-6),
        "an enemy far away is seen with its exact bearing and a compressed distance");
    {
        GameState farther = state;
        farther.TeamOf(Side::Red).units[2].flight.position = {60000.0, 80000.0, 1500.0};
        std::vector<float> const twice = ObservationOf(observer, farther, Side::Blue, 0);
        Check(Near(EnemyFeature(twice, 2, Enemy::Right), 0.8 * (far + std::log(2.0)), 1e-5),
            "twice as far is still told apart: the distance never saturates");
    }
    Check(EnemyFeature(seen, 3, Enemy::Present) == 0.0F, "no fourth enemy");
    Check(Near(Feature<Layout::Team>(seen, Layout::Team::Feature::EnemiesAlive), 2.0 / Layout::Enemies::Capacity, 1e-6),
        "the living enemies are counted");
}

/** @brief Missiles: those left, whether a launch is mine, the enemy a launch would lock, the chase and the warning. */
void Missiles()
{
    using Enemy = Layout::Enemies::Feature;
    Observer const observer(Settings);
    GameState state = CombatState(*Settings, 1, 1);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue = FlyingUnit({0.0, 0.0, 1500.0}, 0.0);
    blue.missiles = Settings->blue.missile.rounds;
    state.TeamOf(Side::Red).units[0] = FlyingUnit({5300.0, 0.0, 1500.0}, 0.0);
    auto const enemy = [](std::vector<float> const& observation, Enemy feature) {
        return observation[Layout::Enemies::Offset + static_cast<std::size_t>(feature)];
    };
    std::vector<float> const ready = ObservationOf(observer, state, Side::Blue, 0);
    Check(Feature<Layout::Self>(ready, Layout::Self::Feature::Missiles) == 1.0F
            && Feature<Layout::Self>(ready, Layout::Self::Feature::MissileAvailable) == 1.0F,
        "every missile left, the launch is mine");
    Check(enemy(ready, Enemy::Lockable) == 1.0F && enemy(ready, Enemy::MissileChasing) == 0.0F,
        "the enemy on my nose would be locked; nothing chases it yet");
    Check(LaunchMissile(state, Side::Blue, 0, *Settings), "launched");
    std::vector<float> const launched = ObservationOf(observer, state, Side::Blue, 0);
    double const rounds = static_cast<double>(Settings->blue.missile.rounds);
    Check(Near(Feature<Layout::Self>(launched, Layout::Self::Feature::Missiles), (rounds - 1.0) / rounds, 1e-6)
            && Feature<Layout::Self>(launched, Layout::Self::Feature::MissileAvailable) == 0.0F,
        "one missile less, none to launch while mine flies");
    Check(enemy(launched, Enemy::MissileChasing) == 1.0F, "my team's missile chases the enemy");
    Check(Feature<Layout::Self>(launched, Layout::Self::Feature::MissileWarning) == 0.0F, "no warning for the launcher");
    Check(Feature<Layout::Self>(ObservationOf(observer, state, Side::Red, 0), Layout::Self::Feature::MissileWarning) == 1.0F,
        "the target is warned");
    state.missiles = {};
    state.TeamOf(Side::Red).units[0].flight.position = {-5300.0, 0.0, 1500.0};
    std::vector<float> const behind = ObservationOf(observer, state, Side::Blue, 0);
    Check(enemy(behind, Enemy::Lockable) == 0.0F, "an enemy behind me is not lockable");
    Check(Feature<Layout::Self>(behind, Layout::Self::Feature::MissileAvailable) == 0.0F,
        "nothing to lock, no launch to decide");
}

/** @brief Objectives: mine first, the enemy's when the game has one; a hostile zone is seen by the lidar of the camp it threatens. */
void ObjectivesAndZones()
{
    using Target = Layout::Objectives::Feature;
    Observer const observer(Settings);
    GameState state = CombatState(*Settings, 1, 1);
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue.flight.position = {0.0, 0.0, 1500.0};
    blue.flight.attitude = {0.0, 0.0, 0.0};
    auto const target = [](std::vector<float> const& seen, std::size_t entity, Target feature) {
        return seen[Layout::Objectives::Offset + entity * Layout::Objectives::Features + static_cast<std::size_t>(feature)];
    };
    std::vector<float> const none = ObservationOf(observer, state, Side::Blue, 0);
    Check(target(none, 0, Target::Present) == 0.0F && target(none, 1, Target::Present) == 0.0F, "no objective: both masked");
    state.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    state.objectives[TeamIndex(Side::Blue)].target.hitPoints = 4;
    std::vector<float> const mine = ObservationOf(observer, state, Side::Blue, 0);
    ppo::shared::world3d::GroundObjective const& objective = state.objectives[TeamIndex(Side::Blue)].target;
    double const scale = Settings->arena.observation.relativePosition;
    Check(target(mine, 0, Target::Present) == 1.0F && target(mine, 0, Target::Mine) == 1.0F
            && Near(target(mine, 0, Target::Damage), 0.6, 1e-6),
        "my objective, with its damage");
    // Its direction is exact; its distance is in scales, compressed beyond one scale.
    double const distance = ppo::shared::math3d::Norm(objective.position - blue.flight.position);
    double const range = distance <= scale ? distance / scale : 1.0 + std::log(distance / scale);
    Check(target(mine, 0, Target::Forward) < 0.0F && Near(target(mine, 0, Target::Up), -1500.0 / distance * range, 1e-6)
            && Near(target(mine, 0, Target::Forward), objective.position.x / distance * range, 1e-6),
        "it is behind and below a Blue that flies north over the centre");
    Check(target(mine, 1, Target::Present) == 0.0F, "the enemy has none: masked");
    std::vector<float> const seenByRed = ObservationOf(observer, state, Side::Red, 0);
    Check(target(seenByRed, 0, Target::Present) == 0.0F && target(seenByRed, 1, Target::Present) == 1.0F
            && target(seenByRed, 1, Target::Mine) == 0.0F,
        "a Red sees the blue objective as the enemy's");
    // A zone hostile to the Blues, 4.7 km ahead of the Blue: its lidar sees the wall, a Red's does not.
    state.zones[0] = {4725.0 + Settings->arena.hostileZones.radius, 0.0, Settings->arena.hostileZones.radius, Side::Blue};
    state.zoneCount = 1;
    ppo::shared::sensors3d::LidarSettings const& lidar = Settings->arena.lidar.lidar;
    // A ray of the row nearest to the horizon, in the middle column: the nose.
    std::size_t const nose = (lidar.elevationRays / 2) * lidar.azimuthRays + lidar.azimuthRays / 2;
    std::vector<float> const zoned = ObservationOf(observer, state, Side::Blue, 0);
    float const ahead = zoned[Layout::Lidar::Offset + nose];
    Check(ahead > 0.3F && ahead < 0.4F, "the Blue's lidar sees the hostile zone about 4.7 km ahead");
    Check(mine[Layout::Lidar::Offset + nose] == 1.0F, "without the zone the nose ray sees nothing");
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.flight.position = blue.flight.position;
    red.flight.attitude = blue.flight.attitude;
    blue.flight.position = {-22750.0, -22750.0, 1500.0};
    Check(ObservationOf(observer, state, Side::Red, 0)[Layout::Lidar::Offset + nose] == 1.0F,
        "a Red at the same place does not see a zone that is not hostile to it");
}

/** @brief The pressure seen by one living member of the team. */
float ObservedPressure(Observer const& observer, GameState const& state, Side side, std::size_t slot)
{
    return Feature<Layout::Team>(ObservationOf(observer, state, side, slot), Layout::Team::Feature::Pressure);
}

/** @brief Close contact alone gives no pressure without a living objective of the viewer's camp. */
void PressureRequiresObjective()
{
    Observer const observer(Settings);
    GameState state = CombatState(*Settings, 1, 1);
    Objective& redObjective = state.objectives[TeamIndex(Side::Red)];
    redObjective = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Red)};
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    blue.flight.position = redObjective.target.position + Vec3{0.0, 0.0, 3000.0};
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.flight.position = blue.flight.position + Vec3{1000.0, 0.0, 0.0};
    Check(ObservedPressure(observer, state, Side::Blue, 0) == 0.0F, "an enemy objective alone gives no pressure");
    Check(ObservedPressure(observer, state, Side::Red, 0) == 1.0F, "an intruder over the defended objective gives full pressure");
    redObjective.target.hitPoints = 0;
    Check(ObservedPressure(observer, state, Side::Red, 0) == 0.0F, "a destroyed objective gives no pressure");
    state.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    red = Unit{};
    red.pending = true;
    Check(ObservedPressure(observer, state, Side::Blue, 0) == 0.0F, "a pending enemy exerts no pressure");
}

/** @brief Only the most threatening enemy sets pressure, even during a close fight far from the objective. */
void TeamPressure()
{
    Observer const observer(Settings);
    GameState state = CombatState(*Settings, 2, 2);
    state.arena = MakeArena(Settings->arena, 70000.0);
    Objective& own = state.objectives[TeamIndex(Side::Blue)];
    own = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    Team& blues = state.TeamOf(Side::Blue);
    Team& reds = state.TeamOf(Side::Red);
    double const radius = Settings->arena.objective.threatRadius;
    // The wingman is just 1 km from a receding enemy, far outside the objective's threat area.
    blues.units[1].flight.position = {25000.0, 0.0, 3000.0};
    reds.units[0].flight = FlyingUnit({26000.0, 0.0, 3000.0}, 0.0, 350.0).flight;
    // At 1.5 radii the approach risk is 0.75, higher than the time risk at 200 m/s.
    Vec3 const approaching = own.target.position + Vec3{1.5 * radius, 0.0, 3000.0};
    reds.units[1].flight = FlyingUnit(approaching, Pi, 200.0).flight;
    Check(Near(ObservedPressure(observer, state, Side::Blue, 0), 0.75, 1e-6)
            && Near(ObservedPressure(observer, state, Side::Blue, 1), 0.75, 1e-6),
        "both teammates see the greatest individual risk, independent of the attacker's altitude");
    std::swap(reds.units[0].flight, reds.units[1].flight);
    Check(Near(ObservedPressure(observer, state, Side::Blue, 0), 0.75, 1e-6), "enemy ordering leaves pressure unchanged");
    reds.units[0].flight = FlyingUnit(approaching, Pi, 350.0).flight;
    double const timeRisk = 1.0 - (0.5 * radius / 350.0) / 120.0;
    Check(Near(ObservedPressure(observer, state, Side::Blue, 0), timeRisk, 1e-6),
        "a shorter time to intrusion can outweigh proximity to the objective");
    LoseUnit(reds, 0, LossCause::Shot);
    Check(ObservedPressure(observer, state, Side::Blue, 1) == 0.0F,
        "an aircraft within lock range poses no threat when distant and receding from the objective");
    // Same geometry, different radial speeds. A jet 28 km out reaches the 14 km perimeter in 40 s.
    Vec3 const distant = own.target.position + Vec3{2.0 * radius, 0.0, 3000.0};
    reds.units[1].flight = FlyingUnit(distant, Pi, 350.0).flight;
    Check(Near(ObservedPressure(observer, state, Side::Blue, 0), 2.0 / 3.0, 1e-6),
        "time to the perimeter uses the jet's horizontal closing speed");
    reds.units[1].flight = FlyingUnit(distant, 0.0, 350.0).flight;
    Check(Near(ObservedPressure(observer, state, Side::Blue, 0), 0.075, 1e-6),
        "a receding jet has only the attenuated distance risk");
    LoseUnit(reds, 1, LossCause::Shot);
    Check(ObservedPressure(observer, state, Side::Blue, 0) == 0.0F, "no living enemy means zero pressure");
}

/** @brief A combat seen by a Red is what a Blue sees in the game with the camps exchanged. */
void CombatSymmetry()
{
    Observer const observer(Settings);
    GameState state = CombatState(*Settings, 3, 4);
    Team& blues = state.TeamOf(Side::Blue);
    Team& reds = state.TeamOf(Side::Red);
    blues.units[0].flight.attitude = {0.3, 0.1, 0.7};
    blues.units[1].gun.rounds = 40;
    blues.units[1].events.fired = true;
    blues.units[1].gun.sinceShot = 0.0;
    reds.units[0].flight.position = {3200.0, -2100.0, 4200.0};
    reds.units[0].flight.attitude = {-0.5, 0.2, 2.9};
    reds.units[2].hitPoints = 1;
    reds.units[3].gun.sinceShot = 1.3;
    LoseUnit(reds, 1, LossCause::Shot);
    state.seconds = 77.0;
    // An objective for each camp, one damaged, and zones hostile to one camp or the other.
    state.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    state.objectives[TeamIndex(Side::Red)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Red)};
    state.objectives[TeamIndex(Side::Red)].target.hitPoints = 3;
    // Placed so that no aircraft flies along a zone's edge, where a ray grazes the wall.
    state.zones[0] = {2100.0, 6900.0, 4000.0, Side::Red};
    state.zones[1] = {-1300.0, -4000.0, 4000.0, Side::Blue};
    state.zoneCount = 2;
    GameState const swapped = SwapCamps(*Settings, state);
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        std::vector<float> const seenByRed = ObservationOf(observer, state, Side::Red, slot);
        std::vector<float> const seenByBlue = ObservationOf(observer, swapped, Side::Blue, slot);
        for (std::size_t index = 0; index < seenByRed.size(); ++index)
        {
            Check(Near(seenByRed[index], seenByBlue[index], 2e-5),
                "value " + std::to_string(index) + " of slot " + std::to_string(slot)
                    + " differs between a Red and the Blue of the game with the camps exchanged");
        }
    }
}

/** @brief The lidar sees the arena's limits and the safety sphere of a living teammate only. */
void Lidar()
{
    Observer const observer(Settings);
    GameState state = StateWithTeam(*Settings, Side::Blue, 2);
    Team& team = state.TeamOf(Side::Blue);
    team.units[0].flight.position = {0.0, 0.0, 4300.0};
    team.units[1].flight.position = {28000.0, 28000.0, 4300.0};
    std::vector<float> ranges(observer.LidarRays());
    observer.ScanLidar(state, Side::Blue, 0, ranges.data());
    // The rows near the horizon (rows 3 and 4 of 8) reach neither the floor nor the ceiling.
    for (std::size_t ray = 3 * 16; ray < 5 * 16; ++ray)
    {
        Check(ranges[ray] == 1.0F, "in the middle of the arena, away from everyone, the horizon rows see nothing");
    }
    Check(ranges[0] < 1.0F && ranges[7 * 16] < 1.0F, "the steep rows see the floor and the ceiling");
    // Banked and pitched, the scan is the same: the lidar sweeps the level frame of the heading.
    team.units[0].flight.attitude = {Pi / 4.0, 10.0 * Pi / 180.0, 0.0};
    std::vector<float> banked(observer.LidarRays());
    observer.ScanLidar(state, Side::Blue, 0, banked.data());
    Check(banked == ranges, "bank and pitch do not turn the lidar");
    team.units[0].flight.attitude = {0.0, 0.0, 0.0};
    // A teammate 3675 m ahead: the rays ahead stop on its 700 m sphere.
    team.units[1].flight.position = {3675.0, 0.0, 4300.0};
    observer.ScanLidar(state, Side::Blue, 0, ranges.data());
    std::size_t const ahead = 3 * 16 + 8;
    Check(ranges[ahead] < 0.3F && ranges[ahead] > 0.2F, "a teammate 3675 m ahead is seen at about 2975 m");
    LoseUnit(team, 1, LossCause::Boundary);
    observer.ScanLidar(state, Side::Blue, 0, ranges.data());
    Check(ranges[ahead] == 1.0F, "a lost teammate is not an obstacle");
    std::vector<float> const observation = ObservationOf(observer, state, Side::Blue, 0);
    Check(observation[Layout::Lidar::Offset + ahead] == 1.0F, "the lidar group of the observation is the scan");
}

} // namespace

/**
 * @brief The patrol's guidance point: the one PatrolTracking and FormationKeeping pay, in the
 *        heading frame. Two leaders in the same pose, 750 m before the turn of a 10 km leg and
 *        4 750 m before the turn of an 18 km leg (radius 5 600 m), observed everything alike
 *        under cloudbreak@6 while their point is 17 degrees right and dead ahead.
 */
void PatrolGuidance()
{
    Observer const observer(Settings);
    double const lookahead = Settings->arena.patrol.lookahead;
    auto leaderBeforeTurn = [](double straight, double before) {
        GameState state = StateWithTeam(*Settings, Side::Blue, 1);
        Racetrack& track = state.TeamOf(Side::Blue).patrols[0].track;
        track.straight = straight;
        track.turnRadius = 5600.0;
        Unit& leader = state.TeamOf(Side::Blue).units[0];
        leader.flight.position = PointOnTrack(track, straight - before);
        leader.flight.altitude = leader.flight.position.z;
        leader.flight.attitude.heading = track.heading;
        return state;
    };
    auto guidance = [](std::vector<float> const& observation) {
        using Guidance = Layout::Patrol::Feature;
        return Vec3{Feature<Layout::Patrol>(observation, Guidance::GuidanceForward),
            Feature<Layout::Patrol>(observation, Guidance::GuidanceRight), Feature<Layout::Patrol>(observation, Guidance::GuidanceUp)};
    };
    GameState const shortLeg = leaderBeforeTurn(10000.0, 750.0);
    GameState const longLeg = leaderBeforeTurn(18000.0, 4750.0);
    Check(ppo::shared::math3d::Distance(shortLeg.TeamOf(Side::Blue).units[0].flight.position,
              longLeg.TeamOf(Side::Blue).units[0].flight.position) < 1e-6,
        "the two leaders fly the same pose");
    Vec3 const turning = guidance(ObservationOf(observer, shortLeg, Side::Blue, 0));
    Vec3 const straightOn = guidance(ObservationOf(observer, longLeg, Side::Blue, 0));
    double const bearing = std::atan2(turning.y, turning.x) * 180.0 / Pi;
    Check(Near(bearing, 17.1, 0.1), "before the turn of the short leg the point is 17 degrees right");
    Check(Near(straightOn.y, 0.0, 1e-6) && Near(straightOn.z, 0.0, 1e-6)
            && Near(straightOn.x, lookahead / Settings->arena.observation.trackOffset, 1e-5),
        "on the long leg it is dead ahead, at the look-ahead distance over the track scale");
    // The point is the one the reward aims at.
    Team const& team = shortLeg.TeamOf(Side::Blue);
    Vec3 const aimed = *PatrolGuidancePoint(team, 0, Settings->arena.patrol);
    Vec3 const expected = TrackGuidancePoint(team.patrols[0].track, team.units[0].flight.position, lookahead);
    Check(ppo::shared::math3d::Distance(aimed, expected) < 1e-9, "the leader's guidance point is TrackGuidancePoint");
    // Above the track the point keeps the track's height: the leader sees it below.
    GameState above = longLeg;
    above.TeamOf(Side::Blue).units[0].flight.position.z += 1000.0;
    Check(guidance(ObservationOf(observer, above, Side::Blue, 0)).z < 0.0, "a leader above its racetrack sees its point below");

    // A wingman aims at its wedge place carried the look-ahead along the leader's heading.
    GameState wedge = StateWithTeam(*Settings, Side::Blue, 2);
    Team& pair = wedge.TeamOf(Side::Blue);
    pair.units[1].flight.position = *WedgePlace(pair, 1, Settings->arena.patrol);
    pair.units[1].flight.altitude = pair.units[1].flight.position.z;
    Vec3 const inPlace = guidance(ObservationOf(observer, wedge, Side::Blue, 1));
    Check(Near(inPlace.x, lookahead / Settings->arena.observation.trackOffset, 1e-5) && Near(inPlace.y, 0.0, 1e-6),
        "a wingman in place, flying its leader's heading, sees its point dead ahead");
    GameState ahead = wedge;
    ahead.TeamOf(Side::Blue).units[1].flight.position.x += 1000.0;
    Check(guidance(ObservationOf(observer, ahead, Side::Blue, 1)).x < inPlace.x, "a wingman ahead of its place sees its point nearer");
    // The leader lost: the wingman who takes over aims at the racetrack, from its own projection.
    GameState orphan = wedge;
    LoseUnit(orphan.TeamOf(Side::Blue), 0, LossCause::Boundary);
    PromoteLeaders(orphan.TeamOf(Side::Blue));
    Team const& survivors = orphan.TeamOf(Side::Blue);
    Vec3 const promoted = *PatrolGuidancePoint(survivors, 1, Settings->arena.patrol);
    Check(ppo::shared::math3d::Distance(promoted,
              TrackGuidancePoint(survivors.patrols[0].track, survivors.units[1].flight.position, lookahead)) < 1e-9,
        "the wingman promoted leader aims at its racetrack");
    Check(!PatrolGuidancePoint(survivors, 0, Settings->arena.patrol), "a lost unit has no guidance");
}

int main()
{
    return ppo::shared::testing::Run("CloudbreakObservationTests", [] {
        OwnFlight();
        HeadingFrameAndPatrol();
        PatrolGuidance();
        Masks();
        CampSymmetry();
        EnemiesAndGun();
        Missiles();
        ObjectivesAndZones();
        PressureRequiresObjective();
        TeamPressure();
        CombatSymmetry();
        Lidar();
    });
}
