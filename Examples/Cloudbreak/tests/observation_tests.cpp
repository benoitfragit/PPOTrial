/**
 * @file Examples/Cloudbreak/tests/observation_tests.cpp
 * @brief Regressions of the observation: body axes of relative quantities, soft
 *        normalization without clamp, role and patrol fields, masks (P = 1, lost teammates,
 *        no enemy), camp symmetry (a Red observes what a Blue observes in the half-turned
 *        game), finite values, and the lidar's obstacles.
 */
#include "observation.hpp"

#include "check.hpp"
#include "cloudbreak_layout.hpp"
#include "test_state.hpp"

#include <cmath>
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

/** @brief A world line as a unit vector in level axes turned to `heading`: forward, right, up. */
Vec3 LevelDirection(Vec3 line, double heading)
{
    double const length = ppo::shared::math3d::Norm(line);
    return {(line.x * std::cos(heading) + line.y * std::sin(heading)) / length,
        (line.y * std::cos(heading) - line.x * std::sin(heading)) / length, line.z / length};
}

/** @brief Whether the observation's course of the patrol is `direction`. */
bool CourseIs(std::vector<float> const& observation, Vec3 direction)
{
    using Field = Layout::Patrol::Feature;
    return Near(Feature<Layout::Patrol>(observation, Field::CourseForward), direction.x, 1e-6)
        && Near(Feature<Layout::Patrol>(observation, Field::CourseRight), direction.y, 1e-6)
        && Near(Feature<Layout::Patrol>(observation, Field::CourseUp), direction.z, 1e-6);
}

/** @brief Own flight quantities: normalized on their domain, softly saturated, never clamped. */
void OwnFlight()
{
    Observer const observer(Settings);
    GameState state = StateWithTeam(*Settings, Side::Blue, 1);
    Unit& unit = state.TeamOf(Side::Blue).units[0];
    FlightDomains const& domains = Settings->blue.aircraft.domains;
    unit.flight.airspeed = 0.5 * (domains.airspeed.minimum + domains.airspeed.maximum);
    unit.flight.position = {3750.0, -7500.0, domains.altitude.maximum};
    unit.flight.attitude = {0.5, 0.2, Pi / 2.0};
    std::vector<float> observation = ObservationOf(observer, state, Side::Blue, 0);
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::Airspeed), 0.0, 1e-6),
        "the middle of the airspeed domain observes 0");
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::Altitude), 1.0, 1e-6),
        "the top of the altitude domain observes 1");
    Check(Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::RollSin), std::sin(0.5), 1e-6)
            && Near(Feature<Layout::Flight>(observation, Layout::Flight::Feature::PitchCos), std::cos(0.2), 1e-6),
        "angles are observed as sine and cosine");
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

/** @brief Relative quantities are in body axes; role, wedge place and patrol fields follow the rules. */
void BodyAxesAndPatrol()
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
    Check(Near(Feature<Layout::Patrol>(wingman, Layout::Patrol::Feature::SlotOffsetForward),
              ppo::shared::obsnorm::SoftSaturate(offset.x / scales.wedgeOffset), 1e-6),
        "the wedge place is observed in body axes, softly saturated");
    Check(Near(MateFeature(wingman, 0, Layout::Mates::Feature::Leader), 1.0)
            && Near(MateFeature(wingman, 0, Layout::Mates::Feature::SamePatrol), 1.0),
        "a wingman sees which teammate leads its patrol");
    // The racetrack's direction of flight is a unit vector in body axes.
    float const tangentForward = Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackTangentForward);
    float const tangentRight = Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackTangentRight);
    float const tangentUp = Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::TrackTangentUp);
    Check(Near(tangentForward * tangentForward + tangentRight * tangentRight + tangentUp * tangentUp, 1.0, 1e-5),
        "the track's direction of flight is a unit vector in body axes");
    // The course of the patrol (the direction its reward measures) is observed level, turned
    // to the heading: a leader below its racetrack, heading 0.7, then banked and nose down.
    Unit& lead = team.units[0];
    lead.flight.position = PointOnTrack(team.patrols[0].track, 2500.0) + Vec3{300.0, -200.0, -400.0};
    lead.flight.attitude = {0.0, 0.0, 0.7};
    Vec3 const leaderCourse = LevelDirection(PatrolCourse(team, 0, Settings->arena.patrol), 0.7);
    Check(CourseIs(ObservationOf(observer, state, Side::Blue, 0), leaderCourse) && leaderCourse.z > 0.0,
        "a leader observes the unit direction of its patrol's course, level and turned to its heading");
    lead.flight.attitude = {0.9, -0.3, 0.7};
    Check(CourseIs(ObservationOf(observer, state, Side::Blue, 0), leaderCourse),
        "the roll and the pitch of the aircraft do not move the observed course");
    team.units[2].flight.attitude = {-0.6, 0.2, 2.0};
    Check(CourseIs(ObservationOf(observer, state, Side::Blue, 2), LevelDirection(PatrolCourse(team, 2, Settings->arena.patrol), 2.0)),
        "a wingman observes the course to its wedge place carried ahead");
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
            Check(std::isfinite(value) && std::abs(value) <= 2.0F, "every observed value is finite and bounded");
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
    blues.units[0].flight.velocity = {40.0, 80.0, -5.0};
    blues.units[1].flight.position = {-1200.0, 3300.0, 2600.0};
    blues.units[3].flight.attitude = {-0.7, 0.3, -2.0};
    blues.units[3].flight.position = {6900.0, -7000.0, 500.0};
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
    // One Red ahead within reach, flying away faster; one lost; one far on the right, firing.
    reds.units[0].flight.position = {600.0, 0.0, 1500.0};
    reds.units[0].flight.velocity = {130.0, 0.0, 0.0};
    reds.units[0].flight.attitude = {0.0, 0.0, 0.0};
    reds.units[2].flight.attitude = {0.0, 0.0, 0.0};
    reds.units[0].hitPoints = 2;
    LoseUnit(reds, 1, LossCause::Shot);
    reds.units[2].flight.position = {0.0, 6000.0, 1500.0};
    reds.units[2].events.fired = true;
    reds.units[2].gun.sinceShot = 0.0;
    reds.units[0].gun.sinceShot = 2.5;
    std::vector<float> const seen = ObservationOf(observer, state, Side::Blue, 0);
    ObservationScales const& scales = Settings->arena.observation;
    Check(EnemyFeature(seen, 0, Enemy::Present) == 1.0F && Near(EnemyFeature(seen, 0, Enemy::Forward), 600.0 / scales.relativePosition, 1e-6)
            && Near(EnemyFeature(seen, 0, Enemy::Right), 0.0, 1e-6),
        "an enemy ahead, in the viewer's body axes");
    Check(Near(EnemyFeature(seen, 0, Enemy::VelocityForward), 30.0 / scales.relativeVelocity, 1e-6), "its relative velocity");
    Check(Near(EnemyFeature(seen, 0, Enemy::Damage), 1.0 / 3.0, 1e-6), "its damage");
    float const range = EnemyFeature(seen, 0, Enemy::Range);
    Check(range > -1.0F && range < 1.0F, "an enemy within the reach of my gun is between -1 and 1");
    Check(EnemyFeature(seen, 0, Enemy::Firing) == 0.0F && Near(EnemyFeature(seen, 0, Enemy::SinceShot), 2.5 / scales.shotMemory, 1e-6),
        "it is not firing, and when it last fired");
    // Its nose and its aspect: the first Red flies my heading and I am in its six o'clock; the
    // third, on my right, heads north like me: I am abeam of it.
    Check(Near(EnemyFeature(seen, 0, Enemy::NoseForward), 1.0, 1e-6) && Near(EnemyFeature(seen, 0, Enemy::NoseRight), 0.0, 1e-6)
            && Near(EnemyFeature(seen, 0, Enemy::Aspect), 1.0, 1e-6),
        "an enemy ahead on my heading: its nose along mine, and I am in its six o'clock");
    Check(Near(EnemyFeature(seen, 2, Enemy::Aspect), 0.0, 1e-6), "abeam of an enemy: aspect 0");
    {
        GameState facing = state;
        facing.TeamOf(Side::Red).units[0].flight.attitude.heading = ppo::shared::math3d::Pi;
        std::vector<float> const faced = ObservationOf(observer, facing, Side::Blue, 0);
        Check(Near(EnemyFeature(faced, 0, Enemy::NoseForward), -1.0, 1e-6) && Near(EnemyFeature(faced, 0, Enemy::Aspect), -1.0, 1e-6),
            "an enemy that faces me: its nose against mine, aspect -1");
        GameState turned = state;
        turned.TeamOf(Side::Blue).units[0].flight.attitude.heading = 0.5 * ppo::shared::math3d::Pi;
        std::vector<float> const sideways = ObservationOf(observer, turned, Side::Blue, 0);
        Check(Near(EnemyFeature(sideways, 0, Enemy::NoseRight), -1.0, 1e-6) && Near(EnemyFeature(sideways, 0, Enemy::Aspect), 1.0, 1e-6),
            "the nose is in my axes, the aspect does not depend on where I look");
        GameState climbing = state;
        climbing.TeamOf(Side::Red).units[0].flight.attitude.pitch = 0.3;
        std::vector<float> const climbed = ObservationOf(observer, climbing, Side::Blue, 0);
        Check(Near(EnemyFeature(climbed, 0, Enemy::NoseUp), std::sin(0.3), 1e-6), "a climbing enemy's nose points up");
    }
    for (std::size_t feature = 0; feature < Layout::Enemies::Features; ++feature)
    {
        Check(seen[Layout::Enemies::Offset + Layout::Enemies::Features + feature] == 0.0F, "a lost enemy is masked");
    }
    Check(EnemyFeature(seen, 2, Enemy::Present) == 1.0F && EnemyFeature(seen, 2, Enemy::Right) > 1.0F
            && EnemyFeature(seen, 2, Enemy::Right) < 2.0F,
        "an enemy far away is seen, softly saturated");
    Check(EnemyFeature(seen, 2, Enemy::Range) > 1.0F && EnemyFeature(seen, 2, Enemy::Range) <= 2.0F,
        "out of reach: above 1, softly saturated");
    Check(EnemyFeature(seen, 2, Enemy::Firing) == 1.0F && EnemyFeature(seen, 2, Enemy::SinceShot) == 0.0F, "it fires now");
    Check(EnemyFeature(seen, 3, Enemy::Present) == 0.0F, "no fourth enemy");
    Check(Near(Feature<Layout::Team>(seen, Layout::Team::Feature::EnemiesAlive), 2.0 / Layout::Enemies::Capacity, 1e-6),
        "the living enemies are counted");
    // My gun: its reach along my nose, larger nose down than nose up; rounds and cooldown.
    float const level = Feature<Layout::Gun>(seen, Layout::Gun::Feature::NoseRange);
    Check(level > 0.3F && level <= 1.0F, "the reach along the nose is a share of the weapon's longest range");
    blue.flight.attitude.pitch = -0.6;
    float const down = Feature<Layout::Gun>(ObservationOf(observer, state, Side::Blue, 0), Layout::Gun::Feature::NoseRange);
    blue.flight.attitude.pitch = 0.6;
    float const up = Feature<Layout::Gun>(ObservationOf(observer, state, Side::Blue, 0), Layout::Gun::Feature::NoseRange);
    Check(down > level && level > up, "nose down reaches farther than nose up");
    Check(Feature<Layout::Self>(seen, Layout::Self::Feature::Ammunition) == 1.0F
            && Feature<Layout::Self>(seen, Layout::Self::Feature::Cooldown) == 0.0F,
        "a full gun, ready");
    blue.gun.rounds = Settings->blue.weapon.gun.rounds / 2;
    blue.gun.sinceShot = 0.5 * Settings->blue.weapon.gun.shotInterval;
    std::vector<float> const fired = ObservationOf(observer, state, Side::Blue, 0);
    Check(Near(Feature<Layout::Self>(fired, Layout::Self::Feature::Ammunition), 0.5, 1e-6)
            && Near(Feature<Layout::Self>(fired, Layout::Self::Feature::Cooldown), 0.5, 1e-6),
        "half the rounds left, half the interval to wait");
    // Whether my request for a shot is read: yes with enemies, not when my gun is assisted.
    Check(Feature<Layout::Self>(fired, Layout::Self::Feature::FireAvailable) == 1.0F, "with enemies, firing is mine to decide");
    state.assistedGuns = true;
    Check(Feature<Layout::Self>(ObservationOf(observer, state, Side::Blue, 0), Layout::Self::Feature::FireAvailable) == 0.0F,
        "with an assisted gun, firing is not mine to decide");
    state.assistedGuns = false;
    GameState const alone = StateWithTeam(*Settings, Side::Blue, 1);
    Check(Feature<Layout::Self>(ObservationOf(observer, alone, Side::Blue, 0), Layout::Self::Feature::FireAvailable) == 0.0F,
        "without enemies in the episode there is nothing to fire at");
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
    Check(target(mine, 0, Target::Forward) < 0.0F && Near(target(mine, 0, Target::Up), -1500.0 / scale, 1e-6)
            && Near(target(mine, 0, Target::Forward), ppo::shared::obsnorm::SoftSaturate(objective.position.x / scale), 1e-6),
        "it is behind and below a Blue that flies north over the centre");
    Check(target(mine, 1, Target::Present) == 0.0F, "the enemy has none: masked");
    std::vector<float> const seenByRed = ObservationOf(observer, state, Side::Red, 0);
    Check(target(seenByRed, 0, Target::Present) == 0.0F && target(seenByRed, 1, Target::Present) == 1.0F
            && target(seenByRed, 1, Target::Mine) == 0.0F,
        "a Red sees the blue objective as the enemy's");
    // A zone hostile to the Blues, 1 km ahead of the Blue: its lidar sees the wall, a Red's does not.
    state.zones[0] = {1000.0 + Settings->arena.hostileZones.radius, 0.0, Settings->arena.hostileZones.radius, Side::Blue};
    state.zoneCount = 1;
    ppo::shared::sensors3d::LidarSettings const& lidar = Settings->arena.lidar.lidar;
    // A ray of the row nearest to the horizon, in the middle column: the nose.
    std::size_t const nose = (lidar.elevationRays / 2) * lidar.azimuthRays + lidar.azimuthRays / 2;
    std::vector<float> const zoned = ObservationOf(observer, state, Side::Blue, 0);
    float const ahead = zoned[Layout::Lidar::Offset + nose];
    Check(ahead > 0.3F && ahead < 0.4F, "the Blue's lidar sees the hostile zone about 1 km ahead");
    Check(mine[Layout::Lidar::Offset + nose] == 1.0F, "without the zone the nose ray sees nothing");
    Unit& red = state.TeamOf(Side::Red).units[0];
    red.flight.position = blue.flight.position;
    red.flight.attitude = blue.flight.attitude;
    blue.flight.position = {-5000.0, -5000.0, 1500.0};
    Check(ObservationOf(observer, state, Side::Red, 0)[Layout::Lidar::Offset + nose] == 1.0F,
        "a Red at the same place does not see a zone that is not hostile to it");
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
    reds.units[0].flight.position = {1200.0, -800.0, 2100.0};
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
    state.zones[0] = {800.0, 2600.0, 1500.0, Side::Red};
    state.zones[1] = {-500.0, -1500.0, 1500.0, Side::Blue};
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
    team.units[0].flight.position = {0.0, 0.0, 2000.0};
    team.units[1].flight.position = {6000.0, 6000.0, 2000.0};
    std::vector<float> ranges(observer.LidarRays());
    observer.ScanLidar(state, Side::Blue, 0, ranges.data());
    // The rows near the horizon (rows 3 and 4 of 8) reach neither the floor nor the ceiling.
    for (std::size_t ray = 3 * 16; ray < 5 * 16; ++ray)
    {
        Check(ranges[ray] == 1.0F, "in the middle of the arena, away from everyone, the horizon rows see nothing");
    }
    Check(ranges[0] < 1.0F && ranges[7 * 16] < 1.0F, "the steep rows see the floor and the ceiling");
    // A teammate 800 m ahead: the rays ahead stop on its 150 m sphere.
    team.units[1].flight.position = {800.0, 0.0, 2000.0};
    observer.ScanLidar(state, Side::Blue, 0, ranges.data());
    std::size_t const ahead = 3 * 16 + 8;
    Check(ranges[ahead] < 0.3F && ranges[ahead] > 0.2F, "a teammate 800 m ahead is seen at about 650 m");
    LoseUnit(team, 1, LossCause::Boundary);
    observer.ScanLidar(state, Side::Blue, 0, ranges.data());
    Check(ranges[ahead] == 1.0F, "a lost teammate is not an obstacle");
    std::vector<float> const observation = ObservationOf(observer, state, Side::Blue, 0);
    Check(observation[Layout::Lidar::Offset + ahead] == 1.0F, "the lidar group of the observation is the scan");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakObservationTests", [] {
        OwnFlight();
        BodyAxesAndPatrol();
        Masks();
        CampSymmetry();
        EnemiesAndGun();
        ObjectivesAndZones();
        CombatSymmetry();
        Lidar();
    });
}
