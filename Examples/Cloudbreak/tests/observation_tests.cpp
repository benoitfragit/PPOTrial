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

/** @brief Own flight quantities: normalized on their domain, softly saturated, never clamped. */
void OwnFlight()
{
    Observer const observer(Settings);
    GameState state = StateWithTeam(*Settings, Side::Blue, 1);
    Unit& unit = state.TeamOf(Side::Blue).units[0];
    FlightDomains const& domains = Settings->blueAircraft.domains;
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
    Check(Near(Feature<Layout::Patrol>(leader, Layout::Patrol::Feature::EngageAvailable), 0.0),
        "without enemy the engage output is not available");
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
    // An irregular scene: attitudes, speeds, a lost unit, an engaged patrol, laps in progress.
    blues.units[0].flight.attitude = {0.4, -0.1, 1.1};
    blues.units[0].flight.velocity = {40.0, 80.0, -5.0};
    blues.units[1].flight.position = {-1200.0, 3300.0, 2600.0};
    blues.units[3].flight.attitude = {-0.7, 0.3, -2.0};
    blues.units[3].flight.position = {6900.0, -7000.0, 500.0};
    LoseUnit(blues, 2, LossCause::Boundary);
    PromoteLeaders(blues);
    blues.patrols[1].mode = PatrolMode::Engaged;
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
        Lidar();
    });
}
