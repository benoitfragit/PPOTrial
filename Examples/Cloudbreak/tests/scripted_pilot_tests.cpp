// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/scripted_pilot_tests.cpp
 * @brief Regressions of the scripted pilots: the flight laws on the real flight model of
 *        every aircraft type a red type flies (steady hold, turn, climb, no exit of the
 *        flight domain), then the tactics on states built by hand and on whole episodes.
 *
 * Why it matters: the scripted pilots are the opponents and the reference of the gates; one
 * that leaves the flight domain would make a stage easy for the wrong reason.
 */
#include "scripted_pilot.hpp"

#include "check.hpp"
#include "combat_rules.hpp"
#include "rules.hpp"
#include "test_state.hpp"

#include <cmath>
#include <set>
#include <string>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::math3d::HeadingOf;
using ppo::shared::math3d::Pi;
using ppo::shared::math3d::WrapAngle;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();
/** @brief The same with a gun on every aircraft, for the gunnery of the scripted pilots. */
std::shared_ptr<GameSettings const> const Armed = ArmedSettings();
double const Step = Settings->arena.timing.DecisionStep();

/** @brief Decision steps of a duration. */
int Steps(double seconds)
{
    return static_cast<int>(std::lround(seconds / Step));
}

/** @brief A stage of one Blue against `reds` Reds of one type, in a square arena, with or without the blue objective. */
StageSettings StageAgainst(std::string const& redType, int reds, double arenaKilometres, bool objective = false)
{
    return ParseStage("pilot-test", "{\"blue\":1,\"red\":" + std::to_string(reds)
        + ",\"mission\":\"combat\",\"arena_km\":" + std::to_string(arenaKilometres) + ",\"objective\":"
        + (objective ? "true" : "false") + ",\"max_seconds\":300,\"red_types\":{\"" + redType + "\":1}}");
}

/** @brief The command of an aircraft that holds an altitude and turns back to the centre when it is far from it. */
AircraftCommand StayAround(Unit const& unit, FlightLaws const& laws, double altitude, double airspeed, double radius)
{
    FlightGoal goal{unit.flight.attitude.heading, ClimbTowards(altitude, unit.flight, laws), airspeed};
    if (std::hypot(unit.flight.position.x, unit.flight.position.y) > radius)
    {
        goal.heading = HeadingOf({-unit.flight.position.x, -unit.flight.position.y, 0.0});
    }
    AircraftCommand command{};
    command.controls = FlyTowards(goal, unit.flight, laws);
    return command;
}

/** @brief Whether the flight state is inside the aircraft's flight domain. */
bool InDomain(ppo::shared::aircraft3d::AircraftState const& flight, FlightDomains const& domains)
{
    auto const within = [](double value, ppo::shared::obsnorm::Domain domain) {
        return value >= domain.minimum && value <= domain.maximum;
    };
    return flight.finite && within(flight.airspeed, domains.airspeed) && within(flight.angleOfAttack, domains.angleOfAttack)
        && within(flight.sideslip, domains.sideslip) && within(flight.loadFactor, domains.loadFactor);
}

/**
 * @brief The flight laws on the real model of one red type's aircraft: a steady hold, a
 *        turn of more than a quarter, a climb, without leaving the flight domain.
 */
void FlightLawsOf(RedType const& type)
{
    AircraftType const& aircraft = type.loadout.aircraft;
    std::string const name = "flight laws of " + aircraft.name + ": ";
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    // A wide arena: the aircraft flies its manoeuvres far from any wall.
    game.Configure(StageAgainst(type.name, 1, 100.0));
    std::mt19937 random(11);
    game.Reset(random);
    bool inDomain = true;
    auto const fly = [&](double goalHeading, double goalAltitude, double goalSpeed, double seconds) {
        for (int step = 0; step < Steps(seconds); ++step)
        {
            GameState const& state = game.State();
            TeamCommands blue{};
            blue[0] = StayAround(state.TeamOf(Side::Blue).units[0], Settings->blue.aircraft.laws, 3000.0, 350.0, 28000.0);
            Unit const& unit = state.TeamOf(Side::Red).units[0];
            TeamCommands red{};
            red[0].controls = FlyTowards({goalHeading, ClimbTowards(goalAltitude, unit.flight, aircraft.laws), goalSpeed},
                unit.flight, aircraft.laws);
            game.Step(blue, red);
            inDomain = inDomain && InDomain(game.State().TeamOf(Side::Red).units[0].flight, aircraft.domains);
        }
    };
    auto const flight = [&]() -> ppo::shared::aircraft3d::AircraftState const& {
        return game.State().TeamOf(Side::Red).units[0].flight;
    };
    double const heading = flight().attitude.heading;
    double const altitude = flight().altitude;
    double const speed = aircraft.trim.airspeed;
    fly(heading, altitude, speed, 30.0);
    Check(std::abs(flight().altitude - altitude) < 40.0 && std::abs(flight().airspeed - speed) < 3.0
            && std::abs(flight().attitude.roll) < 0.05 && std::abs(WrapAngle(flight().attitude.heading - heading)) < 0.05,
        name + "holds its heading, altitude and airspeed");
    double const turned = WrapAngle(heading + 2.5);
    // The heading law's tail has a time constant of v / (1.5 g): 22 s at the jet's 330 m/s trim,
    // against 13.6 s at 200 m/s, so the 60 s allowed at 200 m/s become 100 s (measured: within
    // 0.1 rad after about 65 s).
    fly(turned, altitude, speed, 100.0);
    Check(std::abs(WrapAngle(flight().attitude.heading - turned)) < 0.1, name + "turns to a heading far aside within 100 s");
    Check(std::abs(flight().altitude - altitude) < 150.0, name + "keeps its altitude through the turn");
    fly(turned, altitude + 300.0, speed, 45.0);
    Check(std::abs(flight().altitude - (altitude + 300.0)) < 60.0, name + "climbs 300 m within 45 s");
    Check(game.State().TeamOf(Side::Red).units[0].alive && inDomain, name + "never leaves the flight domain");
}

/** @brief A combat state whose Reds have a red type and whose pilots start an episode. */
GameState StateOfType(ScriptedPilot& pilot, std::string const& type, std::size_t reds,
    GameSettings const& settings = *Settings)
{
    GameState state = CombatState(settings, 1, reds);
    Team& team = state.TeamOf(Side::Red);
    for (std::size_t slot = 0; slot < reds; ++slot)
    {
        team.units[slot].redType = RedTypeIndex(settings, type);
        team.units[slot].missiles = LoadoutOf(settings, team.units[slot]).missile.rounds;
    }
    std::mt19937 random(3);
    pilot.Reset(state, Side::Red, random);
    return state;
}

/** @brief Puts the Blue `ahead` metres in front of the first Red's nose, flying the same way. */
void PlaceBlueAhead(GameState& state, double ahead)
{
    Unit const& red = state.TeamOf(Side::Red).units[0];
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    Vec3 const nose = ppo::shared::math3d::Rotation(red.flight.attitude).Forward();
    blue.flight.position = red.flight.position + nose * ahead;
    blue.flight.velocity = red.flight.velocity;
    blue.flight.attitude = red.flight.attitude;
}

/** @brief Calls of Decide until the first Red asks for a shot (or a launch), at most `most`; -1 when it never does. */
int DecisionsBeforeFire(ScriptedPilot& pilot, GameState const& state, int most, bool launch = false)
{
    for (int call = 1; call <= most; ++call)
    {
        TeamCommands commands{};
        pilot.Decide(state, Side::Red, commands);
        if (launch ? commands[0].launch : commands[0].fire)
        {
            return call;
        }
    }
    return -1;
}

/** @brief Only a fighter fires, only once its aim has held for its reaction time, only within its cone and its range. */
void WhoFiresAndWhen()
{
    ScriptedPilot pilot(Armed);
    for (char const* peaceful : {"drone", "sentinel"})
    {
        GameState state = StateOfType(pilot, peaceful, 1, *Armed);
        PlaceBlueAhead(state, 400.0);
        Check(DecisionsBeforeFire(pilot, state, 50) == -1, std::string(peaceful) + " never fires, even with a Blue in its sights");
    }
    ScriptedBehaviour const& fighter = Armed->redTypes[static_cast<std::size_t>(RedTypeIndex(*Armed, "fighter"))].behaviour;
    GameState state = StateOfType(pilot, "fighter", 1, *Armed);
    PlaceBlueAhead(state, 400.0);
    int const expected = static_cast<int>(std::ceil(fighter.reaction / Step - 1e-9));
    Check(DecisionsBeforeFire(pilot, state, 50) == std::max(expected, 1),
        "a fighter fires once its aim has held for its reaction time");
    // The aim is lost for one decision: the reaction time starts again.
    GameState aside = state;
    aside.TeamOf(Side::Blue).units[0].flight.position.z += 300.0;
    TeamCommands commands{};
    pilot.Decide(aside, Side::Red, commands);
    Check(!commands[0].fire && DecisionsBeforeFire(pilot, state, 50) == std::max(expected, 1), "a lost aim starts the reaction again");
    GameState behind = StateOfType(pilot, "fighter", 1, *Armed);
    PlaceBlueAhead(behind, -400.0);
    Check(DecisionsBeforeFire(pilot, behind, 50) == -1, "no shot at a Blue outside its cone");
    GameState far = StateOfType(pilot, "fighter", 1, *Armed);
    PlaceBlueAhead(far, 2500.0);
    Check(DecisionsBeforeFire(pilot, far, 50) == -1, "no shot at a Blue beyond its firing range");
    GameState close = StateOfType(pilot, "fighter", 1, *Armed);
    PlaceBlueAhead(close, 0.5 * Armed->blue.weapon.gun.armingDistance);
    Check(DecisionsBeforeFire(pilot, close, 50) == -1, "no shot under the arming distance");
}

/** @brief In the project's game, the missile is the only weapon: a fighter launches at a Blue it locks within its launch distance. */
void WhoLaunchesAndWhen()
{
    ScriptedPilot pilot(Settings);
    for (char const* peaceful : {"drone", "sentinel"})
    {
        GameState state = StateOfType(pilot, peaceful, 1);
        PlaceBlueAhead(state, 600.0);
        Check(DecisionsBeforeFire(pilot, state, 50, true) == -1, std::string(peaceful) + " never launches, even at a Blue on its nose");
    }
    double const launch = Settings->redTypes[static_cast<std::size_t>(RedTypeIndex(*Settings, "fighter"))].loadout.missile.launchDistance;
    GameState state = StateOfType(pilot, "fighter", 1);
    PlaceBlueAhead(state, 0.8 * launch);
    TeamCommands commands{};
    pilot.Decide(state, Side::Red, commands);
    Check(commands[0].launch && !commands[0].fire, "a fighter launches at once at a Blue locked within its launch distance, and never fires a gun");
    GameState far = StateOfType(pilot, "fighter", 1);
    PlaceBlueAhead(far, 1.5 * launch);
    Check(DecisionsBeforeFire(pilot, far, 50, true) == -1, "no launch at a Blue beyond its launch distance");
    GameState behind = StateOfType(pilot, "fighter", 1);
    PlaceBlueAhead(behind, -0.8 * launch);
    Check(DecisionsBeforeFire(pilot, behind, 50, true) == -1, "no launch at a Blue outside its seeker cone");
    GameState empty = StateOfType(pilot, "fighter", 1);
    PlaceBlueAhead(empty, 0.8 * launch);
    empty.TeamOf(Side::Red).units[0].missiles = 0;
    Check(DecisionsBeforeFire(pilot, empty, 50, true) == -1, "no launch without a missile left");
}

/** @brief A fighter patrols until a Blue comes within its pursuit range, or until the Blues launch. */
void PursuitAndProvocation()
{
    ScriptedPilot pilot(Settings);
    GameState state = StateOfType(pilot, "fighter", 1);
    ScriptedBehaviour const& fighter = Settings->redTypes[static_cast<std::size_t>(RedTypeIndex(*Settings, "fighter"))].behaviour;
    Unit const& red = state.TeamOf(Side::Red).units[0];
    Unit& blue = state.TeamOf(Side::Blue).units[0];
    // The Blue far on the Red's right, beyond the pursuit range.
    Vec3 const right = ppo::shared::math3d::Rotation(red.flight.attitude).ToWorld({0.0, 1.0, 0.0});
    blue.flight.position = red.flight.position + right * (fighter.pursuitRange + 1000.0);
    TeamCommands patrol{};
    pilot.Decide(state, Side::Red, patrol);
    GameState alone = state;
    alone.TeamOf(Side::Blue).units[0].alive = false;
    TeamCommands withoutEnemy{};
    pilot.Decide(alone, Side::Red, withoutEnemy);
    Check(patrol[0].controls == withoutEnemy[0].controls, "a Blue beyond its pursuit range does not change a fighter's patrol");
    GameState near = state;
    near.TeamOf(Side::Blue).units[0].flight.position = red.flight.position + right * (fighter.pursuitRange - 1000.0);
    TeamCommands attack{};
    pilot.Decide(near, Side::Red, attack);
    Check(attack[0].controls[1] > 0.5, "within its pursuit range, it rolls towards the Blue on its right");
    // Provoked: a Blue that launches is attacked wherever it is, for the rest of the episode.
    GameState firing = state;
    firing.TeamOf(Side::Blue).units[0].events.launched = true;
    TeamCommands provoked{};
    pilot.Decide(firing, Side::Red, provoked);
    Check(provoked[0].controls[1] > 0.5, "a fighter attacks a far Blue that launches");
    TeamCommands after{};
    pilot.Decide(state, Side::Red, after);
    Check(after[0].controls[1] > 0.5, "and keeps attacking once provoked");
    std::mt19937 random(5);
    pilot.Reset(state, Side::Red, random);
    TeamCommands nextEpisode{};
    pilot.Decide(state, Side::Red, nextEpisode);
    Check(nextEpisode[0].controls == patrol[0].controls, "a new episode forgets the provocation");
}

/** @brief Whatever its tactic, a pilot heading for a wall turns back, and one near the floor climbs. */
void StaysInside()
{
    ScriptedPilot pilot(Settings);
    for (char const* type : {"drone", "sentinel", "fighter"})
    {
        GameState state = StateOfType(pilot, type, 1);
        Unit& red = state.TeamOf(Side::Red).units[0];
        // Close to the north wall, flying north: the centre is behind, a turn either way.
        red.flight.position = {state.arena.halfNorth - 2800.0, 9275.0, 3000.0};
        red.flight.attitude = {0.0, 0.0, 0.0};
        red.flight.velocity = {350.0, 0.0, 0.0};
        state.TeamOf(Side::Blue).units[0].alive = false;
        std::mt19937 random(3);
        pilot.Reset(state, Side::Red, random);
        TeamCommands commands{};
        pilot.Decide(state, Side::Red, commands);
        Check(std::abs(commands[0].controls[1]) > 0.5, std::string(type) + " turns back from a wall");
        red.flight.position = {0.0, 0.0, state.arena.floor + 100.0};
        red.flight.altitude = state.arena.floor + 100.0;
        red.flight.velocity = {350.0, 0.0, -17.5};
        red.flight.localVelocity = red.flight.velocity;
        pilot.Decide(state, Side::Red, commands);
        Check(commands[0].controls[0] > 0.2, std::string(type) + " pulls up near the floor");
    }
}

/**
 * @brief A team of one red type flies a whole episode with a Blue that stays around; returns
 *        the final state. `redShots` counts the Reds' shots and missile launches.
 */
GameState FlyEpisode(std::string const& type, int reds, std::uint32_t seed, int& redShots, bool objective = false)
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(StageAgainst(type, reds, 70.0, objective));
    std::mt19937 random(seed);
    game.Reset(random);
    ScriptedPilot pilot(Settings);
    pilot.Reset(game.State(), Side::Red, random);
    redShots = 0;
    while (game.State().outcome == Outcome::Running)
    {
        GameState const& state = game.State();
        TeamCommands blue{};
        blue[0] = StayAround(state.TeamOf(Side::Blue).units[0], Settings->blue.aircraft.laws, 3000.0, 350.0, 18700.0);
        TeamCommands red{};
        pilot.Decide(state, Side::Red, red);
        game.Step(blue, red);
        Team const& team = game.State().TeamOf(Side::Red);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            Unit const& unit = team.units[slot];
            redShots += unit.events.fired || unit.events.launched ? 1 : 0;
            // A scripted pilot keeps its aircraft inside its flight domain, whatever it does.
            Check(!unit.alive || InDomain(unit.flight, LoadoutOf(*Settings, unit).aircraft.domains),
                type + " leaves its flight domain at " + std::to_string(game.State().seconds) + " s");
        }
    }
    return game.State();
}

/** @brief A red type may bank less while it attacks (attack_bank_rad): the rookie turns wide in a fight, not at a wall. */
void AttackBank()
{
    ScriptedPilot pilot(Settings);
    auto const rollOf = [&pilot](char const* type, bool atWall) {
        GameState state = StateOfType(pilot, type, 1);
        Unit& red = state.TeamOf(Side::Red).units[0];
        if (atWall)
        {
            // Close to the north wall, flying north: it has to turn back.
            red.flight.position = {state.arena.halfNorth - 2800.0, 9275.0, 3000.0};
            red.flight.attitude.heading = 0.0;
            red.flight.velocity = {350.0, 0.0, 0.0};
        }
        // A Blue on its right, well within its pursuit range.
        Vec3 const right = ppo::shared::math3d::Rotation(red.flight.attitude).ToWorld({0.0, 1.0, 0.0});
        state.TeamOf(Side::Blue).units[0].flight.position = red.flight.position + right * 9275.0;
        TeamCommands commands{};
        pilot.Decide(state, Side::Red, commands);
        return commands[0].controls[1];
    };
    RedType const& rookie = Settings->redTypes[static_cast<std::size_t>(RedTypeIndex(*Settings, "rookie"))];
    Check(rookie.behaviour.attackBank > 0.0 && rookie.behaviour.attackBank < rookie.loadout.aircraft.laws.maximumBank,
        "the rookie banks less in a fight than its aircraft allows");
    Check(rollOf("rookie", false) > 0.0 && rollOf("rookie", false) < rollOf("fighter", false),
        "it rolls towards the Blue, less than a fighter does");
    Check(Near(rollOf("rookie", true), rollOf("fighter", true), 1e-12) && std::abs(rollOf("rookie", true)) > rollOf("rookie", false),
        "at a wall it turns back as tightly as a fighter");
    // Whole episodes: it attacks, stays inside the arena and inside its flight domain (checked by FlyEpisode).
    for (std::uint32_t seed = 1; seed <= 3; ++seed)
    {
        int shots = 0;
        GameState const fight = FlyEpisode("rookie", 1, seed, shots);
        Check(fight.TeamOf(Side::Red).units[0].loss != LossCause::Boundary, "a rookie never leaves the arena");
    }
}

/** @brief Whole episodes on the real flight model: every tactic keeps its aircraft in the game. */
void Episodes()
{
    int shots = 0;
    GameState const drone = FlyEpisode("drone", 1, 1, shots);
    Check(drone.outcome == Outcome::TimeLimit && LivingCount(drone.TeamOf(Side::Red)) == 1 && shots == 0,
        "a drone crosses the arena for a whole episode, turning back from the walls, without firing");
    GameState const patrol = FlyEpisode("sentinel", 3, 1, shots);
    Team const& sentinels = patrol.TeamOf(Side::Red);
    Check(patrol.outcome == Outcome::TimeLimit && LivingCount(sentinels) == 3 && shots == 0,
        "a patrol of three sentinels flies a whole episode without a loss and without firing");
    Check(sentinels.patrols[0].laps >= 1, "its leader completes its racetrack");
    for (std::size_t slot = 0; slot < sentinels.count; ++slot)
    {
        std::optional<Vec3> const place = WedgePlace(sentinels, slot, Settings->arena.patrol);
        Check(!place || ppo::shared::math3d::Distance(*place, sentinels.units[slot].flight.position) < 7000.0,
            "its wingmen stay with their leader");
    }
    // Fighters (60 deg attack bank): over six episodes they launch at a Blue that flies around without evading, and hit it.
    int fired = 0;
    int hits = 0;
    for (std::uint32_t seed = 1; seed <= 6; ++seed)
    {
        GameState const fight = FlyEpisode("fighter", 1, seed, shots);
        Unit const& blue = fight.TeamOf(Side::Blue).units[0];
        fired += shots;
        hits += blue.maximumHitPoints - blue.hitPoints;
        Check(fight.TeamOf(Side::Red).units[0].loss != LossCause::Boundary, "a fighter never leaves the arena");
    }
    Check(fired >= 2 && hits >= 1, "fighters launch at a Blue that flies around, and hit it");
    // Every other red type flies whole episodes without losing an aircraft to a wall, the
    // floor, a collision or its own team's bullets.
    for (char const* type : {"escort", "wolf", "slow_fighter"})
    {
        GameState const flown = FlyEpisode(type, 3, 2, shots);
        Team const& reds = flown.TeamOf(Side::Red);
        for (std::size_t slot = 0; slot < reds.count; ++slot)
        {
            Check(reds.units[slot].alive, std::string(type) + ": a patrol of three flies an episode without losing an aircraft");
        }
    }
}

/** @brief Strikers destroy the Blues' ground objective with a missile, without leaving the arena. */
void Strikes()
{
    int shots = 0;
    GameState const struck = FlyEpisode("striker", 2, 1, shots, true);
    Objective const& objective = struck.objectives[TeamIndex(Side::Blue)];
    Check(objective.present && objective.target.hitPoints == 0 && struck.outcome == Outcome::Defeat,
        "two strikers destroy the objective within the episode: the Blues are defeated");
    Check(shots >= 1 && LivingCount(struck.TeamOf(Side::Red)) == 2,
        "a missile on the objective destroys it, and both come out of their dives");
    // Without an objective to strike, a striker hunts like a fighter.
    ScriptedPilot pilot(Settings);
    GameState state = StateOfType(pilot, "striker", 1);
    PlaceBlueAhead(state, 400.0);
    Check(DecisionsBeforeFire(pilot, state, 50, true) > 0, "a striker without an objective launches at a Blue on its nose");
    state.objectives[TeamIndex(Side::Blue)] = {true, MakeObjective(Settings->arena.objective, state.arena, Side::Blue)};
    std::mt19937 random(3);
    pilot.Reset(state, Side::Red, random);
    Check(DecisionsBeforeFire(pilot, state, 50, true) == -1, "with an objective to strike, it leaves the Blue alone");
}

/** @brief Coordination is internal to the red team: a pincer's wingman comes from the side, a cover watches its leader. */
void PatrolCoordination()
{
    ScriptedPilot pilot(Settings);
    // Three Reds in line abreast heading south, a Blue 28 km straight ahead of the patrol's leader.
    auto const scene = [&](std::string const& type) {
        GameState state = StateOfType(pilot, type, 3);
        Team& reds = state.TeamOf(Side::Red);
        std::size_t const leader = static_cast<std::size_t>(reds.patrols[0].leader);
        Unit& blue = state.TeamOf(Side::Blue).units[0];
        Vec3 const nose = ppo::shared::math3d::Rotation(reds.units[leader].flight.attitude).Forward();
        blue.flight.position = reds.units[leader].flight.position + nose * 28000.0;
        blue.events.launched = true;
        return state;
    };
    GameState const fighters = scene("fighter");
    GameState const wolves = scene("wolf");
    TeamCommands alone{};
    pilot.Decide(fighters, Side::Red, alone);
    std::mt19937 random(3);
    pilot.Reset(wolves, Side::Red, random);
    TeamCommands pincer{};
    pilot.Decide(wolves, Side::Red, pincer);
    Team const& reds = wolves.TeamOf(Side::Red);
    std::size_t const leader = static_cast<std::size_t>(reds.patrols[0].leader);
    int sideways = 0;
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        if (slot == leader)
        {
            Check(std::abs(pincer[slot].controls[1]) < 0.3, "a pincer's leader flies straight at the target");
            continue;
        }
        // A wingman is offset from the line to the target: it rolls away from the straight course.
        sideways += std::abs(pincer[slot].controls[1] - alone[slot].controls[1]) > 0.05 ? 1 : 0;
    }
    Check(sideways == 2, "a pincer's wingmen leave the straight line to come at the target from the sides");
    // Cover: a Blue near the leader, far from the wingman, is the wingman's business.
    GameState escorted = StateOfType(pilot, "escort", 3);
    Team& escorts = escorted.TeamOf(Side::Red);
    std::size_t const lead = static_cast<std::size_t>(escorts.patrols[0].leader);
    std::size_t const wing = lead == 0 ? 1 : 0;
    ScriptedBehaviour const& behaviour = Settings->redTypes[static_cast<std::size_t>(RedTypeIndex(*Settings, "escort"))].behaviour;
    Vec3 const right = ppo::shared::math3d::Rotation(escorts.units[lead].flight.attitude).ToWorld({0.0, 1.0, 0.0});
    double const side = escorts.units[wing].flight.position.y > escorts.units[lead].flight.position.y ? -1.0 : 1.0;
    escorts.units[wing].flight.position = escorts.units[lead].flight.position + right * (-side * 2.0 * behaviour.pursuitRange);
    Unit& intruder = escorted.TeamOf(Side::Blue).units[0];
    intruder.flight.position = escorts.units[lead].flight.position + right * (side * 0.5 * behaviour.pursuitRange);
    GameState quiet = escorted;
    quiet.TeamOf(Side::Blue).units[0].alive = false;
    TeamCommands watching{};
    TeamCommands formation{};
    pilot.Decide(escorted, Side::Red, watching);
    pilot.Decide(quiet, Side::Red, formation);
    Check(watching[wing].controls != formation[wing].controls,
        "a covering wingman leaves its formation for a Blue that comes near its leader, however far it is itself");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Cloudbreak scripted pilots", [] {
        // One flight-law test per aircraft type the red types fly.
        std::set<std::string> flown;
        for (RedType const& type : Settings->redTypes)
        {
            if (flown.insert(type.loadout.aircraft.name).second)
            {
                FlightLawsOf(type);
            }
        }
        Check(!flown.empty(), "the project has red types");
        WhoFiresAndWhen();
        WhoLaunchesAndWhen();
        PursuitAndProvocation();
        StaysInside();
        PatrolCoordination();
        Episodes();
        AttackBank();
        Strikes();
    });
}
