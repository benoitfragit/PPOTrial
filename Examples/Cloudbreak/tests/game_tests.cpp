// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/game_tests.cpp
 * @brief Regressions of the game on the real JSBSim model: a stage's payload and its
 *        errors, the start of an episode, the zero action holding level flight, the same
 *        generator giving the same episode bit for bit, losses at the arena's limits, the
 *        time limit, the racetracks drawn for a patrol mission, and a patrol mission
 *        accomplished by flying the racetrack.
 *
 * Why it matters: training and evaluation assume that the game is reproducible from its seed and
 * that doing nothing is level flight.
 */
#include "game.hpp"

#include "combat_rules.hpp"

#include "check.hpp"
#include "rules.hpp"
#include "test_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();
/** @brief The same with a gun on every aircraft, for the assisted gun. */
std::shared_ptr<GameSettings const> const Armed = ArmedSettings();

StageSettings Stage(std::size_t blue, char const* mission, double seconds)
{
    return ParseStage("test", std::string("{\"blue\":") + std::to_string(blue) + ",\"mission\":\"" + mission
        + "\",\"arena_km\":70,\"max_seconds\":" + std::to_string(seconds) + "}");
}

/** @brief A payload is validated field by field; its text round-trips. */
void StagePayloads()
{
    StageSettings const stage = ParseStage("1v0-patrol", R"({"blue":1,"mission":"patrol","arena_km":70,"max_seconds":300})");
    Check(stage.blue == 1 && stage.mission == Mission::Patrol && Near(stage.arenaSide, 70000.0)
            && Near(stage.maximumSeconds, 300.0),
        "a payload is read in SI units");
    StageSettings const again = ParseStage("1v0-patrol", StagePayload(stage));
    Check(again.blue == stage.blue && again.mission == stage.mission && again.arenaSide == stage.arenaSide
            && again.maximumSeconds == stage.maximumSeconds,
        "the payload text round-trips");
    RejectsNaming([] { ParseStage("big", R"({"blue":12,"mission":"fly","arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'big': blue: 12 is outside [1, 9]", "more than 9 Blues is refused, naming the stage");
    RejectsNaming([] { ParseStage("odd", R"({"blue":1,"mission":"race","arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'odd': mission: 'race' is not one of", "an unknown mission is refused");
    RejectsNaming([] { ParseStage("typo", R"({"blue":1,"mision":"fly","arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'typo': mission: missing field", "a misspelt field is refused");
    RejectsNaming([] { ParseStage("extra", R"({"blue":1,"mission":"fly","arena_km":70,"max_seconds":60,"wind":3})"); },
        "curriculum stage 'extra': wind: unknown field", "an unknown field is refused");
    // Free flight: a lone flight without walls (the pilot's course); every mission keeps them.
    StageSettings const free = ParseStage("free", R"({"blue":1,"mission":"fly","arena_km":70,"max_seconds":60,"walls":false})");
    Check(stage.walls && !free.walls && !ParseStage("free", StagePayload(free)).walls
            && StagePayload(stage).find("walls") == std::string::npos,
        "a stage has walls unless it says \"walls\": false, and its payload round-trips");
    RejectsNaming([] { ParseStage("open", R"({"blue":1,"mission":"patrol","arena_km":70,"max_seconds":60,"walls":false})"); },
        "walls", "a patrol without walls is refused");
    RejectsNaming([] {
        ParseStage("open", R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"arena_km":70,"max_seconds":60,"walls":false})");
    }, "walls", "a fight without walls is refused");
    // Reds: their number, the types they are drawn from; a combat needs some.
    StageSettings const combat = ParseStage("2v2",
        R"({"blue":2,"red":2,"mission":"combat","opponent":"scripted","red_types":{"fighter":3,"drone":1},"arena_km":70,"max_seconds":300})");
    Check(combat.red == 2 && combat.mission == Mission::Combat && combat.redTypes.size() == 2
            && combat.redTypes[0].type == "drone" && combat.redTypes[1].weight == 3.0,
        "a combat stage reads its Reds and their types, in name order");
    StageSettings const combatAgain = ParseStage("2v2", StagePayload(combat));
    Check(combatAgain.red == 2 && combatAgain.redTypes.size() == 2 && combatAgain.redTypes[1].type == "fighter"
            && combatAgain.redTypes[1].weight == 3.0 && combatAgain.mission == Mission::Combat,
        "a combat payload written back parses to the same stage");
    Check(stage.aimAssist == 0.0, "an assisted gun has no aim assist unless asked");
    StageSettings const aimed = ParseStage("1v1",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"gun_assist":true,"aim_assist_deg":10,"arena_km":70,"max_seconds":300})");
    Check(Near(aimed.aimAssist, 10.0 * ppo::shared::math3d::DegreesToRadians)
            && Near(ParseStage("1v1", StagePayload(aimed)).aimAssist, aimed.aimAssist),
        "the aim assist is read in degrees and written back");
    StageSettings const trigger = ParseStage("trigger",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"aim_assist_deg":6,"arena_km":70,"max_seconds":300})");
    Check(!trigger.gunAssist && trigger.aimAssist > 0.0, "an aim assist without the assisted gun is accepted: the pilot pulls the trigger");
    RejectsNaming([] { ParseStage("bare", R"({"blue":1,"mission":"patrol","aim_assist_deg":10,"arena_km":70,"max_seconds":300})"); },
        "curriculum stage 'bare': aim_assist_deg: an aim assist needs at least one Red to aim at (red)",
        "an aim assist without Reds is refused");
    RejectsNaming([] { ParseStage("alone", R"({"blue":1,"mission":"combat","arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'alone': mission: a combat stage needs at least one Red", "a combat without Reds is refused");
    RejectsNaming([] { ParseStage("crowd", R"({"blue":1,"red":11,"mission":"combat","red_types":{"drone":1},"arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'crowd': red:", "more Reds than the capacity are refused");
    RejectsNaming([] { ParseStage("untyped", R"({"blue":1,"red":1,"mission":"combat","arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'untyped': red_types: missing field", "Reds without types are refused");
    RejectsNaming([] { ParseStage("weightless", R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":0},"arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'weightless': red_types: at least one red type needs a positive weight", "types without weight are refused");
    RejectsNaming([] { ParseStage("frozen", R"({"blue":1,"red":1,"mission":"combat","opponent":"robot","red_types":{"drone":1},"arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'frozen': opponent: 'robot' is not one of scripted, frozen", "an unknown opponent is refused");
    // Self-play: the Reds are a frozen policy of the learned team, in a combat it can man.
    StageSettings const selfplay = ParseStage("sp-3v3",
        R"({"blue":3,"red":3,"mission":"combat","opponent":"frozen","red_types":{"fighter":1},"arena_km":70,"max_seconds":300})");
    Check(selfplay.frozenOpponent && !combat.frozenOpponent, "a stage reads who flies its Reds; scripted pilots by default");
    Check(ParseStage("sp-3v3", StagePayload(selfplay)).frozenOpponent, "a self-play payload written back parses to the same stage");
    RejectsNaming([] { ParseStage("empty", R"({"blue":1,"mission":"patrol","opponent":"frozen","arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'empty': opponent: a frozen opponent needs a combat stage", "a frozen opponent without a combat is refused");
    RejectsNaming([] { ParseStage("broken", "{"); }, "curriculum stage 'broken': the payload is not valid JSON",
        "a payload that is not JSON is refused");
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    RejectsNaming([&] { game.Configure(ParseStage("tiny", R"({"blue":1,"mission":"fly","arena_km":6,"max_seconds":60})")); },
        "curriculum stage 'tiny'", "an arena too small for the racetracks is refused");
    RejectsNaming([&] { game.Configure(ParseStage("ghosts",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"ghost":1},"arena_km":70,"max_seconds":60})")); },
        "curriculum stage 'ghosts': red_types.ghost: no config/red_types/ghost.json in the project",
        "a red type the project does not have is refused");
    Check(game.Stage().name == "default_stage", "a refused stage leaves the game as it was");
}

/** @brief A stage with an objective and hostile zones: the game places them; a faulty layout is refused. */
void ObjectiveAndZones()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    StageSettings const stage = ParseStage("3v3-zones",
        R"({"blue":3,"red":3,"mission":"combat","red_types":{"fighter":1},"objective":true,"hostile_zones":2,"arena_km":70,"max_seconds":300})");
    Check(stage.objective && stage.hostileZones == 2, "a stage reads its objective and its hostile zones");
    StageSettings const again = ParseStage("3v3-zones", StagePayload(stage));
    Check(again.objective && again.hostileZones == 2, "written back, the payload gives the same stage");
    game.Configure(stage);
    std::mt19937 random(5);
    game.Reset(random);
    GameState const& state = game.State();
    Check(state.objectives[TeamIndex(Side::Blue)].present && !state.objectives[TeamIndex(Side::Red)].present,
        "against scripted Reds only the Blues have an objective");
    Check(state.zoneCount == 2 && state.zones[0].hostileTo == Side::Blue && state.zones[1].hostileTo == Side::Blue
            && Near(state.zones[0].radius, Settings->arena.hostileZones.radius),
        "the stage's zones are there, hostile to the Blues");
    game.Configure(ParseStage("1v0", R"({"blue":1,"mission":"patrol","arena_km":70,"max_seconds":300})"));
    game.Reset(random);
    Check(game.State().zoneCount == 0 && !game.State().objectives[TeamIndex(Side::Blue)].present,
        "a stage without them has neither objective nor zone");
    RejectsNaming([] { ParseStage("many", R"({"blue":1,"mission":"fly","hostile_zones":5,"arena_km":70,"max_seconds":60})"); },
        "curriculum stage 'many': hostile_zones: 5 is outside [0, 4]", "more zones than a stage can place are refused");
    // Every arena size of the curriculum holds the four zones without covering what a camp needs.
    for (double const side : {70000.0, 80000.0, 90000.0})
    {
        RequireLayoutFits(Settings->arena, MakeArena(Settings->arena, side), MaximumZonePlaces, "test");
    }
}

/**
 * @brief A self-play stage: against the frozen opponent the game is the same for both camps,
 *        by the half turn; against its scripted Reds it is the scripted stage.
 */
void SelfplayEpisode()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(ParseStage("sp-4v4",
        R"({"blue":4,"red":4,"mission":"combat","opponent":"frozen","red_types":{"fighter":1},"objective":true,"hostile_zones":4,"arena_km":70,"max_seconds":600})"));
    std::mt19937 random(8);
    game.Reset(random, true);
    GameState const frozen = game.State();
    Check(frozen.frozenOpponent, "the state tells that the frozen opponent flies the Reds");
    Objective const& mine = frozen.objectives[TeamIndex(Side::Blue)];
    Objective const& theirs = frozen.objectives[TeamIndex(Side::Red)];
    Check(mine.present && theirs.present && theirs.target.hitPoints == mine.target.hitPoints
            && Near(theirs.target.position.x, -mine.target.position.x) && Near(theirs.target.position.y, -mine.target.position.y),
        "each camp defends an objective, one the half turn of the other");
    Check(frozen.zoneCount == 2 * 4, "each zone has its mirror");
    for (std::size_t zone = 0; zone < frozen.zoneCount; zone += 2)
    {
        ppo::shared::world3d::CylinderZone const mirror = ppo::shared::world3d::MirroredZone(frozen.zones[zone]);
        Check(frozen.zones[zone].hostileTo == Side::Blue && frozen.zones[zone + 1].hostileTo == Side::Red
                && Near(frozen.zones[zone + 1].north, mirror.north) && Near(frozen.zones[zone + 1].east, mirror.east)
                && Near(frozen.zones[zone + 1].radius, mirror.radius),
            "a zone hostile to the Blues has its half turn, hostile to the Reds");
    }
    Team const& blues = frozen.TeamOf(Side::Blue);
    Team const& reds = frozen.TeamOf(Side::Red);
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Check(reds.units[slot].redType == -1 && reds.units[slot].maximumHitPoints == blues.units[slot].maximumHitPoints
                && reds.units[slot].gun.rounds == blues.units[slot].gun.rounds,
            "the frozen opponent flies the aircraft and the gun of the learned team");
        Check(reds.units[slot].patrol == blues.units[slot].patrol,
            "the Reds form the same patrols as the Blues");
    }
    // The same stage against its scripted Reds: the rules of the scripted stages.
    game.Reset(random, false);
    GameState const& scripted = game.State();
    Check(!scripted.frozenOpponent && scripted.zoneCount == 4 && !scripted.objectives[TeamIndex(Side::Red)].present
            && scripted.objectives[TeamIndex(Side::Blue)].present
            && scripted.TeamOf(Side::Red).units[0].redType == RedTypeIndex(*Settings, "fighter"),
        "against its scripted Reds a self-play stage has the Blues' objective, the Blues' zones and typed Reds");
}

/** @brief A combat episode: the Reds start in their half, mirrored, typed and armed; guns (of the engine's tests) fire through the game. */
void CombatEpisode()
{
    Game game(Armed, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(ParseStage("3v4",
        R"({"blue":3,"red":4,"mission":"combat","red_types":{"drone":1,"fighter":0},"arena_km":70,"max_seconds":300})"));
    std::mt19937 random(21);
    game.Reset(random);
    GameState const start = game.State();
    Team const& blues = start.TeamOf(Side::Blue);
    Team const& reds = start.TeamOf(Side::Red);
    Check(blues.count == 3 && reds.count == 4 && start.mission == Mission::Combat, "both teams of the stage are there");
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Unit const& red = reds.units[slot];
        Check(red.alive && red.redType == RedTypeIndex(*Armed, "drone"), "a type without weight is never drawn");
        Check(red.flight.position.x > 0.0 && std::cos(red.flight.attitude.heading) < 0.0,
            "a Red starts in the northern half, heading south: the Blues' start turned by half a turn");
        Check(red.gun.rounds == Armed->redTypes[static_cast<std::size_t>(red.redType)].loadout.weapon.gun.rounds
                && red.hitPoints == red.maximumHitPoints && red.hitPoints > 0,
            "a Red starts with a full gun and all its hit points");
    }
    for (std::size_t slot = 0; slot < blues.count; ++slot)
    {
        Check(blues.units[slot].redType == -1 && blues.units[slot].flight.position.x < 0.0
                && blues.units[slot].gun.rounds == Armed->blue.weapon.gun.rounds,
            "a Blue has the learned team's loadout and starts in the southern half");
    }
    Check(reds.patrols[0].present && reds.patrols[1].present && !reds.patrols[2].present && reds.patrols[0].leader >= 0,
        "the Reds form their patrols like the Blues");
    // Blues that ask for a shot at every step: the gun fires every other step, bullets fly.
    TeamCommands firing{};
    firing[0].fire = true;
    int shots = 0;
    for (int step = 0; step < 10; ++step)
    {
        game.Step(firing, TeamCommands{});
        shots += game.State().TeamOf(Side::Blue).units[0].events.fired ? 1 : 0;
    }
    Check(shots == 5 && BulletsInFlight(game.State()) == 5, "a second of requests is five shots, still in flight");
    Check(!game.State().TeamOf(Side::Blue).units[1].events.fired
            && game.State().TeamOf(Side::Blue).units[1].gun.rounds == Armed->blue.weapon.gun.rounds,
        "an aircraft that does not ask does not fire");
    // The same seed and the same commands give the same episode, bullets included.
    Game again(Armed, CLOUDBREAK_JSBSIM_DATA_ROOT);
    again.Configure(game.Stage());
    std::mt19937 sameRandom(21);
    again.Reset(sameRandom);
    for (int step = 0; step < 10; ++step)
    {
        again.Step(firing, TeamCommands{});
    }
    Check(again.State().TeamOf(Side::Red).units[3].flight.position.x == game.State().TeamOf(Side::Red).units[3].flight.position.x
            && again.State().tracers[4].bullet.position.z == game.State().tracers[4].bullet.position.z,
        "same seed, same commands: the same episode bit for bit, both teams and bullets");
    // The project's game: missiles and no gun on both sides.
    Game unarmed(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    unarmed.Configure(game.Stage());
    std::mt19937 unarmedRandom(21);
    unarmed.Reset(unarmedRandom);
    for (Side const side : {Side::Blue, Side::Red})
    {
        Team const& team = unarmed.State().TeamOf(side);
        for (std::size_t slot = 0; slot < team.count; ++slot)
        {
            Unit const& unit = team.units[slot];
            Check(unit.missiles == LoadoutOf(*Settings, unit).missile.rounds && unit.missiles > 0 && unit.gun.rounds == 0,
                "in the project's game every aircraft starts with its missiles and no gun");
        }
    }
    unarmed.Step(firing, TeamCommands{});
    Check(!unarmed.State().TeamOf(Side::Blue).units[0].events.fired && BulletsInFlight(unarmed.State()) == 0,
        "a request to fire does nothing without a gun");
}

/** @brief "start": "around": each Red starts near a Blue, in an engagement case drawn at every episode. */
void StartAround()
{
    StageSettings const stage = ParseStage("1v1-free",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"start":"around","arena_km":70,"max_seconds":300})");
    Check(stage.startAround && ParseStage("1v1-free", StagePayload(stage)).startAround, "the payload asks for it, and it is written back");
    RejectsNaming([] { ParseStage("alone", R"({"blue":1,"mission":"patrol","start":"around","arena_km":70,"max_seconds":300})"); },
        "curriculum stage 'alone': start: \"around\" places scripted Reds: it needs red > 0 and a scripted opponent",
        "without Reds it is refused");
    RejectsNaming([] { ParseStage("odd", R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"start":"behind","arena_km":70,"max_seconds":300})"); },
        "curriculum stage 'odd': start: 'behind' is not one of merge, around", "an unknown layout is refused");
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(stage);
    std::mt19937 random(5);
    int headOn = 0;
    int chasing = 0;
    int chased = 0;
    int crossing = 0;
    int above = 0;
    int below = 0;
    bool inside = true;
    ppo::shared::obsnorm::Domain const around = Settings->arena.start.aroundDistance;
    for (int episode = 0; episode < 200; ++episode)
    {
        game.Reset(random);
        Unit const& blue = game.State().TeamOf(Side::Blue).units[0];
        Unit const& red = game.State().TeamOf(Side::Red).units[0];
        ppo::shared::math3d::Vec3 const offset = red.flight.position - blue.flight.position;
        double const ground = std::hypot(offset.x, offset.y);
        // A start moved in by a wall sits on the margin, and may be nearer than drawn.
        GameState const& drawnState = game.State();
        bool const movedIn = std::abs(red.flight.position.x) >= drawnState.arena.halfNorth - 801.0
            || std::abs(red.flight.position.y) >= drawnState.arena.halfEast - 801.0;
        inside = inside && (movedIn || ground > around.minimum - 1.0) && ground < around.maximum + 350.0
            && std::abs(offset.z) <= 3000.0 + 1e-6;
        above += offset.z > 1200.0 ? 1 : 0;
        below += offset.z < -1200.0 ? 1 : 0;
        // Bearing of the Red off the Blue's nose, and the Red's heading off the Blue's, in [-pi, pi].
        auto const wrap = [](double angle) { return std::remainder(angle, 2.0 * ppo::shared::math3d::Pi); };
        double const bearing = std::abs(wrap(std::atan2(offset.y, offset.x) - blue.flight.attitude.heading));
        double const heading = std::abs(wrap(red.flight.attitude.heading - blue.flight.attitude.heading));
        double const quarter = 0.25 * ppo::shared::math3d::Pi;
        headOn += bearing < quarter && heading > 3.0 * quarter ? 1 : 0;
        chasing += bearing < quarter && heading < quarter ? 1 : 0;
        crossing += bearing < quarter && heading > quarter && heading < 3.0 * quarter ? 1 : 0;
        chased += bearing > 3.0 * quarter && heading < quarter ? 1 : 0;
    }
    Check(inside, "the Red starts at around_distance_m from the Blue (closer only when a wall moves it in), at most 3 km above or below");
    // Thirteen cases drawn alike: about 15 episodes each out of 200.
    Check(headOn > 5 && chasing > 5 && chased > 5 && crossing > 10 && above > 5 && below > 5,
        "head-on, ahead, crossing, behind the Blue, above and below are all drawn");
}

/** @brief A stage with an assisted gun: the payload, and a gun that no longer obeys the pilot's request. */
void AssistedGun()
{
    StageSettings const stage = ParseStage("1v1",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"gun_assist":true,"arena_km":70,"max_seconds":300})");
    Check(stage.gunAssist, "the payload switches the assisted gun on");
    Check(ParseStage("1v1", StagePayload(stage)).gunAssist, "and it is written back");
    Check(!ParseStage("1v1", R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"arena_km":70,"max_seconds":300})").gunAssist,
        "a stage that does not ask has no assisted gun");
    RejectsNaming([] { ParseStage("alone", R"({"blue":1,"mission":"patrol","gun_assist":true,"arena_km":70,"max_seconds":300})"); },
        "curriculum stage 'alone': gun_assist: an assisted gun needs at least one Red to fire at (red)",
        "an assisted gun without Reds is refused");
    // At the start the Red is kilometres away: no firing solution, so the gun stays silent
    // whatever the pilot asks, and full.
    Game game(Armed, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(stage);
    std::mt19937 random(21);
    game.Reset(random);
    TeamCommands firing{};
    firing[0].fire = true;
    int shots = 0;
    for (int step = 0; step < 10; ++step)
    {
        game.Step(firing, TeamCommands{});
        shots += game.State().TeamOf(Side::Blue).units[0].events.fired ? 1 : 0;
    }
    Check(shots == 0 && game.State().TeamOf(Side::Blue).units[0].gun.rounds == Armed->blue.weapon.gun.rounds,
        "an assisted gun does not read the pilot's request: without a firing solution it stays silent");
    Check(game.State().assistedGuns && !FireAvailable(game.State(), Side::Blue, 0),
        "the episode of such a stage tells its pilots that firing is not theirs to decide");
    game.Configure(ParseStage("1v1", R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"arena_km":70,"max_seconds":300})"));
    game.Reset(random);
    Check(!game.State().assistedGuns && FireAvailable(game.State(), Side::Blue, 0),
        "and the episode of a stage without assistance gives the trigger back");
    // With a wide aim assist and no request at all, the gun fires by itself once the Red that
    // flies towards the Blue comes in reach: the shot is marked as the gun's, the gun stays full.
    StageSettings const wideStage = ParseStage("1v1",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"gun_assist":true,"aim_assist_deg":45,"arena_km":70,"max_seconds":300})");
    // Seed 620: flying straight, the Blue meets the Red within the reach of its gun (3 seeds of
    // the first 2080 at 70 km with starts at 330 m/s, in level flight at their altitude).
    Game wide(Armed, CLOUDBREAK_JSBSIM_DATA_ROOT);
    wide.Configure(wideStage);
    std::mt19937 wideRandom(620);
    wide.Reset(wideRandom);
    bool assistedShot = false;
    for (int step = 0; step < 1500 && !assistedShot && wide.State().outcome == Outcome::Running; ++step)
    {
        wide.Step(TeamCommands{}, TeamCommands{});
        UnitStepEvents const& events = wide.State().TeamOf(Side::Blue).units[0].events;
        Check(!events.assistedShot || events.fired, "an assisted shot is a shot");
        Check(!wide.State().TeamOf(Side::Red).units[0].events.assistedShot, "a scripted Red has no assisted gun");
        assistedShot = events.assistedShot;
    }
    Check(assistedShot && wide.State().TeamOf(Side::Blue).units[0].gun.rounds == Armed->blue.weapon.gun.rounds,
        "an assisted gun fires without any request once an enemy is in reach inside its cone, and stays full");
    // An aim assist without the assisted gun: the pilot pulls the trigger, the gun leads.
    StageSettings const triggerStage = ParseStage("trigger",
        R"({"blue":1,"red":1,"mission":"combat","red_types":{"drone":1},"aim_assist_deg":45,"arena_km":70,"max_seconds":300})");
    Game trigger(Armed, CLOUDBREAK_JSBSIM_DATA_ROOT);
    trigger.Configure(triggerStage);
    std::mt19937 triggerRandom(620);
    trigger.Reset(triggerRandom);
    Check(!trigger.State().assistedGuns && FireAvailable(trigger.State(), Side::Blue, 0), "the trigger is the pilot's");
    int requested = 0;
    int hits = 0;
    bool silent = true;
    for (int step = 0; step < 1500 && trigger.State().outcome == Outcome::Running; ++step)
    {
        // Fire only when the nose itself is off the target but the cone holds it.
        ppo::shared::math3d::Vec3 line{};
        bool const ask = !HasFiringSolution(trigger.State(), Side::Blue, 0, *Armed)
            && AssistedFiringLine(trigger.State(), Side::Blue, 0, *Armed, triggerStage.aimAssist, line);
        TeamCommands commands{};
        commands[0].fire = ask;
        requested += ask ? 1 : 0;
        trigger.Step(commands, TeamCommands{});
        UnitStepEvents const& events = trigger.State().TeamOf(Side::Blue).units[0].events;
        silent = silent && (ask || !events.fired);
        Check(!events.assistedShot, "a shot the pilot asked for is the pilot's");
        hits += events.hitsDealt;
    }
    Check(silent, "without a request the gun stays silent");
    Check(requested > 0 && hits > 0, "shots asked for with the enemy off the nose but inside the cone are led onto it");
    Check(trigger.State().TeamOf(Side::Blue).units[0].gun.rounds < Armed->blue.weapon.gun.rounds,
        "and they spend rounds");
}

/** @brief An episode starts in the blue start box, separated, in level flight, patrols formed. */
void EpisodeStart()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Stage(MaximumBlues, "patrol", 300.0));
    std::mt19937 random(7);
    game.Reset(random);
    GameState const& state = game.State();
    Team const& blue = state.TeamOf(Side::Blue);
    StartSettings const& start = Settings->arena.start;
    Check(blue.count == MaximumBlues && LivingCount(blue) == MaximumBlues, "nine Blues start alive");
    Check(state.outcome == Outcome::Running && Near(state.seconds, 0.0) && Near(state.limitSeconds, 300.0),
        "the episode starts running, with its time limit");
    for (std::size_t slot = 0; slot < blue.count; ++slot)
    {
        Unit const& unit = blue.units[slot];
        Vec3 const position = unit.flight.position;
        Check(position.x >= start.northFraction.minimum * state.arena.halfNorth - 1.0
                && position.x <= start.northFraction.maximum * state.arena.halfNorth + 1.0
                && unit.flight.altitude >= start.altitude.minimum - 1.0 && unit.flight.altitude <= start.altitude.maximum + 1.0,
            "a Blue starts in its start box");
        Check(std::abs(unit.flight.attitude.heading) <= start.headingSpread + 1e-6, "a Blue starts heading about north");
        Check(Near(unit.flight.airspeed, Settings->blue.aircraft.trim.airspeed, 0.1), "a Blue starts at its trim speed");
        Check(unit.hitPoints == Settings->blue.aircraft.hitPoints, "a Blue starts with all its hit points");
        for (std::size_t other = 0; other < slot; ++other)
        {
            Check(ppo::shared::math3d::Distance(position, blue.units[other].flight.position)
                    >= start.minimumSeparation,
                "starts keep the minimum separation");
        }
    }
    Check(blue.patrols[0].present && !blue.patrols[1].present, "nine Blues form one patrol");
    Check(state.TeamOf(Side::Red).count == 0, "there is no Red");
}

/**
 * @brief A patrol mission draws its racetracks: each patrol on its own placement of the
 *        settings, turned any way, with a leg and a turn radius in their ranges, inside the
 *        arena with its corridor and as much again. Another mission keeps the configured ones.
 */
void RacetracksDrawn()
{
    PatrolSettings const& patrol = Settings->arena.patrol;
    // The placements of the settings are at different heights: the height tells which one a patrol flies.
    auto const placementOf = [&](Racetrack const& track) {
        for (std::size_t index = 0; index < MaximumPatrols; ++index)
        {
            if (Near(track.center.z, patrol.tracks[index].altitude))
            {
                return static_cast<int>(index);
            }
        }
        return -1;
    };
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Stage(4, "patrol", 300.0));
    std::mt19937 random(11);
    constexpr int Episodes = 200;
    constexpr double QuarterTurn = 0.5 * ppo::shared::math3d::Pi;
    std::array<int, MaximumPatrols> onPlacement{};
    std::array<int, 4> inQuarter{};
    double shortestLeg = patrol.drawnStraight.maximum;
    double longestLeg = patrol.drawnStraight.minimum;
    double tightestTurn = patrol.drawnTurnRadius.maximum;
    double widestTurn = patrol.drawnTurnRadius.minimum;
    for (int episode = 0; episode < Episodes; ++episode)
    {
        game.Reset(random);
        GameState const& state = game.State();
        Team const& blue = state.TeamOf(Side::Blue);
        // Four Blues fly one patrol, on one placement of the settings.
        int const first = placementOf(blue.patrols[0].track);
        Check(first >= 0 && blue.patrols[0].present && !blue.patrols[1].present, "four Blues fly one patrol on a placement of the settings");
        ++onPlacement[static_cast<std::size_t>(first)];
        for (std::size_t index = 0; index < 1; ++index)
        {
            Racetrack const& track = blue.patrols[index].track;
            Check(track.straight >= patrol.drawnStraight.minimum && track.straight <= patrol.drawnStraight.maximum
                    && track.turnRadius >= patrol.drawnTurnRadius.minimum
                    && track.turnRadius <= patrol.drawnTurnRadius.maximum,
                "legs and turns are drawn in their ranges");
            TrackReach const reach = ReachOf(track);
            double const margin = 2.0 * patrol.lap.corridorHalfWidth;
            Check(std::abs(track.center.x) + reach.north + margin <= state.arena.halfNorth + 1e-6
                    && std::abs(track.center.y) + reach.east + margin <= state.arena.halfEast + 1e-6,
                "a drawn racetrack stays in the arena with its corridor and as much again");
            shortestLeg = std::min(shortestLeg, track.straight);
            longestLeg = std::max(longestLeg, track.straight);
            tightestTurn = std::min(tightestTurn, track.turnRadius);
            widestTurn = std::max(widestTurn, track.turnRadius);
        }
        double const heading = blue.patrols[0].track.heading + ppo::shared::math3d::Pi;
        ++inQuarter[std::min<std::size_t>(static_cast<std::size_t>(heading / QuarterTurn), 3)];
    }
    for (int const count : onPlacement)
    {
        Check(count > Episodes / 10, "over the episodes, the first patrol flies on every placement");
    }
    for (int const count : inQuarter)
    {
        Check(count > Episodes / 10, "headings are drawn over the whole turn");
    }
    double const legSpan = patrol.drawnStraight.maximum - patrol.drawnStraight.minimum;
    double const turnSpan = patrol.drawnTurnRadius.maximum - patrol.drawnTurnRadius.minimum;
    Check(shortestLeg < patrol.drawnStraight.minimum + 0.1 * legSpan && longestLeg > patrol.drawnStraight.maximum - 0.1 * legSpan
            && tightestTurn < patrol.drawnTurnRadius.minimum + 0.1 * turnSpan
            && widestTurn > patrol.drawnTurnRadius.maximum - 0.1 * turnSpan,
        "legs and turns cover their ranges");
    game.Configure(Stage(4, "fly", 60.0));
    game.Reset(random);
    GameState const& flying = game.State();
    // One blue patrol: it flies racetrack 0.
    for (std::size_t index = 0; index < 1; ++index)
    {
        Racetrack const& track = flying.TeamOf(Side::Blue).patrols[index].track;
        Racetrack const configured = MakeRacetrack(patrol, flying.arena, Side::Blue, index);
        Check(Near(track.center.x, configured.center.x) && Near(track.center.y, configured.center.y)
                && Near(track.center.z, configured.center.z) && Near(track.heading, configured.heading)
                && Near(track.straight, patrol.straight) && Near(track.turnRadius, patrol.turnRadius),
            "outside a patrol mission, patrol p flies racetrack p as configured");
    }
}

/** @brief The zero action holds the trimmed level flight; a full action is a full deflection. */
void ZeroActionHoldsFlight()
{
    AircraftType const& type = Settings->blue.aircraft;
    ControlSettings const& control = Settings->arena.control;
    constexpr double Altitude = 3000.0;
    ppo::shared::aircraft3d::LevelFlightTrim const trim = type.trim.At(Altitude);
    ppo::shared::aircraft3d::FlightControls const zero = ControlsOfAction({}, type, control, Altitude);
    Check(Near(zero.pitch, trim.pitchControl) && Near(zero.throttle, trim.throttle) && Near(zero.roll, trim.rollControl),
        "the zero action is the trim of the altitude");
    ppo::shared::aircraft3d::LevelFlightTrim const high = type.trim.At(7000.0);
    Check(Near(ControlsOfAction({}, type, control, 7000.0).pitch, high.pitchControl) && high.pitchControl > trim.pitchControl + 0.01,
        "higher up, the zero action is another trim: thinner air asks for more pitch control");
    Check(Near(type.trim.At(-50.0).throttle, type.trim.points.front().trim.throttle)
            && Near(type.trim.At(19000.0).throttle, type.trim.points.back().trim.throttle),
        "outside the table the trim is the nearest point's");
    ppo::shared::aircraft3d::FlightControls const full = ControlsOfAction({1.0, 1.0, 1.0, 1.0}, type, control, Altitude);
    Check(Near(full.throttle, type.model.throttleLimit) && Near(full.roll, std::min(1.0, 1.0 + trim.rollControl))
            && Near(full.yaw, control.yawAuthority),
        "full power reaches the throttle limit, full yaw its authority");
    Check(Near(ControlsOfAction({0.0, 0.0, 0.0, -1.0}, type, control, Altitude).throttle, 0.0), "power -1 is idle");
    Check(Near(ControlsOfAction({9.0, -9.0, 0.0, 0.0}, type, control, Altitude).roll, std::max(-1.0, -1.0 + trim.rollControl)),
        "actions are clamped to [-1, 1]");
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Stage(1, "fly", 60.0));
    std::mt19937 random(3);
    game.Reset(random);
    double const altitude = game.State().TeamOf(Side::Blue).units[0].flight.altitude;
    for (int step = 0; step < 200; ++step)
    {
        game.Step(TeamCommands{}, TeamCommands{});
    }
    Unit const& unit = game.State().TeamOf(Side::Blue).units[0];
    Check(unit.alive && game.State().outcome == Outcome::Running, "twenty seconds of zero actions keep the Blue flying");
    // The altitude, not the height in the world plane, which falls by d^2 / 2R away from the
    // arena's centre. At the 330 m/s trim the zero action may drift about 2 m/s (44 m here):
    // twice the tolerance of the 200 m/s trim, as in the trim test of the settings.
    Check(Near(unit.flight.altitude, altitude, 60.0) && Near(unit.flight.airspeed, type.trim.airspeed, 2.0)
            && std::abs(unit.flight.attitude.roll) < 0.1,
        "the zero action holds the altitude within 60 m, the speed and the wings level for twenty seconds");
    Check(Near(game.State().seconds, 20.0, 1e-9), "two hundred decisions are twenty seconds");
}

/** @brief Plays `steps` decisions of varying commands and returns the final state. */
GameState Play(Game& game, std::uint32_t seed, int steps)
{
    std::mt19937 random(seed);
    game.Reset(random);
    for (int step = 0; step < steps; ++step)
    {
        TeamCommands commands{};
        for (std::size_t slot = 0; slot < TeamCapacity; ++slot)
        {
            double const phase = 0.05 * step + static_cast<double>(slot);
            commands[slot].controls = {0.2 * std::sin(phase), 0.3 * std::cos(1.3 * phase), 0.1 * std::sin(0.7 * phase),
                0.5 * std::cos(0.4 * phase)};
        }
        game.Step(commands, TeamCommands{});
    }
    return game.State();
}

bool SameUnits(GameState const& first, GameState const& second)
{
    Team const& a = first.TeamOf(Side::Blue);
    Team const& b = second.TeamOf(Side::Blue);
    bool same = a.count == b.count && first.seconds == second.seconds && first.outcome == second.outcome;
    for (std::size_t slot = 0; slot < a.count; ++slot)
    {
        same = same && a.units[slot].alive == b.units[slot].alive
            && a.units[slot].flight.position.x == b.units[slot].flight.position.x
            && a.units[slot].flight.position.y == b.units[slot].flight.position.y
            && a.units[slot].flight.position.z == b.units[slot].flight.position.z
            && a.units[slot].flight.attitude.roll == b.units[slot].flight.attitude.roll
            && a.units[slot].flight.airspeed == b.units[slot].flight.airspeed
            && a.units[slot].role == b.units[slot].role;
    }
    return same;
}

/** @brief The same seed and commands give the same episode, bit for bit; another seed another one. */
void SameSeedSameEpisode()
{
    Game first(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    first.Configure(Stage(4, "patrol", 300.0));
    Game second(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    second.Configure(Stage(4, "patrol", 300.0));
    GameState const reference = Play(first, 11, 150);
    Check(SameUnits(reference, Play(second, 11, 150)), "two games play the same seed identically");
    Play(first, 99, 40);
    Check(SameUnits(reference, Play(first, 11, 150)), "a game replays a seed identically after another episode");
    Check(!SameUnits(reference, Play(second, 12, 150)), "another seed gives another episode");
}

/** @brief Diving through the floor loses the aircraft: a defeat for a lone Blue. */
void FloorEndsTheFlight()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Stage(1, "fly", 60.0));
    std::mt19937 random(5);
    game.Reset(random);
    TeamCommands dive{};
    // A steady push: the jet's flight controls turn a full push at full power into an outside loop.
    dive[0].controls = {-0.3, 0.0, 0.0, 0.0};
    int steps = 0;
    while (game.State().outcome == Outcome::Running && steps < 600)
    {
        game.Step(dive, TeamCommands{});
        ++steps;
    }
    Unit const& unit = game.State().TeamOf(Side::Blue).units[0];
    Check(!unit.alive && unit.loss == LossCause::Boundary, "a steady push dives through a limit of the arena");
    Check(unit.events.lost, "the loss is an event of the step it happens in");
    Check(game.State().outcome == Outcome::Defeat, "a lone Blue lost is a defeat");
    Check(game.State().seconds < 60.0, "the dive ends before the time limit");
}

/** @brief Without a mission the episode ends at the time limit, a draw. */
void TimeLimit()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Stage(1, "fly", 5.0));
    std::mt19937 random(1);
    game.Reset(random);
    for (int step = 0; step < 49; ++step)
    {
        game.Step(TeamCommands{}, TeamCommands{});
    }
    Check(game.State().outcome == Outcome::Running, "4.9 s: still running");
    game.Step(TeamCommands{}, TeamCommands{});
    Check(game.State().outcome == Outcome::TimeLimit, "5 s: the time limit");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakGameTests", [] {
        StagePayloads();
        AssistedGun();
        StartAround();
        CombatEpisode();
        ObjectiveAndZones();
        SelfplayEpisode();
        EpisodeStart();
        RacetracksDrawn();
        ZeroActionHoldsFlight();
        SameSeedSameEpisode();
        FloorEndsTheFlight();
        TimeLimit();
    });
}
