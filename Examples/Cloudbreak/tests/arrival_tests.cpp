// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/arrival_tests.cpp
 * @brief Regressions of the delayed arrival of the Reds and of the spread starts: payloads
 *        and their errors, the slot states (pending, active, lost), no victory while a Red is
 *        pending, nothing of a pending Red in the observation, arrivals at the start, delayed,
 *        simultaneous and successive, the share of delayed episodes, the same seed giving the
 *        same arrivals, the layout turned with its objective and zones, the three vertical
 *        families and the drawn Blue of the around starts, the capacity (9 Blues, 10 Reds), and
 *        the old payloads keeping their episodes.
 *
 * Why it matters: delayed Reds change what a victory is and what a Blue can see; an error there
 * would let a team win early or observe an aircraft that is not there yet, and changed draws for old
 * payloads would break the comparison between runs.
 */
#include "game.hpp"

#include "check.hpp"
#include "observation.hpp"
#include "rules.hpp"
#include "test_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace ppo::examples::cloudbreak;
using namespace ppo::examples::cloudbreak::tests;
using ppo::shared::math3d::Pi;
using ppo::shared::testing::Check;
using ppo::shared::testing::Near;
using ppo::shared::testing::RejectsNaming;

std::shared_ptr<GameSettings const> const Settings = RepositorySettings();

/** @brief A scripted combat payload of `blue` Blues and `red` fighters, with `extra` fields. */
StageSettings Combat(std::size_t blue, std::size_t red, std::string const& extra, double seconds = 300.0)
{
    return ParseStage("test", "{\"blue\":" + std::to_string(blue) + ",\"red\":" + std::to_string(red)
        + R"(,"mission":"combat","opponent":"scripted","red_types":{"fighter":1},"arena_km":70,"max_seconds":)"
        + std::to_string(seconds) + extra + "}");
}

/** @brief Plays `steps` decision steps without commands. */
void Fly(Game& game, int steps)
{
    for (int step = 0; step < steps && game.State().outcome == Outcome::Running; ++step)
    {
        game.Step(TeamCommands{}, TeamCommands{});
    }
}

/** @brief The new keys are validated, written back, and refused where they make no sense. */
void Payloads()
{
    StageSettings const stage = Combat(2, 2,
        R"(,"red_arrival":{"delayed_share":0.5,"window_s":[10,60]},"red_start":{"merge":1,"around":2},"rotate_layout":true)");
    Check(Near(stage.redArrival.delayedShare, 0.5) && Near(stage.redArrival.earliestSeconds, 10.0)
            && Near(stage.redArrival.latestSeconds, 60.0),
        "red_arrival is read: share and window");
    Check(stage.redStartMixed && Near(stage.redStart.merge, 1.0) && Near(stage.redStart.around, 2.0) && !stage.startAround,
        "red_start is read: the weights of the two starts");
    Check(stage.rotateLayout, "rotate_layout is read");
    StageSettings const again = ParseStage("test", StagePayload(stage));
    Check(again.redStartMixed && again.redStart.around == stage.redStart.around && again.rotateLayout
            && again.redArrival.delayedShare == stage.redArrival.delayedShare
            && again.redArrival.latestSeconds == stage.redArrival.latestSeconds,
        "the new keys round-trip");
    StageSettings const old = Combat(2, 2, R"(,"start":"around")");
    Check(!old.redStartMixed && !old.rotateLayout && old.redArrival.delayedShare == 0.0
            && StagePayload(old).find("red_arrival") == std::string::npos,
        "an old payload has none of the new options, and its text does not grow");
    RejectsNaming([] { ParseStage("p", R"({"blue":2,"mission":"patrol","red_arrival":{"delayed_share":0.5,"window_s":[10,60]},"arena_km":70,"max_seconds":300})"); },
        "curriculum stage 'p': red_arrival: places scripted Reds", "a patrol has no Red to delay");
    RejectsNaming([] { Combat(2, 2, R"(,"red_arrival":{"delayed_share":1.5,"window_s":[10,60]})"); },
        "red_arrival.delayed_share: 1.5 is outside", "a share above 1 is refused");
    RejectsNaming([] { Combat(2, 2, R"(,"red_arrival":{"delayed_share":0.5,"window_s":[60,10]})"); },
        "red_arrival.window_s: the low bound 60 is above the high bound 10", "a reversed window is refused");
    RejectsNaming([] { Combat(2, 2, R"(,"red_arrival":{"delayed_share":0.5,"window_s":[10,60]})", 50.0); },
        "red_arrival: the window must close before max_seconds", "a Red arriving after the time limit is refused");
    RejectsNaming([] { Combat(2, 2, R"(,"red_arrival":{"delayed_share":0.5,"window_s":[10,60],"late":1})"); },
        "red_arrival.late: unknown field", "an unknown key of red_arrival is refused");
    RejectsNaming([] { Combat(2, 2, R"(,"red_start":{"merge":0,"around":0})"); },
        "red_start: at least one of merge, around needs a positive weight", "two null weights are refused");
    RejectsNaming([] { Combat(2, 2, R"(,"start":"around","red_start":{"merge":1})"); },
        "red_start: draws the start of each Red: it replaces \"start\"", "start and red_start together are refused");
    RejectsNaming([] { Combat(2, 2, R"(,"red_start":{"merge":1,"behind":1})"); },
        "red_start.behind: unknown field", "an unknown start is refused");
    RejectsNaming([] { ParseStage("sp", R"({"blue":2,"red":2,"mission":"combat","opponent":"frozen","red_types":{"fighter":1},"red_arrival":{"delayed_share":0.5,"window_s":[10,60]},"arena_km":70,"max_seconds":300})"); },
        "curriculum stage 'sp': red_arrival: places scripted Reds", "a frozen opponent is not delayed");
}

/** @brief Victory needs no Red alive and none pending; the counts tell the slot states apart. */
void SlotStates()
{
    GameState state = CombatState(*Settings, 2, 2);
    Team& reds = state.TeamOf(Side::Red);
    // Slot 1 pending: neither present nor alive, not lost.
    reds.units[1] = Unit{};
    reds.units[1].pending = true;
    reds.units[1].arrivalSeconds = 30.0;
    LoseUnit(reds, 0, LossCause::Shot);
    state.seconds = 20.0;
    DecideOutcome(state, Settings->arena.patrol);
    Check(LivingCount(reds) == 0 && PendingCount(reds) == 1 && LostCount(reds) == 1, "one lost, one pending, none alive");
    Check(state.outcome == Outcome::Running, "a Red still pending: no victory");
    // Its patrol leader was lost: the newcomer leads.
    PromoteLeaders(reds);
    Check(reds.patrols[0].leader < 0, "the patrol has no living aircraft, hence no leader");
    reds.units[1] = FlyingUnit({3000.0, 0.0, 1500.0}, Pi);
    reds.units[1].patrol = 0;
    reds.units[1].present = false;
    reds.units[1].alive = false;
    reds.units[1].pending = true;
    AdmitArrival(reds, 1);
    Check(reds.units[1].present && reds.units[1].alive && !reds.units[1].pending && reds.patrols[0].leader == 1,
        "an arrival is present and alive, and leads its leaderless patrol");
    DecideOutcome(state, Settings->arena.patrol);
    Check(state.outcome == Outcome::Running, "a Red arrived: the fight goes on");
    LoseUnit(reds, 1, LossCause::Shot);
    DecideOutcome(state, Settings->arena.patrol);
    Check(state.outcome == Outcome::Victory && PendingCount(reds) == 0 && LostCount(reds) == 2,
        "every Red lost and none pending: victory");
}

/** @brief A pending Red is absent from the observation: the same as a game without it. */
void NothingObserved()
{
    Observer const observer(Settings);
    GameState withPending = CombatState(*Settings, 2, 2);
    Team& reds = withPending.TeamOf(Side::Red);
    reds.units[1] = Unit{};
    reds.units[1].pending = true;
    reds.units[1].arrivalSeconds = 45.0;
    reds.units[1].arrivalSeed = 1234;
    reds.units[1].redType = 0;
    GameState without = withPending;
    without.TeamOf(Side::Red).units[1] = Unit{};
    without.TeamOf(Side::Red).count = 1;
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        std::vector<float> first(ObservationSize(), -7.0F);
        std::vector<float> second(ObservationSize(), -9.0F);
        observer.Observe(withPending, Side::Blue, slot, first.data());
        observer.Observe(without, Side::Blue, slot, second.data());
        Check(first == second, "Blue " + std::to_string(slot) + " observes nothing of a pending Red, not even its instant");
    }
}

/** @brief Share 1, window [10, 20]: every Red waits, then arrives at its instant, placed in the arena. */
void DelayedArrivals()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Combat(2, 2, R"(,"red_arrival":{"delayed_share":1,"window_s":[10,20]},"red_start":{"merge":1,"around":1})"));
    std::mt19937 random(7);
    game.Reset(random);
    Team const& reds = game.State().TeamOf(Side::Red);
    Check(reds.count == 2 && PendingCount(reds) == 2 && LivingCount(reds) == 0, "both Reds are pending at the start");
    bool silent = true;
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Unit const& red = reds.units[slot];
        silent = silent && !red.present && !red.alive && red.loss == LossCause::None && red.hitPoints == 0
            && red.missiles == 0 && red.flight.position.z == 0.0 && red.redType >= 0
            && red.arrivalSeconds >= 10.0 && red.arrivalSeconds < 20.0;
    }
    Check(silent, "a pending Red has its type and its instant, and nothing else");
    double const first = std::min(reds.units[0].arrivalSeconds, reds.units[1].arrivalSeconds);
    double const last = std::max(reds.units[0].arrivalSeconds, reds.units[1].arrivalSeconds);
    Fly(game, 1);
    Check(game.State().outcome == Outcome::Running, "no Red alive but some pending: the episode goes on");
    // One decision step is 0.1 s: stop at the last step before the instant.
    while (game.State().seconds + 0.1 < first)
    {
        Fly(game, 1);
    }
    Check(PendingCount(reds) == 2, "nobody arrives before its instant " + std::to_string(game.State().seconds) + " " + std::to_string(first) + " " + std::to_string(PendingCount(reds)) + " o" + std::to_string(int(game.State().outcome)));
    Fly(game, 1);
    Check(PendingCount(reds) == 1 && LivingCount(reds) == 1, "the first Red arrives at its instant, alone");
    while (game.State().seconds + 0.1 < last)
    {
        Fly(game, 1);
    }
    Fly(game, 1);
    Check(PendingCount(reds) == 0 && LivingCount(reds) == 2, "the second one arrives at its own instant");
    bool placed = true;
    for (std::size_t slot = 0; slot < reds.count; ++slot)
    {
        Unit const& red = reds.units[slot];
        placed = placed && red.present && red.hitPoints > 0 && red.flight.finite
            && ppo::shared::world3d::Contains(game.State().arena, red.flight.position);
    }
    Check(placed, "an arrival is a whole aircraft, in the arena");
    Check(game.State().outcome == Outcome::Running, "the fight starts");
}

/** @brief A window of one instant: the Reds arrive together. */
void SimultaneousArrivals()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Combat(3, 3, R"(,"red_arrival":{"delayed_share":1,"window_s":[10,10]})"));
    std::mt19937 random(3);
    game.Reset(random);
    Team const& reds = game.State().TeamOf(Side::Red);
    Fly(game, 99);
    Check(PendingCount(reds) == 3, "9.9 s: the three Reds still wait");
    Fly(game, 1);
    Check(PendingCount(reds) == 0 && LivingCount(reds) == 3, "10 s: they arrive together");
}

/** @brief Half the episodes are delayed, the others start with their Reds; the instants fill the window. */
void DelayedShare()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Combat(2, 2, R"(,"red_arrival":{"delayed_share":0.5,"window_s":[10,60]})"));
    std::mt19937 random(11);
    int delayed = 0;
    int early = 0;
    int late = 0;
    constexpr int Episodes = 400;
    for (int episode = 0; episode < Episodes; ++episode)
    {
        game.Reset(random);
        Team const& reds = game.State().TeamOf(Side::Red);
        std::size_t const pending = PendingCount(reds);
        Check(pending == 0 || pending == 2, "an episode is delayed for all its Reds, or for none");
        delayed += pending == 2 ? 1 : 0;
        for (std::size_t slot = 0; slot < reds.count && pending > 0; ++slot)
        {
            early += reds.units[slot].arrivalSeconds < 35.0 ? 1 : 0;
            late += reds.units[slot].arrivalSeconds >= 35.0 ? 1 : 0;
        }
    }
    Check(delayed > 160 && delayed < 240, "about half of 400 episodes are delayed: " + std::to_string(delayed));
    Check(early > 0.4 * (early + late) && late > 0.4 * (early + late), "the instants are spread over the window");
}

/** @brief The same seed gives the same arrivals, at the same places; another seed others. */
void SameSeedSameArrivals()
{
    StageSettings const stage = Combat(2, 2, R"(,"red_arrival":{"delayed_share":1,"window_s":[10,12]},"red_start":{"merge":1,"around":1},"rotate_layout":true)");
    auto const play = [&stage](unsigned seed) {
        Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
        game.Configure(stage);
        std::mt19937 random(seed);
        game.Reset(random);
        Fly(game, 130);
        return game.State();
    };
    GameState const first = play(21);
    GameState const second = play(21);
    GameState const other = play(22);
    bool same = true;
    bool differs = false;
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        Unit const& a = first.TeamOf(Side::Red).units[slot];
        Unit const& b = second.TeamOf(Side::Red).units[slot];
        same = same && a.alive && a.arrivalSeconds == b.arrivalSeconds && a.flight.position.x == b.flight.position.x
            && a.flight.position.y == b.flight.position.y && a.flight.position.z == b.flight.position.z;
        differs = differs || a.flight.position.x != other.TeamOf(Side::Red).units[slot].flight.position.x;
    }
    Check(same, "the same seed: the same instants and places, bit for bit");
    Check(differs, "another seed: other places");
}

/** @brief The layout turns with its objective, its zones and its racetracks; the Reds come from all four sides. */
void TurnedLayout()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Combat(3, 3, R"(,"objective":true,"hostile_zones":2,"rotate_layout":true)"));
    Game straight(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    straight.Configure(Combat(3, 3, R"(,"objective":true,"hostile_zones":2)"));
    std::mt19937 reference(1);
    straight.Reset(reference);
    GameState const base = straight.State();
    std::array<int, 4> turns{};
    std::array<int, 4> redSides{};
    bool follows = true;
    std::mt19937 random(5);
    for (int episode = 0; episode < 200; ++episode)
    {
        game.Reset(random);
        GameState const& state = game.State();
        ++turns[state.layoutTurns];
        // The objective and the zones are those of the straight layout, turned.
        Vec3 objective = base.objectives[0].target.position;
        Vec3 zone{base.zones[0].north, base.zones[0].east, 0.0};
        Vec3 track = base.TeamOf(Side::Blue).patrols[0].track.center;
        for (int turn = 0; turn < state.layoutTurns; ++turn)
        {
            objective = Vec3{-objective.y, objective.x, objective.z};
            zone = Vec3{-zone.y, zone.x, 0.0};
            track = Vec3{-track.y, track.x, track.z};
        }
        Vec3 const placedTrack = state.TeamOf(Side::Blue).patrols[0].track.center;
        follows = follows && Near(state.objectives[0].target.position.x, objective.x) && Near(state.objectives[0].target.position.y, objective.y)
            && Near(state.zones[0].north, zone.x) && Near(state.zones[0].east, zone.y)
            && Near(placedTrack.x, track.x) && Near(placedTrack.y, track.y);
        // The side the Reds come from: the wall nearest to their mean position.
        Vec3 mean{};
        for (std::size_t slot = 0; slot < 3; ++slot)
        {
            mean = mean + state.TeamOf(Side::Red).units[slot].flight.position;
        }
        double const angle = std::atan2(mean.y, mean.x);
        ++redSides[static_cast<std::size_t>(std::lround(angle / (0.5 * Pi)) + 4) % 4];
    }
    Check(follows, "the objective, the zones and the racetracks follow the turn of the layout");
    Check(*std::min_element(turns.begin(), turns.end()) > 30, "the four quarter turns are drawn");
    Check(*std::min_element(redSides.begin(), redSides.end()) > 30, "the Reds come from the north, the east, the south and the west");
}

/** @brief The around starts: three vertical families alike, never pushed against a wall; any living Blue. */
void SpreadAround()
{
    Game lone(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    lone.Configure(Combat(1, 1, R"(,"red_start":{"around":1})"));
    std::mt19937 random(9);
    std::array<int, 3> families{};
    bool inside = true;
    constexpr int Episodes = 900;
    for (int episode = 0; episode < Episodes; ++episode)
    {
        lone.Reset(random);
        GameState const& state = lone.State();
        Unit const& red = state.TeamOf(Side::Red).units[0];
        double const height = red.flight.altitude - state.TeamOf(Side::Blue).units[0].flight.altitude;
        ++families[height > 1000.0 ? 0 : (height < -1000.0 ? 2 : 1)];
        double const margin = 800.0 - 1e-6;
        inside = inside && std::abs(red.flight.position.x) <= state.arena.halfNorth - margin
            && std::abs(red.flight.position.y) <= state.arena.halfEast - margin
            && red.flight.altitude >= state.arena.floor + margin && red.flight.altitude <= state.arena.ceiling - margin;
    }
    Check(inside, "every around start keeps its margins");
    for (int const family : families)
    {
        Check(family > Episodes / 4, "each vertical family is drawn about a third of the time: " + std::to_string(family));
    }
    Game trio(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    trio.Configure(Combat(3, 1, R"(,"red_start":{"around":1})"));
    std::array<int, 3> nearestBlue{};
    for (int episode = 0; episode < 300; ++episode)
    {
        trio.Reset(random);
        GameState const& state = trio.State();
        Unit const& red = state.TeamOf(Side::Red).units[0];
        std::size_t nearest = 0;
        double nearestDistance = 1e9;
        for (std::size_t slot = 0; slot < 3; ++slot)
        {
            double const distance = ppo::shared::math3d::Distance(state.TeamOf(Side::Blue).units[slot].flight.position, red.flight.position);
            if (distance < nearestDistance)
            {
                nearestDistance = distance;
                nearest = slot;
            }
        }
        ++nearestBlue[nearest];
    }
    Check(*std::min_element(nearestBlue.begin(), nearestBlue.end()) > 50,
        "the Red may start near any of the three Blues, not only the Blue of its slot");
}

/** @brief Nine Blues and ten delayed Reds: every Red arrives, in its separation. */
void Capacity()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Combat(MaximumBlues, MaximumReds, R"(,"red_arrival":{"delayed_share":1,"window_s":[10,11]},"red_start":{"merge":1,"around":1})"));
    std::mt19937 random(4);
    game.Reset(random);
    Fly(game, 111);
    Team const& reds = game.State().TeamOf(Side::Red);
    Check(reds.count == MaximumReds && PendingCount(reds) == 0 && LivingCount(reds) + LostCount(reds) == MaximumReds,
        "the ten Reds have arrived");
}

/** @brief One Blue, one delayed Red (P = 1): the Red arrives near the only Blue, or in its half. */
void LoneBlue()
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(Combat(1, 1, R"(,"red_arrival":{"delayed_share":1,"window_s":[10,10]},"red_start":{"around":1})"));
    std::mt19937 random(2);
    game.Reset(random);
    Fly(game, 100);
    GameState const& state = game.State();
    double const distance = ppo::shared::math3d::Distance(state.TeamOf(Side::Blue).units[0].flight.position,
        state.TeamOf(Side::Red).units[0].flight.position);
    // Drawn at around_distance_m, then both fly for 10 s at most 350 m/s each.
    ppo::shared::obsnorm::Domain const around = Settings->arena.start.aroundDistance;
    Check(LivingCount(state.TeamOf(Side::Red)) == 1 && distance > around.minimum - 7000.0 && distance < around.maximum + 7000.0,
        "the Red arrives around the Blue of this instant: " + std::to_string(distance) + " m");
}


/** @brief Where each Blue first sees its nearest enemy, over many episodes of a self-play stage. */
struct FirstSight final
{
    /** @brief Nearest enemy ahead (within 45 deg of the nose), on the left, on the right, behind. */
    std::array<int, 4> sectors{};
    /** @brief Nearest enemy more than 300 m above, more than 300 m below. */
    int above = 0;
    int below = 0;
    /** @brief The four sides the Reds come from (wall nearest to their mean position). */
    std::array<int, 4> redSides{};
    int blues = 0;
    double closestEnemy = 1e9;
    bool inside = true;
};

FirstSight SightsOf(StageSettings const& stage, int episodes)
{
    Game game(Settings, CLOUDBREAK_JSBSIM_DATA_ROOT);
    game.Configure(stage);
    std::mt19937 random(11);
    FirstSight sight;
    for (int episode = 0; episode < episodes; ++episode)
    {
        game.Reset(random, true);
        GameState const& state = game.State();
        Team const& blues = state.TeamOf(Side::Blue);
        Team const& reds = state.TeamOf(Side::Red);
        Vec3 mean{};
        for (std::size_t red = 0; red < reds.count; ++red)
        {
            mean = mean + reds.units[red].flight.position;
        }
        ++sight.redSides[static_cast<std::size_t>(std::lround(std::atan2(mean.y, mean.x) / (0.5 * Pi)) + 4) % 4];
        for (Team const* team : {&blues, &reds})
        {
            for (std::size_t slot = 0; slot < team->count; ++slot)
            {
                Vec3 const p = team->units[slot].flight.position;
                double const margin = 1000.0;
                sight.inside = sight.inside && std::abs(p.x) <= state.arena.halfNorth - margin
                    && std::abs(p.y) <= state.arena.halfEast - margin && p.z >= state.arena.floor + 500.0
                    && p.z <= state.arena.ceiling - 500.0;
            }
        }
        for (std::size_t slot = 0; slot < blues.count; ++slot)
        {
            Unit const& blue = blues.units[slot];
            Vec3 nearest{};
            double nearestDistance = 1e9;
            for (std::size_t red = 0; red < reds.count; ++red)
            {
                double const distance = ppo::shared::math3d::Distance(blue.flight.position, reds.units[red].flight.position);
                if (distance < nearestDistance)
                {
                    nearestDistance = distance;
                    nearest = reds.units[red].flight.position - blue.flight.position;
                }
            }
            sight.closestEnemy = std::min(sight.closestEnemy, nearestDistance);
            double const bearing = ppo::shared::math3d::WrapAngle(std::atan2(nearest.y, nearest.x) - blue.flight.attitude.heading);
            std::size_t const sector = std::abs(bearing) <= 0.25 * Pi ? 0 : (std::abs(bearing) >= 0.75 * Pi ? 3 : (bearing < 0.0 ? 1 : 2));
            ++sight.sectors[sector];
            sight.above += nearest.z > 300.0 ? 1 : 0;
            sight.below += nearest.z < -300.0 ? 1 : 0;
            ++sight.blues;
        }
    }
    return sight;
}

void PrintSight(char const* name, FirstSight const& sight)
{
    auto share = [&sight](int count) { return 100.0 * count / sight.blues; };
    std::printf("%s: nearest enemy ahead %.0f %%, left %.0f %%, right %.0f %%, behind %.0f %%, above %.0f %%, below %.0f %%;"
                " Reds from N/E/S/W %d/%d/%d/%d; closest enemy at start %.0f m\n",
        name, share(sight.sectors[0]), share(sight.sectors[1]), share(sight.sectors[2]), share(sight.sectors[3]),
        share(sight.above), share(sight.below), sight.redSides[0], sight.redSides[1], sight.redSides[2], sight.redSides[3],
        sight.closestEnemy);
}

/**
 * @brief "camp_start": read, written back and refused where it makes no sense; in self-play the
 *        enemies are first seen ahead, on both sides, behind, above and below, from the four
 *        sides of the arena, and never within weapon range (enemy_clearance_m).
 */
void CampStarts()
{
    constexpr char SelfplayHead[] = R"({"blue":6,"red":6,"mission":"combat","opponent":"frozen","red_types":{"fighter":1},"objective":true,"hostile_zones":2,"arena_km":70,"max_seconds":400)";
    constexpr char Spread[] = R"(,"rotate_layout":true,"camp_start":{"north_fraction":[-0.85,-0.4],"east_fraction":[-0.85,0.85],"altitude_m":[1800,6200],"heading_spread_deg":180,"enemy_clearance_m":20000})";
    StageSettings const stage = ParseStage("sp-6v6", std::string(SelfplayHead) + Spread + "}");
    Check(stage.campStart.set && Near(stage.campStart.northMinimum, -0.85) && Near(stage.campStart.eastMaximum, 0.85)
            && Near(stage.campStart.altitudeMaximum, 6200.0) && Near(stage.campStart.headingSpread, Pi)
            && Near(stage.campStart.enemyClearance, 20000.0),
        "camp_start is read");
    StageSettings const again = ParseStage("sp-6v6", StagePayload(stage));
    Check(again.campStart.set && Near(again.campStart.headingSpread, Pi) && Near(again.campStart.enemyClearance, 20000.0)
            && Near(again.campStart.altitudeMinimum, 1800.0),
        "camp_start round-trips");
    Check(StagePayload(Combat(2, 2, "")).find("camp_start") == std::string::npos, "a payload without camp_start does not grow");
    RejectsNaming([] { Combat(2, 2, R"(,"camp_start":{"north_fraction":[-0.5,0.2],"east_fraction":[-0.5,0.5],"altitude_m":[1300,1900],"heading_spread_deg":30})"); },
        "camp_start.north_fraction", "a camp is kept in its own half");
    RejectsNaming([] { Combat(2, 2, R"(,"red_start":{"merge":1},"camp_start":{"north_fraction":[-0.5,-0.3],"east_fraction":[-0.5,0.5],"altitude_m":[1300,1900],"heading_spread_deg":30})"); },
        "camp_start: places the two camps in their halves", "camp_start and red_start together are refused");
    RejectsNaming([] { Combat(2, 2, R"(,"camp_start":{"north_fraction":[-0.5,-0.3],"east_fraction":[-0.5,0.5],"altitude_m":[1300,1900],"heading_spread_deg":200})"); },
        "camp_start.heading_spread_deg", "a heading spread above 180 deg is refused");

    constexpr int Episodes = 400;
    FirstSight const before = SightsOf(ParseStage("sp-6v6", std::string(SelfplayHead) + "}"), Episodes);
    FirstSight const after = SightsOf(stage, Episodes);
    PrintSight("self-play starts of arena.json (sp-3v3)", before);
    PrintSight("camp_start of sp-6v6", after);
    Check(after.inside, "every start keeps 1 km from the walls and 500 m from the floor and the ceiling");
    Check(after.closestEnemy >= 20000.0, "no enemy starts within 20 km: out of the 18 km of a projectile");
    for (int const sector : after.sectors)
    {
        Check(sector > after.blues / 8, "the nearest enemy is seen ahead, on the left, on the right and behind");
    }
    Check(after.above > after.blues / 5 && after.below > after.blues / 5, "the nearest enemy is seen above and below");
    Check(*std::min_element(after.redSides.begin(), after.redSides.end()) > Episodes / 8, "the Reds come from the four sides");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("CloudbreakArrivalTests", [] {
        Payloads();
        SlotStates();
        NothingObserved();
        DelayedArrivals();
        SimultaneousArrivals();
        DelayedShare();
        SameSeedSameArrivals();
        TurnedLayout();
        SpreadAround();
        Capacity();
        LoneBlue();
        CampStarts();
    });
}
