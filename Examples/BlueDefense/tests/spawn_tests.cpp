// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/tests/spawn_tests.cpp
 * @brief "blueDefense" of a scenario, and the episode layouts drawn from it.
 */
#include "check.hpp"
#include "spawn_config.hpp"
#include "team_capacity.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace defense = ppo::examples::bluedefense;
using ppo::shared::testing::Check;
using ppo::shared::testing::RejectsNaming;

namespace {

defense::WorldBounds const kWorld{22329.375F, 35727.F};

/** @brief A valid "blueDefense" object, with one fixed hostile zone. */
nlohmann::json ValidScenario()
{
    return {
        {"redSpawn", {
            {"minimumWorldScale", 1.15F},
            {"maximumWorldScale", 1.45F},
            {"minimumBearingDegrees", -90.F},
            {"maximumBearingDegrees", 90.F},
            {"minimumSeparation", 2000.F}
        }},
        {"restrictedZoneSpawn", {
            {"enabledProbability", 0.75F},
            {"minimumNorthFraction", -0.45F},
            {"maximumNorthFraction", 0.45F},
            {"minimumEastFraction", 0.15F},
            {"maximumEastFraction", 0.65F}
        }},
        {"blueTeam", {{"activeCount", 4U}}},
        {"redTeam", {
            {"activeCount", 4U},
            {"maximumPlacementAttempts", 1024U},
            {"delayedActivationProbability", 0.25F},
            {"minimumActivationDelaySteps", 256U},
            {"maximumActivationDelaySteps", 768U}
        }},
        {"restrictedZones", {
            {"enabled", true},
            {"items", nlohmann::json::array({
                {{"id", "red_zone"}, {"type", "RestrictedZone"},
                 {"platform", "restrictedzone"}, {"side", "Hostile"},
                 {"enabled", true}, {"enabledProbability", 1.F},
                 {"fixedPosition", {{"north", 1000.F}, {"east", -5000.F}}}}
            })}
        }}
    };
}

bool Same(defense::Spawn const& left, defense::Spawn const& right)
{
    return left.north == right.north && left.east == right.east
        && left.heading == right.heading && left.speed == right.speed
        && left.destroyed == right.destroyed;
}

bool Same(defense::EpisodeSpawnLayout const& left,
          defense::EpisodeSpawnLayout const& right)
{
    if (left.side != right.side
        || !Same(left.objective, right.objective)
        || left.red.size() != right.red.size()
        || left.redActivationSteps != right.redActivationSteps
        || !Same(left.friendlyRestrictedZone, right.friendlyRestrictedZone)
        || left.restrictedZones.size() != right.restrictedZones.size())
        return false;
    for (std::size_t index = 0U; index < left.red.size(); ++index)
        if (!Same(left.red[index], right.red[index]))
            return false;
    for (std::size_t index = 0U; index < left.restrictedZones.size(); ++index)
    {
        if (left.restrictedZones[index].id != right.restrictedZones[index].id
            || !Same(left.restrictedZones[index].spawn,
                     right.restrictedZones[index].spawn))
            return false;
    }
    return true;
}

/** @brief The layout drawn from `settings` with a generator seeded by `seed`, which must exist. */
defense::EpisodeSpawnLayout Draw(int const side, defense::SpawnSettings const& settings, unsigned const seed,
    std::vector<defense::Spawn> const* const blues = nullptr)
{
    std::mt19937 rng{seed};
    std::string diagnostic;
    auto const layout = defense::GenerateEpisodeSpawnLayout(side, settings, kWorld, rng, &diagnostic, blues);
    Check(layout.has_value(), "seed " + std::to_string(seed) + " draws a layout (" + diagnostic + ")");
    Check(diagnostic.empty(), "a layout that is drawn has no diagnostic");
    return *layout;
}

/** @brief The names of the mobiles: the team, then a number from 1. */
void TestTeamIndex()
{
    Check(defense::TeamIndex("red_1", "red_") == std::size_t{0U}, "red_1 is the first red");
    Check(defense::TeamIndex("blue_9", "blue_") == std::size_t{8U}, "blue_9 is the ninth blue");
    for (char const* const name : {"red_", "red_0", "red_01", "red_1a", "red_-1", "red", "blue_1", "",
             "red_99999999999999999999"})
        Check(!defense::TeamIndex(name, "red_"), std::string{"\""} + name + "\" is not a red");
}

/** @brief `blues` blues and `reds` reds are placed by their names, the same way for the same seed. */
void TestTeam(std::size_t const blues, std::size_t const reds)
{
    auto document = ValidScenario();
    document["blueTeam"]["activeCount"] = blues;
    document["redTeam"]["activeCount"] = reds;
    defense::SpawnSettings const settings = defense::ParseSpawnSettings(document);
    Check(defense::Valid(settings), "the settings that are read are valid");
    Check(settings.blueTeam.activeCount == blues && settings.redTeam.activeCount == reds, "the teams are read");

    for (int const side : {-1, 1})
        for (unsigned seed = 0U; seed < 16U; ++seed)
        {
            std::string const where = " (" + std::to_string(blues) + " v " + std::to_string(reds) + ", side "
                + std::to_string(side) + ", seed " + std::to_string(seed) + ")";
            defense::EpisodeSpawnLayout const layout = Draw(side, settings, seed);
            Check(Same(layout, Draw(side, settings, seed)), "a seed draws the same layout again" + where);
            Check(layout.red.size() == reds && layout.redActivationSteps.size() == reds, "every red is placed" + where);
            Check(layout.restrictedZones.size() == 1U, "the hostile zone is placed" + where);

            auto const objective = defense::MakeSpawn("blue_objective", layout);
            Check(objective && objective->east * static_cast<float>(side) > 0.F,
                "the objective is on its side" + where);
            Check(defense::MakeSpawn("blue_restricted_zone", layout) && defense::MakeSpawn("red_zone", layout),
                "zones have a pose" + where);
            for (char const* const unknown : {"blue_guard_1", "red_0", "red_11"})
                Check(!defense::MakeSpawn(unknown, layout), std::string{unknown} + " has no pose" + where);

            for (std::size_t red = 0U; red < reds; ++red)
            {
                std::string const name = "red_" + std::to_string(red + 1U);
                auto const spawn = defense::MakeSpawn(name, layout);
                Check(spawn && std::isfinite(spawn->north) && std::isfinite(spawn->east)
                        && std::isfinite(spawn->heading) && std::isfinite(spawn->speed) && spawn->speed >= 0.F,
                    name + " has a finite pose" + where);
                Check(spawn->destroyed == (layout.redActivationSteps[red] != 0U),
                    name + " is away until its activation step" + where);
                for (std::size_t other = red + 1U; other < reds; ++other)
                    Check(std::hypot(spawn->north - layout.red[other].north, spawn->east - layout.red[other].east)
                                + 1.e-3F >= settings.red.minimumSeparation,
                        name + " keeps the minimum separation" + where);
            }
            if (reds == 0U)
                Check(!defense::HasPendingThreats(layout, 0U) && !defense::MakeSpawn("red_1", layout),
                    "a world without a red has no threat" + where);
        }
}

/** @brief Checks that the settings with `value` at `pointer` are refused by an error that contains `error`. */
void Refuses(char const* const pointer, nlohmann::json const& value, std::string const& error)
{
    nlohmann::json document = ValidScenario();
    document[nlohmann::json::json_pointer(pointer)] = value;
    RejectsNaming([&document] { (void)defense::ParseSpawnSettings(document); }, error,
        std::string{pointer} + " = " + value.dump() + " is refused by its name");
}

/** @brief A refusal names the key of the scenario, its value and its limit. */
void TestInvalidSettings()
{
    nlohmann::json const valid = ValidScenario();
    for (char const* const object : {"", "/redSpawn", "/restrictedZoneSpawn", "/blueTeam", "/redTeam",
             "/restrictedZones", "/restrictedZones/items/0", "/restrictedZones/items/0/fixedPosition"})
    {
        nlohmann::json::json_pointer const place{object};
        for (auto const& item : valid.at(place).items())
        {
            if (item.key() == "restrictedZones") // The only key of this scenario that may be left out.
                continue;
            nlohmann::json document = valid;
            document.at(place).erase(item.key());
            RejectsNaming([&document] { (void)defense::ParseSpawnSettings(document); }, item.key() + ": missing key",
                std::string{object} + " without " + item.key() + " is refused by its name");
        }
        nlohmann::json document = valid;
        document.at(place)["misspelt"] = 1;
        RejectsNaming([&document] { (void)defense::ParseSpawnSettings(document); }, "misspelt: unknown key",
            std::string{object} + " with an unknown key is refused by its name");
    }

    Refuses("/blueController", "none", "blueDefense.blueController: \"none\" is not \"mappo\"");
    Refuses("/blueTeam/activeCount", 0U, "blueDefense.blueTeam.activeCount: 0 is not from 1 to 9");
    Refuses("/blueTeam/activeCount", 10U, "blueDefense.blueTeam.activeCount: 10 is not from 1 to 9");
    Refuses("/redTeam/activeCount", 11U, "blueDefense.redTeam.activeCount: 11 is not from 0 to 10");
    Refuses("/redTeam/activeCount", 2.5F, "blueDefense.redTeam.activeCount: 2.5 is not an integer");
    Refuses("/redTeam/maximumPlacementAttempts", 0U,
        "blueDefense.redTeam.maximumPlacementAttempts: 0 is not from 1 to 4096");
    Refuses("/redTeam/maximumActivationDelaySteps", 10U,
        "blueDefense.redTeam.maximumActivationDelaySteps: 10 is below minimumActivationDelaySteps");
    Refuses("/redSpawn/minimumWorldScale", 1.F, "blueDefense.redSpawn.minimumWorldScale: 1.0 is not above 1");
    Refuses("/redSpawn/maximumBearingDegrees", 91.F,
        "blueDefense.redSpawn.maximumBearingDegrees: 91.0 is not from -90 to 90");
    Refuses("/restrictedZoneSpawn/enabledProbability", "often",
        "blueDefense.restrictedZoneSpawn.enabledProbability: \"often\" is not a finite number");
    Refuses("/objectiveSpawn", {{"mode", "unknown"}},
        "blueDefense.objectiveSpawn.mode: \"unknown\" is neither \"fixed\" nor \"randomized\"");
    Refuses("/restrictedZones/items/0/enabledProbability", 2.F,
        "blueDefense.restrictedZones.items[0].enabledProbability: 2.0 is not from 0 to 1");
    Refuses("/restrictedZones/items/0/randomPosition",
        {{"north", {{"minimum", 0.F}, {"maximum", 2.F}}}, {"east", {{"minimum", 0.F}, {"maximum", 2.F}}}},
        "is given beside fixedPosition");
    Refuses("/restrictedZones/items/1", valid.at("restrictedZones").at("items").at(0),
        "blueDefense.restrictedZones.items[1].id: \"red_zone\" names two zones");
    // The settings of the former scenarios with two reds are unknown keys like the others.
    Refuses("/red2InitiallyDestroyedProbability", 0.25F, "blueDefense.red2InitiallyDestroyedProbability: unknown key");
    Refuses("/threatCurriculum", {{"enabled", false}}, "blueDefense.threatCurriculum: unknown key");
}

/** @brief A scenario without "objectiveSpawn" draws the same numbers as one with a fixed objective. */
void TestFixedObjectiveKeepsTheRandomSequence()
{
    auto document = ValidScenario();
    defense::SpawnSettings left = defense::ParseSpawnSettings(document);
    document["objectiveSpawn"] = {{"mode", "fixed"}};
    defense::SpawnSettings given = defense::ParseSpawnSettings(document);
    for (std::size_t reds = 0U; reds <= 4U; ++reds)
    {
        left.redTeam.activeCount = reds;
        given.redTeam.activeCount = reds;
        for (int const side : {-1, 1})
            for (unsigned seed = 0U; seed < 64U; ++seed)
            {
                std::mt19937 original{seed};
                std::mt19937 selected{seed};
                auto const before = defense::GenerateEpisodeSpawnLayout(side, left, kWorld, original);
                auto const after = defense::GenerateEpisodeSpawnLayout(side, given, kWorld, selected);
                Check(before && after && Same(*before, *after), "a fixed objective is the default");
                Check(original() == selected(), "a fixed objective draws no other number");
            }
    }
}

/** @brief From 0 to `blues` reds, with and without hostile zones, with a fixed and a random objective. */
void TestTriangularScenario(std::size_t const blues)
{
    auto document = ValidScenario();
    document["blueTeam"]["activeCount"] = blues;
    std::vector<defense::Spawn> initialBlues;
    for (std::size_t index = 0U; index < blues; ++index)
        initialBlues.push_back({static_cast<float>(index) * 500.F, 0.F, 0.F, 0.F, false});

    for (std::size_t reds = 0U; reds <= blues; ++reds)
        for (bool const hostile : {false, true})
            for (bool const random : {false, true})
            {
                std::string const where = " (" + std::to_string(blues) + " v " + std::to_string(reds)
                    + (hostile ? ", hostile zones" : "") + (random ? ", random objective)" : ")");
                document["redTeam"]["activeCount"] = reds;
                document["restrictedZones"]["enabled"] = hostile;
                document["objectiveSpawn"]["mode"] = random ? "randomized" : "fixed";
                defense::SpawnSettings settings = defense::ParseSpawnSettings(document);
                for (auto& zone : settings.restrictedZones.items)
                    zone.lethalRadiusMeters = 7000.F;
                for (int const side : {-1, 1})
                    for (unsigned seed = 0U; seed < 8U; ++seed)
                    {
                        defense::EpisodeSpawnLayout const layout = Draw(side, settings, seed, &initialBlues);
                        Check(Same(layout, Draw(side, settings, seed, &initialBlues)),
                            "a seed draws the same layout again" + where);
                        Check(layout.red.size() == reds, "every red is placed" + where);
                        Check(!layout.objective.destroyed && std::isfinite(layout.objective.north)
                                && std::isfinite(layout.objective.east), "the objective is placed" + where);
                        if (!hostile)
                            Check(layout.restrictedZones.front().spawn.destroyed, "a disabled zone is away" + where);
                        else if (random)
                            for (auto const& zone : layout.restrictedZones)
                                Check(std::hypot(layout.objective.north - zone.spawn.north,
                                          layout.objective.east - zone.spawn.east) > 8000.F,
                                    "a random objective keeps away from " + zone.id + where);
                    }
            }
}

/** @brief A random objective stays in the world, away from the blues, the reds and the hostile zones. */
void TestRandomizedObjective()
{
    auto document = ValidScenario();
    document["blueTeam"]["activeCount"] = 2U;
    document["redTeam"]["activeCount"] = 2U;
    document["objectiveSpawn"] = {
        {"mode", "randomized"},
        {"northFraction", {{"minimum", -0.65F}, {"maximum", 0.65F}}},
        {"eastFraction", {{"minimum", 0.55F}, {"maximum", 0.85F}}},
        {"zoneSafetyMarginMeters", 2000.F},
        {"minimumBlueSeparationMeters", 2500.F}
    };
    document["restrictedZones"]["items"].push_back({
        {"id", "random_zone"}, {"type", "RestrictedZone"},
        {"platform", "restrictedzone"}, {"side", "Hostile"},
        {"enabled", true}, {"enabledProbability", 1.F},
        {"randomPosition", {
            {"north", {{"minimum", -12000.F}, {"maximum", 12000.F}}},
            {"east", {{"minimum", 18000.F}, {"maximum", 29000.F}}}
        }}
    });
    defense::SpawnSettings settings = defense::ParseSpawnSettings(document);
    for (auto& zone : settings.restrictedZones.items)
        zone.lethalRadiusMeters = 7000.F;
    std::vector<defense::Spawn> const blues{
        {0.F, 0.F, 0.F, 0.F, false}, {1000.F, 1000.F, 0.F, 0.F, false}};
    std::set<std::pair<float, float>> samples;
    for (int const side : {-1, 1})
        for (unsigned seed = 0U; seed < 128U; ++seed)
        {
            std::string const where = " (side " + std::to_string(side) + ", seed " + std::to_string(seed) + ")";
            defense::EpisodeSpawnLayout const layout = Draw(side, settings, seed, &blues);
            Check(Same(layout, Draw(side, settings, seed, &blues)), "a seed draws the same layout again" + where);
            Check(!layout.objective.destroyed, "the objective is present" + where);
            samples.emplace(layout.objective.north, layout.objective.east);
            auto const objective = defense::MakeSpawn("blue_objective", layout);
            Check(objective && Same(*objective, layout.objective), "the objective is where it was drawn" + where);
            Check(objective->east * static_cast<float>(side) > 0.F, "the objective is on its side" + where);
            Check(std::fabs(objective->north) < kWorld.halfNorth - 1000.F
                    && std::fabs(objective->east) < kWorld.halfEast - 1000.F,
                "the objective is inside the world" + where);
            for (auto const& zone : layout.restrictedZones)
                Check(std::hypot(objective->north - zone.spawn.north, objective->east - zone.spawn.east) > 9000.F,
                    "the objective keeps away from " + zone.id + where);
            for (auto const& red : layout.red)
            {
                float const desired = std::atan2(objective->east - red.east, objective->north - red.north);
                Check(std::fabs(std::remainder(red.heading - desired, 6.283185307179586F)) <= 0.1201F,
                    "a red heads to the objective" + where);
            }
        }
    Check(samples.size() >= 16U, "the objective moves from an episode to another");

    // Deterministic impossible geometry must fail without unsafe fallback.
    settings.objective.northFraction = {0.F, 0.F};
    settings.objective.eastFraction = {0.6F, 0.6F};
    settings.objective.maximumPlacementAttempts = 3U;
    settings.restrictedZones.items[0].fixedPosition = {0.F, 0.6F * kWorld.halfEast};
    settings.restrictedZones.items[1].enabled = false;
    std::mt19937 impossible{17U};
    std::string diagnostic;
    Check(!defense::GenerateEpisodeSpawnLayout(1, settings, kWorld, impossible, &diagnostic, &blues),
        "an objective inside a hostile zone is refused");
    Check(diagnostic.find("cannot place objective") != std::string::npos,
        "the diagnostic says that the objective cannot be placed, not: " + diagnostic);
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("BlueDefense spawns", [] {
        TestTeamIndex();
        TestTeam(1U, 0U);
        TestTeam(2U, 2U);
        TestTeam(4U, 4U);
        TestTeam(9U, 10U);
        TestInvalidSettings();
        TestRandomizedObjective();
        TestTriangularScenario(3U);
        TestTriangularScenario(4U);
        TestFixedObjectiveKeepsTheRandomSequence();
    });
}
