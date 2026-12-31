// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/BlueDefense/Simulation/spawn_config.cpp
 * @brief Reads "blueDefense" of a scenario (config/scenario.json): the teams and their placement.
 */
#include "spawn_config.hpp"

#include "settings_object.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <utility>

namespace ppo::examples::bluedefense {
namespace {

using ppo::serialization::SettingsObject;

constexpr float kDegreesToRadians = 0.017453292519943295F;

/** @brief An interval inside [lowest, highest], held by two keys of `object`. */
SpawnRange Between(SettingsObject const& object, char const* const minimum, char const* const maximum,
                   float const lowest, float const highest)
{
    SpawnRange const result{object.Number(minimum, lowest, highest), object.Number(maximum, lowest, highest)};
    if (result.minimum > result.maximum)
        object.Fail(maximum, std::string{"is below "} + minimum);
    return result;
}

/** @brief An object that holds an interval: "minimum" and "maximum". */
SpawnRange Interval(SettingsObject const& object, char const* const key)
{
    auto const [minimum, maximum] = object.Range(key, "minimum", "maximum");
    return {minimum, maximum};
}

/** @brief An interval of fractions of a half world, inside [lowest, 1]. */
SpawnRange Fractions(SettingsObject const& object, char const* const key, float const lowest)
{
    SettingsObject const range = object.Object(key);
    SpawnRange const result = Between(range, "minimum", "maximum", lowest, 1.F);
    range.Finish();
    return result;
}

/** @brief "redSpawn": where the reds may start. */
RedSpawnSettings ReadRedSpawn(SettingsObject const& settings)
{
    RedSpawnSettings result{};
    SettingsObject const red = settings.Object("redSpawn");
    result.worldScale = {red.Above("minimumWorldScale", 1.F), red.Number("maximumWorldScale")};
    if (result.worldScale.minimum > result.worldScale.maximum)
        red.Fail("maximumWorldScale", "is below minimumWorldScale");
    SpawnRange const degrees = Between(red, "minimumBearingDegrees", "maximumBearingDegrees", -90.F, 90.F);
    result.bearingRadians = {degrees.minimum * kDegreesToRadians, degrees.maximum * kDegreesToRadians};
    result.minimumSeparation = red.Above("minimumSeparation", 0.F);
    red.Finish();
    return result;
}

/** @brief "redTeam": how many reds, and when they enter. */
RedTeamSpawnSettings ReadRedTeam(SettingsObject const& settings)
{
    constexpr std::size_t maximumDelay = EpisodeSpawnLayout::NeverActivate / 2U - 1U;
    RedTeamSpawnSettings result{};
    SettingsObject const team = settings.Object("redTeam");
    result.activeCount = team.Integer("activeCount", 0U, defenders::TeamCapacity::MaximumRedMobiles);
    result.maximumPlacementAttempts = team.Integer(
        "maximumPlacementAttempts", 1U, RedTeamSpawnSettings::MaximumPlacementAttempts);
    result.delayedActivationProbability = team.Number("delayedActivationProbability", 0.F, 1.F);
    result.activationDelaySteps = {team.Integer("minimumActivationDelaySteps", 1U, maximumDelay),
                                   team.Integer("maximumActivationDelaySteps", 1U, maximumDelay)};
    if (result.activationDelaySteps[0] > result.activationDelaySteps[1])
        team.Fail("maximumActivationDelaySteps", "is below minimumActivationDelaySteps");
    team.Finish();
    return result;
}

/** @brief "blueTeam": how many blues. */
BlueTeamSpawnSettings ReadBlueTeam(SettingsObject const& settings)
{
    SettingsObject const team = settings.Object("blueTeam");
    BlueTeamSpawnSettings const result{team.Integer(
        "activeCount", defenders::TeamCapacity::MinimumBlueMobiles, defenders::TeamCapacity::MaximumBlueMobiles)};
    team.Finish();
    return result;
}

/** @brief "restrictedZoneSpawn": the friendly zone. */
FriendlyRestrictedZoneSpawnSettings ReadFriendlyZone(SettingsObject const& settings)
{
    FriendlyRestrictedZoneSpawnSettings result{};
    SettingsObject const zone = settings.Object("restrictedZoneSpawn");
    result.enabledProbability = zone.Number("enabledProbability", 0.F, 1.F);
    result.northFraction = Between(zone, "minimumNorthFraction", "maximumNorthFraction", -1.F, 1.F);
    result.eastFraction = Between(zone, "minimumEastFraction", "maximumEastFraction", -1.F, 1.F);
    zone.Finish();
    return result;
}

/** @brief "objectiveSpawn": a fixed objective, or one drawn away from the teams and the hostile zones. */
ObjectiveSpawnSettings ReadObjectiveSpawn(SettingsObject const& settings)
{
    ObjectiveSpawnSettings result{};
    if (!settings.Has("objectiveSpawn"))
        return result;
    SettingsObject const objective = settings.Object("objectiveSpawn");
    std::string const mode = objective.Text("mode");
    if (mode == "randomized")
        result.mode = ObjectiveSpawnMode::Randomized;
    else if (mode != "fixed")
        objective.Fail("mode", "is neither \"fixed\" nor \"randomized\"");
    if (objective.Has("northFraction"))
        result.northFraction = Fractions(objective, "northFraction", -1.F);
    if (objective.Has("eastFraction"))
        result.eastFraction = Fractions(objective, "eastFraction", 0.F);
    std::array<std::pair<char const*, float*>, 4> const distances{{
        {"worldMarginMeters", &result.worldMarginMeters},
        {"zoneSafetyMarginMeters", &result.zoneSafetyMarginMeters},
        {"minimumBlueSeparationMeters", &result.minimumBlueSeparationMeters},
        {"minimumRedSeparationMeters", &result.minimumRedSeparationMeters}}};
    for (auto const& [key, distance] : distances)
        if (objective.Has(key))
            *distance = objective.NotNegative(key);
    if (objective.Has("maximumPlacementAttempts"))
        result.maximumPlacementAttempts = objective.Integer(
            "maximumPlacementAttempts", 1U, ObjectiveSpawnSettings::MaximumPlacementAttempts);
    objective.Finish();
    return result;
}

/** @brief One hostile zone of "restrictedZones.items". */
RestrictedZoneSpawnSettings ReadRestrictedZone(SettingsObject const& zone)
{
    RestrictedZoneSpawnSettings result{};
    result.id = zone.Text("id");
    if (zone.Text("type") != "RestrictedZone")
        zone.Fail("type", "is not \"RestrictedZone\"");
    result.platform = zone.Text("platform");
    if (zone.Text("side") != "Hostile")
        zone.Fail("side", "is not \"Hostile\"");
    result.enabled = zone.Flag("enabled");
    result.enabledProbability = zone.Number("enabledProbability", 0.F, 1.F);
    result.oppositeObjective = zone.Has("oppositeObjective") && zone.Flag("oppositeObjective");
    if (!zone.Has("randomPosition"))
    {
        SettingsObject const position = zone.Object("fixedPosition");
        result.positionMode = RestrictedZonePositionMode::Fixed;
        result.fixedPosition = {position.Number("north"), position.Number("east")};
        position.Finish();
    }
    else
    {
        if (zone.Has("fixedPosition"))
            zone.Fail("randomPosition", "is given beside fixedPosition: a zone has only one of them");
        SettingsObject const position = zone.Object("randomPosition");
        result.positionMode = RestrictedZonePositionMode::Random;
        result.randomNorth = Interval(position, "north");
        result.randomEast = Interval(position, "east");
        position.Finish();
    }
    zone.Finish();
    return result;
}

/** @brief "restrictedZones": the hostile zones, none when the key is left out. */
RestrictedZonesSpawnSettings ReadRestrictedZones(SettingsObject const& settings)
{
    RestrictedZonesSpawnSettings result{};
    if (!settings.Has("restrictedZones"))
        return result;
    SettingsObject const zones = settings.Object("restrictedZones");
    result.enabled = zones.Flag("enabled");
    for (SettingsObject const& item : zones.Objects("items"))
    {
        RestrictedZoneSpawnSettings zone = ReadRestrictedZone(item);
        if (std::any_of(result.items.begin(), result.items.end(),
                [&zone](RestrictedZoneSpawnSettings const& other) { return other.id == zone.id; }))
            item.Fail("id", "names two zones");
        result.items.push_back(std::move(zone));
    }
    zones.Finish();
    return result;
}

} // namespace

SpawnSettings ParseSpawnSettings(nlohmann::json const& blueDefense)
{
    SettingsObject const settings(blueDefense, "blueDefense");
    if (settings.Has("blueController") && settings.Text("blueController") != "mappo")
        settings.Fail("blueController", "is not \"mappo\"");
    SpawnSettings result{};
    result.red = ReadRedSpawn(settings);
    result.objective = ReadObjectiveSpawn(settings);
    result.redTeam = ReadRedTeam(settings);
    result.blueTeam = ReadBlueTeam(settings);
    result.friendlyRestrictedZone = ReadFriendlyZone(settings);
    result.restrictedZones = ReadRestrictedZones(settings);
    settings.Finish();
    return result;
}

} // namespace ppo::examples::bluedefense
