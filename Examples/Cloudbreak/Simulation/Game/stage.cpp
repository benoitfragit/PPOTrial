// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/Simulation/Game/stage.cpp
 * @brief Parsing and validation of a curriculum stage's payload.
 * @details Options that contradict each other or place aircraft the stage does not have are
 * refused rather than ignored, so that a stage never trains something else than it says.
 * StagePayload writes back only the options that are on: its text reads back as the same stage.
 */
#include "stage.hpp"

#include "config_reader.hpp"

namespace ppo::examples::cloudbreak {
namespace {

/** @brief Factor from the "arena_km" of a payload to metres. */
constexpr double MetresPerKilometre = 1000.0;

/** @brief The payload word of a mission. */
char const* MissionName(Mission mission) noexcept
{
    switch (mission)
    {
    case Mission::Fly: return "fly";
    case Mission::Patrol: return "patrol";
    case Mission::Combat: return "combat";
    }
    return "fly";
}

/** @brief Reads "mission". */
Mission ReadMission(ConfigNode& root)
{
    std::string const text = root.Text("mission");
    for (Mission const mission : {Mission::Fly, Mission::Patrol, Mission::Combat})
    {
        if (text == MissionName(mission))
        {
            return mission;
        }
    }
    root.Fail("mission", "'" + text + "' is not one of fly, patrol, combat");
}

/** @brief The Reds of a stage: their number, who plays them and the types they are drawn from. */
void ReadReds(ConfigNode& root, StageSettings& stage)
{
    if (root.Has("red"))
    {
        stage.red = static_cast<std::size_t>(root.Integer("red", 0, static_cast<int>(MaximumReds)));
    }
    if (root.Has("opponent"))
    {
        std::string const opponent = root.Text("opponent");
        if (opponent != "scripted" && opponent != "frozen")
        {
            root.Fail("opponent", "'" + opponent + "' is not one of scripted, frozen");
        }
        stage.frozenOpponent = opponent == "frozen";
        // A frozen policy flies as many aircraft as the learned team can have, and fights.
        if (stage.frozenOpponent && (stage.red == 0 || stage.red > MaximumBlues || stage.mission != Mission::Combat))
        {
            root.Fail("opponent", "a frozen opponent needs a combat stage with 1 to "
                + std::to_string(MaximumBlues) + " Reds");
        }
    }
    if (stage.red == 0)
    {
        if (stage.mission == Mission::Combat)
        {
            root.Fail("mission", "a combat stage needs at least one Red (red)");
        }
        return;
    }
    // Weights by type name; the JSON object lists them in name order.
    constexpr double LargestWeight = 1000.0;
    ConfigNode types = root.Object("red_types");
    double total = 0.0;
    for (std::string const& type : types.Keys())
    {
        double const weight = types.Number(type.c_str(), 0.0, LargestWeight);
        stage.redTypes.push_back({type, weight});
        total += weight;
    }
    if (total <= 0.0)
    {
        root.Fail("red_types", "at least one red type needs a positive weight");
    }
}

/** @brief Refuses an option that only places scripted Reds when the stage has none. */
void RequireScriptedReds(ConfigNode const& root, StageSettings const& stage, char const* key)
{
    if (stage.red == 0 || stage.frozenOpponent || stage.mission != Mission::Combat)
    {
        root.Fail(key, "places scripted Reds: it needs a combat stage with red > 0 and a scripted opponent");
    }
}

/** @brief "red_start": {"merge": weight, "around": weight}, at least one weight positive. */
void ReadRedStart(ConfigNode& root, StageSettings& stage)
{
    RequireScriptedReds(root, stage, "red_start");
    if (root.Has("start"))
    {
        root.Fail("red_start", "draws the start of each Red: it replaces \"start\", give one of them");
    }
    constexpr double LargestWeight = 1000.0;
    ConfigNode weights = root.Object("red_start");
    stage.redStart.merge = weights.Has("merge") ? weights.Number("merge", 0.0, LargestWeight) : 0.0;
    stage.redStart.around = weights.Has("around") ? weights.Number("around", 0.0, LargestWeight) : 0.0;
    weights.Finish();
    if (stage.redStart.merge + stage.redStart.around <= 0.0)
    {
        root.Fail("red_start", "at least one of merge, around needs a positive weight");
    }
    stage.redStartMixed = true;
}

/** @brief "red_arrival": {"delayed_share": share, "window_s": [earliest, latest]}. */
void ReadRedArrival(ConfigNode& root, StageSettings& stage)
{
    RequireScriptedReds(root, stage, "red_arrival");
    ConfigNode arrival = root.Object("red_arrival");
    stage.redArrival.delayedShare = arrival.Number("delayed_share", 0.0, 1.0);
    shared::obsnorm::Domain const window = arrival.Range("window_s", 0.0, 3600.0);
    arrival.Finish();
    stage.redArrival.earliestSeconds = window.minimum;
    stage.redArrival.latestSeconds = window.maximum;
}

/** @brief "camp_start": the stage's own start box of the two camps (CampStart). */
void ReadCampStart(ConfigNode& root, StageSettings& stage)
{
    if (root.Has("start") || root.Has("red_start"))
    {
        root.Fail("camp_start", "places the two camps in their halves: not with \"start\" or \"red_start\"");
    }
    ConfigNode start = root.Object("camp_start");
    // Each camp stays in its own half: the Reds' box is the half turn of the Blues'.
    shared::obsnorm::Domain const north = start.Range("north_fraction", -1.0, 0.0);
    shared::obsnorm::Domain const east = start.Range("east_fraction", -1.0, 1.0);
    shared::obsnorm::Domain const altitude = start.Range("altitude_m", 0.0, 100000.0);
    double const spread = start.Number("heading_spread_deg", 0.0, 180.0);
    double const clearance = start.Has("enemy_clearance_m") ? start.Number("enemy_clearance_m", 0.0, 100000.0) : 0.0;
    start.Finish();
    stage.campStart.set = true;
    stage.campStart.northMinimum = north.minimum;
    stage.campStart.northMaximum = north.maximum;
    stage.campStart.eastMinimum = east.minimum;
    stage.campStart.eastMaximum = east.maximum;
    stage.campStart.altitudeMinimum = altitude.minimum;
    stage.campStart.altitudeMaximum = altitude.maximum;
    stage.campStart.headingSpread = spread * shared::math3d::DegreesToRadians;
    stage.campStart.enemyClearance = clearance;
}

} // namespace

StageSettings ParseStage(std::string const& name, std::string const& payload)
{
    std::string const source = "curriculum stage '" + name + "'";
    nlohmann::json document;
    try
    {
        document = nlohmann::json::parse(payload);
    }
    catch (nlohmann::json::exception const& failure)
    {
        throw ConfigError(source + ": the payload is not valid JSON: " + failure.what());
    }
    ConfigNode root(document, source, "");
    StageSettings stage{};
    stage.name = name;
    stage.blue = static_cast<std::size_t>(root.Integer("blue", 1, static_cast<int>(MaximumBlues)));
    stage.mission = ReadMission(root);
    ReadReds(root, stage);
    if (root.Has("objective"))
    {
        stage.objective = root.Flag("objective");
    }
    if (root.Has("hostile_zones"))
    {
        stage.hostileZones = static_cast<std::size_t>(root.Integer("hostile_zones", 0, static_cast<int>(MaximumZonePlaces)));
    }
    if (root.Has("gun_assist"))
    {
        stage.gunAssist = root.Flag("gun_assist");
        if (stage.gunAssist && stage.red == 0)
        {
            root.Fail("gun_assist", "an assisted gun needs at least one Red to fire at (red)");
        }
    }
    if (root.Has("missile_assist"))
    {
        stage.missileAssist = root.Flag("missile_assist");
        if (stage.missileAssist && stage.red == 0)
        {
            root.Fail("missile_assist", "an assisted launcher needs at least one Red to launch at (red)");
        }
    }
    if (root.Has("aim_assist_deg"))
    {
        stage.aimAssist = root.Number("aim_assist_deg", 0.0, 45.0) * shared::math3d::DegreesToRadians;
        if (stage.aimAssist > 0.0 && stage.red == 0)
        {
            root.Fail("aim_assist_deg", "an aim assist needs at least one Red to aim at (red)");
        }
    }
    if (root.Has("start"))
    {
        std::string const start = root.Text("start");
        if (start != "merge" && start != "around")
        {
            root.Fail("start", "'" + start + "' is not one of merge, around");
        }
        stage.startAround = start == "around";
        if (stage.startAround && (stage.red == 0 || stage.frozenOpponent))
        {
            root.Fail("start", "\"around\" places scripted Reds: it needs red > 0 and a scripted opponent");
        }
    }
    if (root.Has("red_start"))
    {
        ReadRedStart(root, stage);
    }
    if (root.Has("rotate_layout"))
    {
        stage.rotateLayout = root.Flag("rotate_layout");
    }
    if (root.Has("red_arrival"))
    {
        ReadRedArrival(root, stage);
    }
    if (root.Has("camp_start"))
    {
        ReadCampStart(root, stage);
    }
    if (root.Has("walls"))
    {
        stage.walls = root.Flag("walls");
        // A wall is a rule of the missions: patrols, fights and their layouts are drawn inside.
        if (!stage.walls && (stage.mission != Mission::Fly || stage.red > 0))
        {
            root.Fail("walls", "free flight (false) is for a flight without Reds: \"mission\": \"fly\", \"red\": 0");
        }
    }
    stage.arenaSide = root.Number("arena_km", 5.0, 300.0) * MetresPerKilometre;
    stage.maximumSeconds = root.Number("max_seconds", 5.0, 3600.0);
    // A Red that arrives after the time limit would never be met: the episode could not be won.
    if (stage.redArrival.delayedShare > 0.0 && stage.redArrival.latestSeconds >= stage.maximumSeconds)
    {
        root.Fail("red_arrival", "the window must close before max_seconds");
    }
    root.Finish();
    return stage;
}

std::string StagePayload(StageSettings const& stage)
{
    nlohmann::json payload{{"blue", stage.blue}, {"mission", MissionName(stage.mission)},
        {"arena_km", stage.arenaSide / MetresPerKilometre}, {"max_seconds", stage.maximumSeconds}};
    if (stage.red > 0)
    {
        payload["red"] = stage.red;
        payload["opponent"] = stage.frozenOpponent ? "frozen" : "scripted";
        nlohmann::json types = nlohmann::json::object();
        for (RedTypeShare const& share : stage.redTypes)
        {
            types[share.type] = share.weight;
        }
        payload["red_types"] = std::move(types);
    }
    if (stage.objective)
    {
        payload["objective"] = true;
    }
    if (stage.hostileZones > 0)
    {
        payload["hostile_zones"] = stage.hostileZones;
    }
    if (stage.gunAssist)
    {
        payload["gun_assist"] = true;
    }
    if (stage.missileAssist)
    {
        payload["missile_assist"] = true;
    }
    if (stage.aimAssist > 0.0)
    {
        payload["aim_assist_deg"] = stage.aimAssist / shared::math3d::DegreesToRadians;
    }
    if (stage.startAround)
    {
        payload["start"] = "around";
    }
    if (stage.redStartMixed)
    {
        payload["red_start"] = {{"merge", stage.redStart.merge}, {"around", stage.redStart.around}};
    }
    if (stage.rotateLayout)
    {
        payload["rotate_layout"] = true;
    }
    if (stage.redArrival.delayedShare > 0.0)
    {
        payload["red_arrival"] = {{"delayed_share", stage.redArrival.delayedShare},
            {"window_s", {stage.redArrival.earliestSeconds, stage.redArrival.latestSeconds}}};
    }
    if (!stage.walls)
    {
        payload["walls"] = false;
    }
    if (stage.campStart.set)
    {
        CampStart const& start = stage.campStart;
        payload["camp_start"] = {{"north_fraction", {start.northMinimum, start.northMaximum}},
            {"east_fraction", {start.eastMinimum, start.eastMaximum}},
            {"altitude_m", {start.altitudeMinimum, start.altitudeMaximum}},
            {"heading_spread_deg", start.headingSpread / shared::math3d::DegreesToRadians},
            {"enemy_clearance_m", start.enemyClearance}};
    }
    return payload.dump();
}

} // namespace ppo::examples::cloudbreak
