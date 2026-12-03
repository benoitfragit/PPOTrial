/**
 * @file Examples/Cloudbreak/Game/stage.cpp
 * @brief Parsing and validation of a curriculum stage's payload.
 */
#include "stage.hpp"

#include "config_reader.hpp"

namespace ppo::examples::cloudbreak {
namespace {

constexpr double MetresPerKilometre = 1000.0;

char const* MissionName(Mission mission) noexcept
{
    switch (mission)
    {
    case Mission::Fly: return "fly";
    case Mission::Patrol: return "patrol";
    }
    return "fly";
}

Mission ReadMission(ConfigNode& root)
{
    std::string const text = root.Text("mission");
    for (Mission const mission : {Mission::Fly, Mission::Patrol})
    {
        if (text == MissionName(mission))
        {
            return mission;
        }
    }
    root.Fail("mission", "'" + text + "' is not one of fly, patrol");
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
    stage.arenaSide = root.Number("arena_km", 5.0, 100.0) * MetresPerKilometre;
    stage.maximumSeconds = root.Number("max_seconds", 5.0, 3600.0);
    root.Finish();
    return stage;
}

std::string StagePayload(StageSettings const& stage)
{
    nlohmann::json const payload{{"blue", stage.blue}, {"mission", MissionName(stage.mission)},
        {"arena_km", stage.arenaSide / MetresPerKilometre}, {"max_seconds", stage.maximumSeconds}};
    return payload.dump();
}

} // namespace ppo::examples::cloudbreak
