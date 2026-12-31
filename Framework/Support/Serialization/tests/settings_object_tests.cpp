// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Framework/Support/Serialization/tests/settings_object_tests.cpp
 * @brief The reader of the settings files gives their exact values, and each refusal names the file, the key and
 *        the value.
 */
#include "check.hpp"
#include "end_to_end.hpp"
#include "settings_object.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ppo::serialization::SettingsObject;
using ppo::shared::testing::Check;
using ppo::shared::testing::RejectsNaming;

/** @brief A settings file with a value of each kind. */
char const* const Document = R"({
    "formatVersion": 2,
    "team": {
        "name": "blue", "side": "", "count": 3, "offset": -3, "speed": 0.1, "far": 1e39, "active": true,
        "limits": {"min": -1.5, "max": 2}, "members": [{"id": 1}, {"id": 2}]
    }
})";

void Write(fs::path const& file, std::string const& text)
{
    std::ofstream(file) << text;
}

void TestValues(fs::path const& file)
{
    Write(file, Document);
    SettingsObject const team = SettingsObject::Open(file).Object("team");
    Check(team.Keys() == std::vector<std::string>{"active", "count", "far", "limits", "members", "name", "offset",
              "side", "speed"}, "the keys are in alphabetical order");
    Check(team.Has("name") && !team.Has("target"), "a key is there or not");
    Check(team.Text("name") == "blue" && team.OptionalText("name") == "blue", "a text is read");
    Check(team.OptionalText("side").empty() && team.OptionalText("target").empty(),
        "an optional text may be empty or left out");
    Check(team.Flag("active"), "a flag is read");
    Check(team.Number("speed") == 0.1F && team.Number("speed", 0.F, 0.1F) == 0.1F && team.Above("speed", 0.F) == 0.1F
            && team.NotNegative("count") == 3.F, "a number is the nearest float");
    Check(team.Integer("offset") == -3 && team.Integer("count", 3U, 3U) == 3U, "an integer is read");
    Check(team.Range("limits", "min", "max") == std::pair<float, float>{-1.5F, 2.F}, "a range is read");
    std::vector<SettingsObject> const members = team.Objects("members");
    Check(members.size() == 2U && members[0].Integer("id") == 1 && members[1].Integer("id") == 2,
        "the objects of an array are in its order");
}

void TestUnknownKeys(fs::path const& file)
{
    Write(file, R"({"formatVersion": 2, "team": {"count": 3, "older": 1}})");
    SettingsObject const document = SettingsObject::Open(file);
    SettingsObject const team = document.Object("team");
    document.Finish();
    (void)team.Integer("count");
    RejectsNaming([&team] { team.Finish(); }, file.string() + ": team.older: unknown key", "an unread key is refused");
    team.Retired({"older", "oldest"});
    team.Finish();
}

/** @brief A read that is refused, and the text of the error after the file. */
struct Refusal final
{
    std::function<void(SettingsObject const&)> read;
    std::string message;
};

void TestRefusedValues(fs::path const& file)
{
    Write(file, Document);
    SettingsObject const team = SettingsObject::Open(file).Object("team");
    std::vector<Refusal> const refusals{
        {[](auto const& object) { (void)object.Text("target"); }, "team.target: missing key"},
        {[](auto const& object) { (void)object.Text("side"); }, "team.side: \"\" is an empty text"},
        {[](auto const& object) { (void)object.Text("count"); }, "team.count: 3 is not a text"},
        {[](auto const& object) { (void)object.OptionalText("count"); }, "team.count: 3 is not a text"},
        {[](auto const& object) { (void)object.Object("name"); }, "team.name: \"blue\" is not an object"},
        {[](auto const& object) { (void)object.Objects("name"); }, "team.name: \"blue\" is not an array"},
        {[](auto const& object) { (void)object.Objects("members")[1].Flag("id"); },
            "team.members[1].id: 2 is neither true nor false"},
        {[](auto const& object) { (void)object.Number("active"); }, "team.active: true is not a finite number"},
        {[](auto const& object) { (void)object.Number("far"); }, "team.far: 1e+39 is not a finite number"},
        {[](auto const& object) { (void)object.Number("speed", 0.5F, 1.F); }, "team.speed: 0.1 is not from 0.5 to 1"},
        {[](auto const& object) { (void)object.Above("count", 3.F); }, "team.count: 3 is not above 3"},
        {[](auto const& object) { (void)object.NotNegative("offset"); }, "team.offset: -3 is below 0"},
        {[](auto const& object) { (void)object.Integer("speed"); }, "team.speed: 0.1 is not an integer"},
        {[](auto const& object) { (void)object.Integer("count", 0U, 2U); }, "team.count: 3 is not from 0 to 2"},
        {[](auto const& object) { (void)object.Integer("offset", 0U, 2U); }, "team.offset: -3 is not from 0 to 2"},
        {[](auto const& object) { (void)object.Range("limits", "max", "min"); },
            "team.limits: {\"max\":2,\"min\":-1.5} has its max above its min"},
        {[](auto const& object) { object.Fail("limits.max", "is too far"); }, "team.limits.max: 2 is too far"},
    };
    for (Refusal const& refusal : refusals)
        RejectsNaming([&] { refusal.read(team); }, file.string() + ": " + refusal.message, "a wrong value is refused");
}

/** @brief The reason of a refusal stays in sight after a long value. */
void TestLongValue()
{
    SettingsObject const team({{"members", std::vector<int>(1000U, 7)}}, "team");
    std::string text;
    try
    {
        (void)team.Object("members");
    }
    catch (std::exception const& error)
    {
        text = error.what();
    }
    Check(text.find("team.members: [7,7,") == 0U && text.find("7... is not an object") != std::string::npos
            && text.size() < 200U, "a long value is cut (the error was: " + text + ")");
}

void TestFiles(fs::path const& file)
{
    auto const refuses = [&file](std::string const& text, std::string const& message)
    {
        Write(file, text);
        RejectsNaming([&file] { (void)SettingsObject::Open(file); }, file.string() + ": " + message,
            text + " is refused");
    };
    refuses("{\"formatVersion\": 2, ", "not valid JSON: ");
    refuses("[2]", "the document: [2] is not an object");
    refuses("{}", "formatVersion: missing key");
    refuses("{\"formatVersion\": 3}", "formatVersion: 3 is not supported, only 2 is");
    refuses("{\"formatVersion\": 2.0}", "formatVersion: 2.0 is not an integer");
    fs::remove(file);
    RejectsNaming([&file] { (void)SettingsObject::Open(file); }, file.string() + ": cannot open the file",
        "a missing file is refused");
}

/** @brief An object that does not come from a file: its errors start with its path, or with the file of its caller. */
void TestObjectWithoutFile()
{
    auto const read = [] { return SettingsObject({{"blue", 2U}}, "stage").Integer("red"); };
    RejectsNaming(read, "stage.red: missing key", "the error starts with the path");
    RejectsNaming([&read] { (void)ppo::serialization::NamingFile("stages.json", read); },
        "stages.json: stage.red: missing key", "the caller names the file");
    Check(ppo::serialization::NamingFile("stages.json", [] { return 5; }) == 5, "the result is returned");
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("settings object", []
        {
            ppo::shared::testing::ScratchFolder const folder("ppo_settings_object");
            fs::path const file = folder.Path() / "settings.json";
            TestValues(file);
            TestUnknownKeys(file);
            TestRefusedValues(file);
            TestLongValue();
            TestFiles(file);
            TestObjectWithoutFile();
        });
}
