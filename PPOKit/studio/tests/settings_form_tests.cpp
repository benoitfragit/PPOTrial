/**
 * @file PPOKit/studio/tests/settings_form_tests.cpp
 * @brief The settings form, run headless: a file drawn as rows, tables and groups; widgets
 *        only where the owner of the file allows an edit; a click that reaches the owner
 *        with the right value.
 */
#include "settings_form.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using ppokit::editor::SettingsJson;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief Owner of a file for the tests: allows a set of values and applies the edits it receives. */
class RecordingAccess final : public ppokit::studio::SettingsFormAccess
{
public:
    RecordingAccess(SettingsJson& document, std::set<std::string> editable)
        : document_(document), editable_(std::move(editable))
    {
    }
    bool CanEdit(std::string const& pointer) const override { return editable_.count(pointer) != 0; }
    void Set(std::string const& pointer, SettingsJson value) override
    {
        edits.emplace_back(pointer, value);
        document_.at(SettingsJson::json_pointer(pointer)) = std::move(value);
    }

    std::vector<std::pair<std::string, SettingsJson>> edits;

private:
    SettingsJson& document_;
    std::set<std::string> editable_;
};

/** @brief A form in a window, as a page of the studio hosts it. */
struct FormHost final
{
    SettingsJson const* document = nullptr;
    ppokit::studio::SettingsFormAccess* access = nullptr;
    std::string currentRecord;

    void Draw() const { ppokit::studio::DrawSettingsForm(*document, SettingsJson::json_pointer{}, access, currentRecord); }
};

/** @brief Draws one frame and returns its text, as ImGui logs it. */
std::string Frame(FormHost const& host)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("form", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    host.Draw();
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A left click at `point`: press in one frame, release in the next. */
void Click(FormHost const& host, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(host);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(host);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(host);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(host);
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

SettingsJson Sample()
{
    return SettingsJson::parse(R"({
        "levels": 6, "promotionRate": 0.92, "enabled": true, "firstDistanceMeters": [1500.0, 3000.0], "note": "",
        "gates": [
            {"id": "1v0", "blue": 1, "autoAdvance": true, "thresholdPercent": 75, "spawn": {"zone": [0.0, 1.0]}},
            {"id": "2v0", "blue": 2, "autoAdvance": true, "thresholdPercent": 80, "agents": [{"role": "leader"}]}],
        "entities": {"objective": {"type": "Objective", "side": "Friend"}, "red": {"type": "Mobile", "side": "Hostile"}},
        "window": {"episodes": 7, "stops": 5}})");
}

void ReadOnlyFormSaysEverything()
{
    SettingsJson const document = Sample();
    FormHost host{&document, nullptr, {}};
    Frame(host);
    std::string const text = Frame(host);
    Check(Has(text, "| Levels | 6 |") && Has(text, "| Promotion rate | 0.92 |") && Has(text, "| Enabled | yes |")
            && Has(text, "| First distance meters | [1500, 3000] |") && Has(text, "| Note | - |"),
        "plain values are rows, with captions as words: " + text);
    Check(Has(text, "### Gates (2) ###") && Has(text, "| Id | Blue | Auto advance | Threshold percent | Spawn | Agents |")
            && Has(text, "| 1v0 | 1 | yes | 75 | zone [0, 1] | - |") && Has(text, "| 2v0 | 2 | yes | 80 | - | 1 entry |"),
        "a list of records is a table, a missing field a dash: " + text);
    Check(Has(text, "### Entities (2) ###") && Has(text, "| Name | Type | Side |")
            && Has(text, "| objective | Objective | Friend |") && Has(text, "| red | Mobile | Hostile |"),
        "an object of records is a table whose rows are named by their keys: " + text);
    Check(Has(text, "### Window (2) ###") && Has(text, "| Episodes | 7 |") && Has(text, "| Stops | 5 |"),
        "another object is a titled group: " + text);
    Check(Has(text, "2  2v0: Agents (1)") && Has(text, "| Role |") && Has(text, "| leader |"),
        "what a cell only counts is shown in full under the table: " + text);
    Check(!Has(text, "1  1v0: Spawn"), "what a cell says in full is not repeated");
    Check(!Has(text, "{ ") && !Has(text, "[x]"), "a read-only form has no widget");
}

void WidgetsOnlyWhereAllowed()
{
    SettingsJson document = Sample();
    RecordingAccess access(document,
        {"/levels", "/firstDistanceMeters/1", "/gates/1/thresholdPercent", "/gates/0/spawn/zone/0", "/enabled"});
    FormHost host{&document, &access, "2v0"};
    Frame(host);
    std::string const text = Frame(host);
    Check(Has(text, "| Levels | { 6 } |") && Has(text, "| Promotion rate | 0.92 |"),
        "an allowed number is a field, another stays text: " + text);
    Check(Has(text, "| Enabled | [x] |"), "an allowed switch is a checkbox: " + text);
    Check(Has(text, "| First distance meters | 1500 { 3000 } |"),
        "a short list is edited value by value, the others staying text: " + text);
    Check(Has(text, "| 1v0 | 1 | yes | 75 |") && Has(text, "| 2v0 | 2 | yes | { 80 } |"),
        "in a table, only the allowed cell is a field: " + text);
    Check(Has(text, "1  1v0: Spawn (1)") && Has(text, "| Zone | { 0 } 1 |"),
        "an allowed value inside a summed-up cell gets a form of its own under the table: " + text);
    Check(access.edits.empty(), "drawing changes nothing");
}

/** @brief Clicks a grid of points until an edit arrives, and returns how many points were tried. */
int ClickUntilEdited(FormHost const& host, RecordingAccess const& access)
{
    constexpr float Step = 12.F;
    ImVec2 const size = ImGui::GetIO().DisplaySize;
    int tried = 0;
    for (float y = Step; y < size.y; y += Step)
    {
        for (float x = Step; x < size.x; x += Step)
        {
            Click(host, ImVec2(x, y));
            ++tried;
            if (!access.edits.empty())
            {
                return tried;
            }
        }
    }
    return tried;
}

void AClickReachesTheOwner()
{
    SettingsJson document = Sample();
    // One switch only may be edited: wherever the click lands, the edit can only be this one.
    RecordingAccess access(document, {"/gates/1/autoAdvance"});
    FormHost host{&document, &access, {}};
    Frame(host);
    Frame(host);
    ClickUntilEdited(host, access);
    Check(access.edits.size() == 1 && access.edits.front().first == "/gates/1/autoAdvance"
            && access.edits.front().second == SettingsJson(false),
        "clicking the only allowed switch sends its pointer and its new value to the owner");
    std::string const text = Frame(host);
    Check(Has(text, "| 1v0 | 1 | yes | 75 |") && Has(text, "| 2v0 | 2 | [ ] | 80 |"),
        "the form then shows the new value, and the other record is untouched: " + text);
}

void RootsOfEveryShape()
{
    SettingsJson const plain = "a state written as text";
    FormHost host{&plain, nullptr, {}};
    Frame(host);
    Check(Has(Frame(host), "a state written as text"), "a plain root is one line");
    SettingsJson const records = SettingsJson::parse(R"([{"name": "near", "window": 50}, {"name": "far", "window": 50}])");
    host.document = &records;
    host.currentRecord = "far";
    Frame(host);
    std::string const text = Frame(host);
    Check(Has(text, "| Name | Window |") && Has(text, "| near | 50 |") && Has(text, "| far | 50 |"),
        "a root that is a list of records is a table, with or without a current record: " + text);
    SettingsJson const empty = SettingsJson::object();
    host.document = &empty;
    Frame(host);
    Check(Has(Frame(host), "-"), "an empty root is a dash");
}

/** @brief What may be edited is laid out by group, in the order of the file; tables keep their form. */
void EditableSettingsAreGrouped()
{
    SettingsJson document = SettingsJson::parse(R"({
        "formatVersion": 2,
        "seed": 7,
        "mission": {"maxSeconds": 300.0, "name": "approach", "start": {"range": [1000.0, 3000.0], "enabled": true}},
        "stages": [{"name": "near", "gate": 0.8}, {"name": "far", "gate": 0.9}],
        "notes": {"author": "nobody"}
    })");
    RecordingAccess access(document,
        {"/seed", "/mission/maxSeconds", "/mission/start/range/0", "/mission/start/range/1", "/mission/start/enabled",
            "/stages/0/gate", "/stages/1/gate"});
    ppokit::studio::EditableLayout const layout = ppokit::studio::LayOutEditable(document, access);
    Check(layout.groups.size() == 3, "one group per object that holds an editable value");
    if (layout.groups.size() == 3)
    {
        Check(layout.groups[0].title == "General" && layout.groups[0].path.empty() && layout.groups[0].settings.size() == 1
                && layout.groups[0].settings[0].pointer == "/seed",
            "the editable values at the root form the General group; the others are left out");
        Check(layout.groups[1].title == ppokit::editor::FieldCaption("mission") && layout.groups[1].path.empty()
                && layout.groups[1].settings.size() == 1 && layout.groups[1].settings[0].pointer == "/mission/maxSeconds"
                && layout.groups[1].settings[0].label == ppokit::editor::FieldCaption("maxSeconds"),
            "an object is a group named after its key; a text the owner keeps is left out");
        Check(layout.groups[2].title == ppokit::editor::FieldCaption("start")
                && layout.groups[2].path == ppokit::editor::FieldCaption("mission") && layout.groups[2].settings.size() == 2
                && layout.groups[2].settings[0].pointer == "/mission/start/range",
            "a nested object says what holds it, and a short list is one setting");
    }
    Check(layout.tables.size() == 1 && layout.tables[0].pointer == "/stages", "a table that holds editable values keeps its form");
    RecordingAccess none(document, {});
    ppokit::studio::EditableLayout const nothing = ppokit::studio::LayOutEditable(document, none);
    Check(nothing.groups.empty() && nothing.tables.empty(), "nothing editable: no group and no table");

    // The widget of one setting applies its edit through the owner.
    struct SettingHost final
    {
        SettingsJson const* document;
        RecordingAccess* access;
        void Draw() const { ppokit::studio::DrawEditableSetting(*document, "/mission/start/enabled", *access); }
    };
    SettingHost const host{&document, &access};
    ImGui::NewFrame();
    ImGui::Begin("setting", nullptr, ImGuiWindowFlags_NoDecoration);
    host.Draw();
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    ImGui::End();
    ImGui::Render();
    ImVec2 const center((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(center.x, center.y);
    for (int step = 0; step < 4; ++step)
    {
        if (step == 1)
        {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        }
        if (step == 2)
        {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        }
        ImGui::NewFrame();
        ImGui::Begin("setting", nullptr, ImGuiWindowFlags_NoDecoration);
        host.Draw();
        ImGui::End();
        ImGui::Render();
    }
    io.AddMousePosEvent(-1.F, -1.F);
    Check(!access.edits.empty() && access.edits.back().first == "/mission/start/enabled"
            && document["mission"]["start"]["enabled"] == false,
        "a click on the switch of a setting reaches its owner");
}

int Run()
{
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    ReadOnlyFormSaysEverything();
    WidgetsOnlyWhereAllowed();
    AClickReachesTheOwner();
    RootsOfEveryShape();
    EditableSettingsAreGrouped();

    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    if (Run() != 0)
    {
        std::cerr << failures << " settings form check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio settings form tests passed\n";
    return 0;
}
