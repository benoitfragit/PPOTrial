/**
 * @file PPOKit/studio/tests/view_layout_tests.cpp
 * @brief The parts shared by the views, run headless: a header whose actions answer a click,
 *        a status line in plain words, settings that say "default" or offer Reset, the link
 *        to the advanced settings, and a sentence with blanks that wraps in a narrow column.
 */
#include "view_layout.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <functional>
#include <iostream>
#include <optional>
#include <string>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief Middle of the item just drawn. */
ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/**
 * @brief Draws one frame of `content` in a window of the given width.
 * @return The text of the frame, as ImGui logs it.
 */
std::string Frame(std::function<void()> const& content, float width = 1000.F)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImVec2(width, ImGui::GetIO().DisplaySize.y));
    ImGui::Begin("view", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    content();
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
void Click(std::function<void()> const& content, ImVec2 point, float width = 1000.F)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(content, width);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(content, width);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(content, width);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(content, width);
}

void HeaderSaysWhatTheViewIsFor()
{
    std::optional<std::size_t> clicked;
    ImVec2 revert{};
    ImVec2 save{};
    bool saveEnabled = true;
    auto const draw = [&]() {
        // The actions end at the right edge of the title line: Save is the last one, Revert before it.
        ImGuiStyle const& style = ImGui::GetStyle();
        float const saveWidth = ImGui::CalcTextSize("Save").x + style.FramePadding.x * 2.F;
        float const revertWidth = ImGui::CalcTextSize("Revert").x + style.FramePadding.x * 2.F;
        ImVec2 const lineStart = ImGui::GetCursorScreenPos();
        float const lineEnd = lineStart.x + ImGui::GetContentRegionAvail().x;
        float const middle = lineStart.y + ImGui::GetFrameHeight() * 0.5F;
        save = ImVec2(lineEnd - saveWidth * 0.5F, middle);
        revert = ImVec2(lineEnd - saveWidth - style.ItemSpacing.x - revertWidth * 0.5F, middle);
        std::optional<std::size_t> const action = studio::ViewHeader("Training", "How PPO learns.",
            {{"Revert", "Reads training.json again."}, {"Save", "Writes training.json.", saveEnabled, true}},
            "2 unsaved changes");
        if (action)
        {
            clicked = action;
        }
    };
    std::string const text = Frame(draw);
    Check(Has(text, "Training") && Has(text, "How PPO learns."), "the header shows the title and the purpose of the view");
    Check(Has(text, "2 unsaved changes") && Has(text, "Revert") && Has(text, "Save"),
        "the header shows its note and its actions");
    Click(draw, revert);
    Check(clicked == std::optional<std::size_t>(0), "a click on the first action returns its position");
    clicked.reset();
    Click(draw, save);
    Check(clicked == std::optional<std::size_t>(1), "a click on the second action returns its position");
    clicked.reset();
    saveEnabled = false;
    Click(draw, save);
    Check(!clicked, "a disabled action ignores the click");

    std::string const plain = Frame([]() { studio::ViewHeader("Task", nullptr); });
    Check(Has(plain, "Task"), "a header without purpose and actions shows its title");
}

void HeaderActionsFitANarrowWindow()
{
    float const width = 260.F;
    float right = 0.F;
    float under = 0.F;
    float top = 0.F;
    Frame([&]() {
        top = ImGui::GetCursorScreenPos().y;
        // Without a purpose the last item of the header is its last action.
        studio::ViewHeader("Evaluation of the trained policy", nullptr, {{"Evaluate now", nullptr}, {"Save", nullptr}});
        right = ImGui::GetItemRectMax().x;
        under = ImGui::GetItemRectMin().y;
    }, width);
    Check(right <= width, "on a narrow window the actions stay inside the window");
    Check(under > top + ImGui::GetTextLineHeight(), "on a narrow window the actions go under the title");
}

void StatusLineSaysTheStateInPlainWords()
{
    std::string const text = Frame([]() {
        studio::StatusLine(editor::Health::Good, "Ready to train.");
        studio::StatusLine(editor::Health::Watch, "network.json cannot be opened.", "Open the file and fix line 12.");
    });
    Check(Has(text, "Ready to train."), "a status line shows its sentence");
    Check(Has(text, "network.json cannot be opened.") && Has(text, "Open the file and fix line 12."),
        "a status line shows what is wrong and what to do");
}

void SettingsSayDefaultOrOfferReset()
{
    double learningRate = 1e-3;
    double const defaultRate = 3e-4;
    ImVec2 reset{};
    auto const draw = [&]() {
        studio::SectionHeader("Main settings", "five of them");
        if (!studio::BeginSettings("main"))
        {
            return;
        }
        studio::SettingLabel("Learning rate", "Size of each learning step.");
        ImGui::InputDouble("##learning-rate", &learningRate);
        bool const changed = learningRate != defaultRate;
        if (studio::SettingState(changed ? studio::SettingMark::Changed : studio::SettingMark::Default,
                changed ? "default 0.0003" : nullptr))
        {
            learningRate = defaultRate;
        }
        reset = ItemCenter();
        studio::SettingLabel("Data per update", nullptr);
        ImGui::TextUnformatted("2048");
        studio::SettingUnit("steps");
        studio::SettingState(studio::SettingMark::None, "this PC has 16 threads");
        studio::EndSettings();
    };
    std::string const changed = Frame(draw);
    Check(Has(changed, "Main settings") && Has(changed, "five of them"), "a section shows its title and its subtitle");
    Check(Has(changed, "Learning rate") && Has(changed, "Size of each learning step."),
        "a setting shows its name and its explanation");
    Check(Has(changed, "default 0.0003") && Has(changed, "Reset"), "a changed setting shows its default and offers Reset");
    Check(Has(changed, "steps") && Has(changed, "this PC has 16 threads"), "a setting shows its unit and its comparison");
    Click(draw, reset);
    Check(learningRate == defaultRate, "Reset puts the default value back");
    std::string const atDefault = Frame(draw);
    Check(Has(atDefault, "default") && !Has(atDefault, "Reset"), "a setting at its default says so and offers no Reset");
}

void AdvancedSettingsHideBehindALink()
{
    bool shown = false;
    ImVec2 link{};
    auto const draw = [&]() {
        studio::AdvancedSettingsLink(8, shown, "lambda 0.98 \xC2\xB7 epochs 4");
        link = ImVec2(ImGui::GetWindowPos().x + ImGui::GetStyle().WindowPadding.x + 20.F, ImGui::GetItemRectMin().y + 4.F);
    };
    std::string const hidden = Frame(draw);
    Check(Has(hidden, "Show 8 advanced settings") && Has(hidden, "lambda 0.98"),
        "hidden, the advanced settings are counted and summed up");
    Click(draw, link);
    Check(shown, "a click on the link shows the advanced settings");
    std::string const open = Frame(draw);
    Check(Has(open, "Hide advanced settings") && !Has(open, "lambda 0.98"), "shown, the link hides them and the summary goes");
    bool single = false;
    Check(Has(Frame([&]() { studio::AdvancedSettingsLink(1, single); }), "Show 1 advanced setting"),
        "one advanced setting is counted in the singular");
}

void SentenceWithBlanksWraps()
{
    double threshold = 92.;
    int window = 200;
    int mode = 0;
    char const* const modes[] = {"success", "return"};
    float right = 0.F;
    float lastLine = 0.F;
    float firstLine = 0.F;
    auto const draw = [&]() {
        studio::FillInSentence rule;
        rule.Text("Move to the next stage when");
        firstLine = ImGui::GetItemRectMin().y;
        rule.Choice("##mode", mode, modes, 2, 6.F);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("reaches");
        rule.Number("##threshold", threshold, "%.0f", 4.F);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("over the last");
        rule.Whole("##window", window, 4.F);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("episodes.");
        right = std::max(right, ImGui::GetItemRectMax().x);
        lastLine = ImGui::GetItemRectMin().y;
    };
    std::string const wide = Frame(draw, 1000.F);
    Check(Has(wide, "Move") && Has(wide, "episodes."), "the sentence shows its words");
    Check(lastLine - firstLine < ImGui::GetTextLineHeight(), "on a wide column the sentence holds on one line");
    right = 0.F;
    float const narrow = 240.F;
    Frame(draw, narrow);
    Check(right <= narrow, "on a narrow column no word or blank passes the edge");
    Check(lastLine > firstLine + ImGui::GetTextLineHeight(), "on a narrow column the sentence wraps");
}

void SentenceHoldsBoxesButtonsAndLinks()
{
    bool during = false;
    bool removed = false;
    bool added = false;
    ImVec2 box;
    ImVec2 button;
    ImVec2 link;
    float right = 0.F;
    auto const draw = [&]() {
        studio::FillInSentence rule;
        rule.Checkbox("During training, run it", during);
        box = ImVec2(ImGui::GetItemRectMin().x + ImGui::GetFrameHeight() * 0.5F, ItemCenter().y);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("and stop when the campaign passes");
        removed = rule.Button("x##condition") || removed;
        button = ItemCenter();
        right = std::max(right, ImGui::GetItemRectMax().x);
        added = rule.Link("+ condition") || added;
        link = ItemCenter();
        right = std::max(right, ImGui::GetItemRectMax().x);
    };
    std::string const text = Frame(draw);
    Check(Has(text, "[ ] During training, run it") && Has(text, "[ x ]") && Has(text, "+ condition"),
        "a sentence holds a box, a button and a link: " + text);
    Click(draw, box);
    Check(during, "the box of a sentence is checked by a click");
    Click(draw, button);
    Check(removed, "the button of a sentence answers a click");
    Click(draw, link);
    Check(added, "the link of a sentence answers a click");
    right = 0.F;
    float const narrow = 200.F;
    Frame(draw, narrow);
    Check(right <= narrow, "on a narrow column the box, the button and the link stay inside");
}

void ColumnIsBounded()
{
    float columnWidth = 0.F;
    Frame([&]() {
        if (studio::BeginViewColumn("column"))
        {
            columnWidth = ImGui::GetContentRegionAvail().x;
            ImGui::TextUnformatted("content");
        }
        studio::EndViewColumn();
    }, 1400.F);
    Check(columnWidth > 0.F && columnWidth <= studio::ViewColumnWidth, "the reading column is bounded on a wide window");
}

/** @brief True when every vertex the window drew from `first` on lies between `left` and `right`. */
bool DrawnWithin(ImDrawList const& drawList, int first, float left, float right)
{
    for (int index = first; index < drawList.VtxBuffer.Size; ++index)
    {
        float const x = drawList.VtxBuffer[index].pos.x;
        if (x < left - 1.F || x > right + 1.F)
        {
            return false;
        }
    }
    return drawList.VtxBuffer.Size > first;
}

void BarsStayInsideTheirWidth()
{
    bool thin = false;
    bool range = false;
    bool single = false;
    float widths[3] = {};
    Frame([&]() {
        ImDrawList const& drawList = *ImGui::GetWindowDrawList();
        float const left = ImGui::GetCursorScreenPos().x;
        int first = drawList.VtxBuffer.Size;
        studio::ThinBar(1.7F, 120.F);
        widths[0] = ImGui::GetItemRectSize().x;
        thin = DrawnWithin(drawList, first, left, left + 120.F);
        first = drawList.VtxBuffer.Size;
        studio::RangeBar(0.9F, -0.2F, 80.F);
        widths[1] = ImGui::GetItemRectSize().x;
        range = DrawnWithin(drawList, first, left, left + 80.F);
        first = drawList.VtxBuffer.Size;
        studio::RangeBar(1.F, 1.F, 60.F);
        widths[2] = ImGui::GetItemRectSize().x;
        single = DrawnWithin(drawList, first, left, left + 60.F);
    });
    Check(widths[0] == 120.F && widths[1] == 80.F && widths[2] == 60.F, "a bar takes the width asked");
    Check(thin, "a share above 1 fills the bar and no more");
    Check(range, "a range given backwards or past its limits stays inside the bar");
    Check(single, "a single value at the upper limit is a tick inside the bar");
}

int Run()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    HeaderSaysWhatTheViewIsFor();
    HeaderActionsFitANarrowWindow();
    StatusLineSaysTheStateInPlainWords();
    SettingsSayDefaultOrOfferReset();
    AdvancedSettingsHideBehindALink();
    SentenceWithBlanksWraps();
    SentenceHoldsBoxesButtonsAndLinks();
    ColumnIsBounded();
    BarsStayInsideTheirWidth();

    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    if (Run() != 0)
    {
        std::cerr << failures << " view layout check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio view layout tests passed\n";
    return 0;
}
