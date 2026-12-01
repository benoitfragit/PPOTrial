/**
 * @file PPOKit/studio/view_layout.cpp
 * @brief Drawing of the parts shared by the views (documented in the header).
 */
#include "view_layout.hpp"

#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief The title of a view is this much larger than body text. */
constexpr float ViewTitleScale = 1.3F;
/** @brief Widest purpose sentence of a header, as a share of the reading column. */
constexpr float PurposeWidthShare = 0.7F;
/** @brief Diameter of the dot of a status line, in font sizes. */
constexpr float StatusDotInEms = 0.42F;
/** @brief Width of the value column of a list of settings, in font sizes. */
constexpr float ValueColumnInEms = 12.F;
/** @brief Width of the field of a value, in font sizes: the rest of its column holds the unit. */
constexpr float ValueFieldInEms = 8.F;
/** @brief Width of the state column of a list of settings, in font sizes. */
constexpr float StateColumnInEms = 12.F;
/** @brief Padding above and under the row of a setting, in font sizes. */
constexpr float SettingRowPaddingInEms = 0.55F;
/** @brief Thickness of a thin bar, in font sizes. */
constexpr float ThinBarInEms = 0.25F;

/** @brief Middle of each action of the header drawn last (ViewActionCenter). */
std::vector<ImVec2> lastActionCenters;

/** @brief End of the visible part of an ImGui label: its "##identifier" suffix is not shown. */
char const* VisibleEnd(char const* label) noexcept
{
    char const* const marker = std::strstr(label, "##");
    return marker != nullptr ? marker : label + std::strlen(label);
}

/** @brief Width a button takes for `label`. */
float ButtonWidth(char const* label)
{
    return ImGui::CalcTextSize(label, VisibleEnd(label)).x + ImGui::GetStyle().FramePadding.x * 2.F;
}

/** @brief Width of the actions of a header, with its note and the spacing between them. */
float ActionsWidth(std::initializer_list<ViewAction> actions, char const* note)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float width = 0.F;
    if (note != nullptr)
    {
        width += ImGui::CalcTextSize(note).x + spacing;
    }
    for (ViewAction const& action : actions)
    {
        width += ButtonWidth(action.label) + spacing;
    }
    return std::max(0.F, width - spacing);
}

/** @brief One action of a header; true when clicked. */
bool DrawAction(ViewAction const& action)
{
    ImGui::BeginDisabled(!action.enabled);
    ImGui::PushStyleColor(ImGuiCol_Border, action.emphasized ? PrimaryAccent : FrameOutline);
    bool const pressed = ImGui::Button(action.label);
    ImGui::PopStyleColor();
    ImGui::EndDisabled();
    ItemTooltip(action.tooltip);
    return pressed && action.enabled;
}

/** @brief One line of faint text. */
void FaintLine(char const* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
}

} // namespace

bool BeginViewColumn(char const* id)
{
    float const scale = ImGui::GetFontSize() / StudioFontSize;
    float const width = std::min(ImGui::GetContentRegionAvail().x, ViewColumnWidth * scale);
    // The column takes the height of its content: the page around it scrolls, not the column.
    return ImGui::BeginChild(id, ImVec2(width, 0.F), ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoBackground);
}

void EndViewColumn()
{
    ImGui::EndChild();
}

std::optional<std::size_t> ViewHeader(char const* title, char const* purpose,
    std::initializer_list<ViewAction> actions, char const* note)
{
    float const lineStart = ImGui::GetCursorPosX();
    float const available = ImGui::GetContentRegionAvail().x;
    TitleText(title, ViewTitleScale);
    float const titleWidth = ImGui::GetItemRectSize().x;
    std::optional<std::size_t> clicked;
    lastActionCenters.clear();
    if (actions.size() != 0 || note != nullptr)
    {
        float const actionsWidth = ActionsWidth(actions, note);
        // Beside the title when both fit, under it on a narrow window.
        if (titleWidth + ImGui::GetStyle().ItemSpacing.x + actionsWidth <= available)
        {
            ImGui::SameLine(lineStart + available - actionsWidth);
        }
        if (note != nullptr)
        {
            ImGui::AlignTextToFramePadding();
            FaintLine(note);
            if (actions.size() != 0)
            {
                ImGui::SameLine();
            }
        }
        std::size_t index = 0;
        for (ViewAction const& action : actions)
        {
            if (index != 0)
            {
                ImGui::SameLine();
            }
            if (DrawAction(action))
            {
                clicked = index;
            }
            ImVec2 const minimum = ImGui::GetItemRectMin();
            ImVec2 const maximum = ImGui::GetItemRectMax();
            lastActionCenters.emplace_back((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
            ++index;
        }
    }
    if (purpose != nullptr && purpose[0] != '\0')
    {
        ImGui::PushTextWrapPos(lineStart + available * PurposeWidthShare);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TextUnformatted(purpose);
        ImGui::PopStyleColor();
        ImGui::PopTextWrapPos();
    }
    ImGui::Spacing();
    return clicked;
}

ImVec2 ViewActionCenter(std::size_t index)
{
    return index < lastActionCenters.size() ? lastActionCenters[index] : ImVec2(0.F, 0.F);
}

void SectionHeader(char const* title, char const* subtitle)
{
    ImGui::Spacing();
    TitleText(title);
    if (subtitle != nullptr && subtitle[0] != '\0')
    {
        ImGui::SameLine();
        FaintLine(subtitle);
    }
    ImGui::Separator();
}

void StatusLine(editor::Health health, char const* sentence, char const* detail)
{
    float const em = ImGui::GetFontSize();
    float const diameter = em * StatusDotInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    float const lineEnd = corner.x + ImGui::GetContentRegionAvail().x;
    ImGui::Dummy(ImVec2(diameter, em));
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + em * 0.5F),
        diameter * 0.5F, ImGui::GetColorU32(HealthColor(health)));
    ImGui::SameLine();
    float const textStart = ImGui::GetCursorPosX();
    ImGui::PushTextWrapPos(0.F);
    TitleText(sentence);
    ImGui::PopTextWrapPos();
    if (detail == nullptr || detail[0] == '\0')
    {
        return;
    }
    // The detail follows the sentence when it fits on its line; else it wraps under it.
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    bool const fits = ImGui::GetItemRectMax().x + spacing + ImGui::CalcTextSize(detail).x <= lineEnd;
    if (fits)
    {
        ImGui::SameLine();
    }
    else
    {
        ImGui::SetCursorPosX(textStart);
    }
    ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
    ImGui::PushTextWrapPos(0.F);
    ImGui::TextUnformatted(detail);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
}

bool BeginSettings(char const* id)
{
    float const em = ImGui::GetFontSize();
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(ImGui::GetStyle().CellPadding.x, em * SettingRowPaddingInEms));
    bool const open = ImGui::BeginTable(id, 3, ImGuiTableFlags_BordersInnerH);
    ImGui::PopStyleVar();
    if (!open)
    {
        return false;
    }
    ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, em * ValueColumnInEms);
    ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthFixed, em * StateColumnInEms);
    return true;
}

void EndSettings()
{
    ImGui::EndTable();
}

void SettingLabel(char const* label, char const* explanation)
{
    BeginSettingRow(label);
    SettingExplanation(explanation);
}

void BeginSettingRow(char const* label, bool flagged)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    // The name sits on the line of the value, whose widget has a frame.
    ImGui::AlignTextToFramePadding();
    if (flagged)
    {
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", label);
    }
    else
    {
        ImGui::TextUnformatted(label);
    }
}

void SettingExplanation(char const* explanation)
{
    if (explanation != nullptr && explanation[0] != '\0')
    {
        ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
        ImGui::TextWrapped("%s", explanation);
        ImGui::PopStyleColor();
    }
    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ValueFieldInEms);
}

void SettingUnit(char const* unit)
{
    ImGui::SameLine();
    FaintLine(unit);
}

bool SettingState(SettingMark mark, char const* note)
{
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    if (mark != SettingMark::Changed)
    {
        char const* const text = note != nullptr ? note : (mark == SettingMark::Default ? "default" : "");
        FaintLine(text);
        return false;
    }
    FaintLine(note != nullptr ? note : "changed");
    ImGui::SameLine(0.F, 0.F);
    FaintLine(" \xC2\xB7 ");
    ImGui::SameLine(0.F, 0.F);
    // Every row has its own Reset: the row keeps them apart.
    ImGui::PushID(ImGui::TableGetRowIndex());
    bool const reset = ImGui::TextLink("Reset");
    ImGui::PopID();
    return reset;
}

bool AdvancedSettingsLink(std::size_t count, bool& shown, char const* summary)
{
    std::string const label = shown ? std::string("Hide advanced settings###advanced-settings")
                                    : "Show " + std::to_string(count) + " advanced setting" + (count == 1 ? "" : "s")
                                          + "###advanced-settings";
    if (ImGui::TextLink(label.c_str()))
    {
        shown = !shown;
    }
    if (!shown && summary != nullptr && summary[0] != '\0')
    {
        ImGui::SameLine();
        PushMonoFont();
        ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextUnformatted(summary);
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
        PopMonoFont();
    }
    return shown;
}

void ThinBar(float fraction, float width)
{
    float const line = ImGui::GetTextLineHeight();
    float const thickness = ImGui::GetFontSize() * ThinBarInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    // The bar takes the height of a line of text and is centered on it.
    ImGui::Dummy(ImVec2(width, line));
    ImVec2 const start(corner.x, corner.y + (line - thickness) * 0.5F);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(start, ImVec2(start.x + width, start.y + thickness), ImGui::GetColorU32(FrameOutline),
        thickness * 0.5F);
    float const filled = width * std::clamp(fraction, 0.F, 1.F);
    if (filled > 0.F)
    {
        drawList.AddRectFilled(start, ImVec2(start.x + filled, start.y + thickness), ImGui::GetColorU32(PrimaryAccent),
            thickness * 0.5F);
    }
}

void RangeBar(float from, float to, float width)
{
    float const line = ImGui::GetTextLineHeight();
    float const thickness = ImGui::GetFontSize() * ThinBarInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, line));
    ImVec2 const start(corner.x, corner.y + (line - thickness) * 0.5F);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(start, ImVec2(start.x + width, start.y + thickness), ImGui::GetColorU32(FrameOutline),
        thickness * 0.5F);
    float const low = std::clamp(std::min(from, to), 0.F, 1.F);
    float const high = std::clamp(std::max(from, to), 0.F, 1.F);
    // A single value is still seen: its part is never thinner than the bar is thick.
    float const filled = std::max((high - low) * width, thickness);
    float const left = std::min(start.x + low * width, start.x + width - filled);
    drawList.AddRectFilled(ImVec2(left, start.y), ImVec2(left + filled, start.y + thickness),
        ImGui::GetColorU32(PrimaryAccent), thickness * 0.5F);
}

void FillInSentence::Place(float width)
{
    if (!started_)
    {
        started_ = true;
        return;
    }
    // After an item the cursor is at the start of the next line: the line ends where the
    // content region does.
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    float const space = ImGui::CalcTextSize(" ").x;
    if (ImGui::GetItemRectMax().x + space + width <= lineEnd)
    {
        ImGui::SameLine(0.F, space);
    }
}

void FillInSentence::Text(char const* text)
{
    char const* word = text;
    while (*word != '\0')
    {
        char const* end = std::strchr(word, ' ');
        if (end == nullptr)
        {
            end = word + std::strlen(word);
        }
        if (end != word)
        {
            Place(ImGui::CalcTextSize(word, end).x);
            // The words sit on the baseline of the fields of the sentence.
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(word, end);
        }
        word = *end == '\0' ? end : end + 1;
    }
}

bool FillInSentence::Number(char const* id, double& value, char const* format, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    PushMonoFont();
    bool const changed = ImGui::InputDouble(id, &value, 0., 0., format);
    PopMonoFont();
    return changed;
}

bool FillInSentence::Whole(char const* id, int& value, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    PushMonoFont();
    bool const changed = ImGui::InputInt(id, &value, 0, 0);
    PopMonoFont();
    return changed;
}

bool FillInSentence::Choice(char const* id, int& index, char const* const* labels, int count, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    return ImGui::Combo(id, &index, labels, count);
}

bool FillInSentence::Checkbox(char const* label, bool& value)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    Place(ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(label, VisibleEnd(label)).x);
    return ImGui::Checkbox(label, &value);
}

bool FillInSentence::Button(char const* label)
{
    Place(ButtonWidth(label));
    return ImGui::Button(label);
}

bool FillInSentence::Link(char const* label)
{
    Place(ImGui::CalcTextSize(label, VisibleEnd(label)).x);
    // The link sits on the baseline of the fields of the sentence.
    ImGui::AlignTextToFramePadding();
    return ImGui::TextLink(label);
}

} // namespace ppokit::studio
