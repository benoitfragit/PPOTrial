/**
 * @file PPOKit/studio/settings_form.cpp
 * @brief Drawing of a settings form (documented in the header).
 */
#include "settings_form.hpp"

#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

using editor::SettingsJson;
using editor::SettingsKind;
using Pointer = SettingsJson::json_pointer;

/** @brief Width of a number widget in a row of fields, in font sizes. */
constexpr float ValueWidthInEms = 11.F;
/** @brief Width of one number of a short list edited in place, in font sizes. */
constexpr float ListValueWidthInEms = 5.F;
/** @brief Width of a number widget in a table cell, in font sizes. */
constexpr float CellValueWidthInEms = 6.5F;
/** @brief Longest text shown whole in a row of fields and in a table cell, in bytes. */
constexpr std::size_t RowTextLimit = 240;
constexpr std::size_t CellTextLimit = 120;
/** @brief Longest summary of several values on one line of a table, in bytes; the column clips it. */
constexpr std::size_t SummaryTextLimit = 400;
/** @brief Longest text of a tooltip, in bytes. */
constexpr std::size_t TooltipTextLimit = 1500;
/** @brief Horizontal padding of the cells of a table of records, in font sizes. */
constexpr float RecordCellPaddingInEms = 0.5F;
/** @brief Room between a label and its value, in font sizes. */
constexpr float LabelGapInEms = 2.F;
/** @brief Widest label column, in font sizes; longer labels wrap. */
constexpr float MaximumLabelWidthInEms = 22.F;
/** @brief Background of the row of the current record: the primary accent, mostly transparent. */
constexpr ImVec4 CurrentRowTint{PrimaryAccent.x, PrimaryAccent.y, PrimaryAccent.z, 0.22F};

/** @brief One member of an object or an array, with the label it is shown under. */
struct Member final
{
    std::string label;
    Pointer pointer;
    SettingsJson const* value = nullptr;
};

/** @brief Draws one form; holds what every part of it needs. */
class FormDrawer final
{
public:
    FormDrawer(SettingsFormAccess* access, std::string const& currentRecord) noexcept
        : access_(access), currentRecord_(currentRecord)
    {
    }

    /** @brief Draws the whole form of `value`, found at `pointer` in its file. */
    void Draw(SettingsJson const& value, Pointer const& pointer);
    /** @brief Draws the widget of one setting alone: a plain value or a short list. */
    void DrawSetting(SettingsJson const& value, Pointer const& pointer) { DrawValue(value, pointer, false); }

private:
    /** @brief Draws a container: its plain members as rows, then its tables and groups. */
    void DrawContainer(SettingsJson const& container, Pointer const& pointer, int depth);
    /**
     * @brief Draws a plain value or a short list, with widgets where editing is allowed.
     * @param inTable True inside a table of records: one line, a narrow widget.
     */
    void DrawValue(SettingsJson const& value, Pointer const& pointer, bool inTable);
    std::vector<Member> MembersOf(SettingsJson const& container, Pointer const& pointer) const;
    /** @brief Draws members: the plain ones as rows, then the tables and groups. */
    void DrawMembers(std::vector<Member> const& members, int depth);
    void DrawFields(std::vector<Member> const& members);
    void DrawSection(Member const& member, int depth);
    void DrawRecords(SettingsJson const& collection, Pointer const& pointer, int depth);
    void DrawRecordCell(SettingsJson const& record, std::string const& column, Pointer const& pointer);
    /**
     * @brief Under a table, forms of what its cells cannot hold: the fields of the records that
     *        are summed up there and may be edited, or that a summary only counts.
     */
    void DrawDetails(SettingsJson const& collection, editor::RecordTable const& table, Pointer const& pointer,
        int depth);
    bool CanEdit(Pointer const& pointer) const;
    /** @brief True when a value at or under `pointer` may be edited. */
    bool HoldsEditable(SettingsJson const& value, Pointer const& pointer) const;
    /** @brief Widget of one editable number or switch; false when the value has no widget. */
    bool DrawWidget(SettingsJson const& value, Pointer const& pointer, float width);

    SettingsFormAccess* access_;
    std::string const& currentRecord_;
};

/** @brief "Stages (7)": the caption of a table or a group, with its number of entries. */
std::string SectionTitle(std::string const& label, SettingsJson const& value)
{
    return label + " (" + std::to_string(value.size()) + ")";
}

/** @brief Label of an element of an array: its position, and its name when it has one. */
std::string ElementLabel(std::size_t index, SettingsJson const& element)
{
    std::string label = std::to_string(index + 1);
    if (element.is_object())
    {
        for (char const* field : {"name", "id"})
        {
            auto const found = element.find(field);
            if (found != element.end() && found->is_string())
            {
                return label + "  " + found->get<std::string>();
            }
        }
    }
    return label;
}

/** @brief One line of muted text. */
void DrawMuted(std::string const& text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, studio::MutedText);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopStyleColor();
}

/** @brief Several values summed up on one muted line of a table; the whole text is in the tooltip. */
void DrawSummary(std::string const& summary)
{
    DrawMuted(editor::ShortenText(summary, SummaryTextLimit));
    ItemTooltip(editor::ShortenText(summary, TooltipTextLimit).c_str());
}

std::vector<Member> FormDrawer::MembersOf(SettingsJson const& container, Pointer const& pointer) const
{
    std::vector<Member> members;
    members.reserve(container.size());
    std::size_t index = 0;
    for (auto const& item : container.items())
    {
        std::string label = container.is_array() ? ElementLabel(index, item.value()) : editor::FieldCaption(item.key());
        members.push_back(Member{std::move(label), pointer / item.key(), &item.value()});
        ++index;
    }
    return members;
}

bool FormDrawer::CanEdit(Pointer const& pointer) const
{
    return access_ != nullptr && access_->CanEdit(pointer.to_string());
}

bool FormDrawer::HoldsEditable(SettingsJson const& value, Pointer const& pointer) const
{
    if (access_ == nullptr)
    {
        return false;
    }
    if (!value.is_structured())
    {
        return CanEdit(pointer);
    }
    for (auto const& item : value.items())
    {
        if (HoldsEditable(item.value(), pointer / item.key()))
        {
            return true;
        }
    }
    return false;
}

bool FormDrawer::DrawWidget(SettingsJson const& value, Pointer const& pointer, float width)
{
    if (!(value.is_boolean() || value.is_number()) || !CanEdit(pointer))
    {
        return false;
    }
    std::string const path = pointer.to_string();
    ImGui::PushID(path.c_str());
    ImGui::SetNextItemWidth(width);
    if (value.is_boolean())
    {
        bool edited = value.get<bool>();
        if (ImGui::Checkbox("##value", &edited))
        {
            access_->Set(path, edited);
        }
    }
    else if (value.is_number_unsigned())
    {
        std::uint64_t edited = value.get<std::uint64_t>();
        if (ImGui::InputScalar("##value", ImGuiDataType_U64, &edited))
        {
            access_->Set(path, edited);
        }
    }
    else if (value.is_number_integer())
    {
        std::int64_t edited = value.get<std::int64_t>();
        if (ImGui::InputScalar("##value", ImGuiDataType_S64, &edited))
        {
            access_->Set(path, edited);
        }
    }
    else
    {
        double edited = value.get<double>();
        if (ImGui::InputDouble("##value", &edited, 0., 0., "%.10g"))
        {
            access_->Set(path, edited);
        }
    }
    ImGui::PopID();
    return true;
}

/** @brief Read-only text of a value: wrapped in a row of fields, on one line in a table. */
void DrawText(SettingsJson const& value, bool inTable)
{
    std::string const text = editor::CompactValue(value);
    // An environment may store a serialized random generator: thousands of characters.
    std::string const shown = editor::ShortenText(text, inTable ? CellTextLimit : RowTextLimit);
    if (inTable)
    {
        // A table sizes its columns from their content, which wrapped text does not report.
        ImGui::TextUnformatted(shown.c_str());
    }
    else
    {
        ImGui::TextWrapped("%s", shown.c_str());
    }
    if (shown.size() != text.size() || (inTable && value.is_string()))
    {
        ItemTooltip(editor::ShortenText(text, TooltipTextLimit).c_str());
    }
}

void FormDrawer::DrawValue(SettingsJson const& value, Pointer const& pointer, bool inTable)
{
    float const em = ImGui::GetFontSize();
    if (!value.is_structured())
    {
        if (!DrawWidget(value, pointer, em * (inTable ? CellValueWidthInEms : ValueWidthInEms)))
        {
            DrawText(value, inTable);
        }
        return;
    }
    // A short list of numbers (a range, a position) is edited in place, value by value.
    bool const inlineList = value.is_array() && value.size() <= editor::MaximumInlineValues
        && HoldsEditable(value, pointer);
    if (!inlineList)
    {
        DrawText(value, inTable);
        return;
    }
    for (std::size_t index = 0; index < value.size(); ++index)
    {
        if (index > 0)
        {
            ImGui::SameLine();
        }
        if (!DrawWidget(value[index], pointer / index, em * ListValueWidthInEms))
        {
            ImGui::TextUnformatted(editor::CompactValue(value[index]).c_str());
        }
    }
}

void FormDrawer::DrawFields(std::vector<Member> const& members)
{
    float labelWidth = 0.F;
    for (Member const& member : members)
    {
        labelWidth = std::max(labelWidth, ImGui::CalcTextSize(member.label.c_str()).x);
    }
    float const em = ImGui::GetFontSize();
    labelWidth = std::min(labelWidth + em * LabelGapInEms, em * MaximumLabelWidthInEms);
    if (!ImGui::BeginTable("##fields", 2, ImGuiTableFlags_RowBg))
    {
        return;
    }
    ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthFixed, labelWidth);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
    for (Member const& member : members)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        ImGui::TextWrapped("%s", member.label.c_str());
        // The tooltip says where the value is in the file.
        ItemTooltip(member.pointer.to_string().c_str());
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        DrawValue(*member.value, member.pointer, false);
    }
    ImGui::EndTable();
}

void FormDrawer::DrawRecordCell(SettingsJson const& record, std::string const& column, Pointer const& pointer)
{
    auto const field = record.find(column);
    if (field == record.end())
    {
        DrawMuted("-");
        return;
    }
    if (editor::KindOf(*field) == SettingsKind::Field)
    {
        DrawValue(*field, pointer / column, true);
        return;
    }
    DrawSummary(editor::CompactValue(*field));
}

void FormDrawer::DrawRecords(SettingsJson const& collection, Pointer const& pointer, int depth)
{
    editor::RecordTable const table = editor::LayOutRecords(collection);
    std::optional<std::size_t> const current = currentRecord_.empty()
        ? std::nullopt : editor::RecordNamed(collection, currentRecord_);
    int const columns = static_cast<int>(table.columns.size()) + (table.keyed ? 1 : 0) + (table.others ? 1 : 0);
    // With a column of other settings, the field columns take the width of their content and
    // that column the rest; else the columns share the width.
    ImGuiTableFlags const sizing = table.others ? ImGuiTableFlags_SizingFixedFit : ImGuiTableFlags_SizingStretchProp;
    float const em = ImGui::GetFontSize();
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(em * RecordCellPaddingInEms, ImGui::GetStyle().CellPadding.y));
    bool const open = ImGui::BeginTable("##records", columns, ImGuiTableFlags_RowBg | sizing);
    ImGui::PopStyleVar();
    if (open)
    {
        if (table.keyed)
        {
            ImGui::TableSetupColumn("Name##record-key");
        }
        for (std::string const& column : table.columns)
        {
            // The key keeps two fields with the same caption apart.
            ImGui::TableSetupColumn((editor::FieldCaption(column) + "##" + column).c_str());
        }
        if (table.others)
        {
            ImGui::TableSetupColumn("Other settings##record-others", ImGuiTableColumnFlags_WidthStretch);
        }
        ImGui::TableHeadersRow();
        for (std::size_t row = 0; row < table.rows.size(); ++row)
        {
            Pointer const recordPointer = pointer / table.rows[row];
            SettingsJson const& record = collection.at(Pointer() / table.rows[row]);
            ImGui::TableNextRow();
            if (current == row)
            {
                ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, ImGui::GetColorU32(CurrentRowTint));
            }
            ImGui::PushID(static_cast<int>(row));
            if (table.keyed)
            {
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(table.rows[row].c_str());
            }
            for (std::string const& column : table.columns)
            {
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                DrawRecordCell(record, column, recordPointer);
            }
            if (table.others)
            {
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                DrawSummary(editor::OtherFields(record, table));
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    DrawDetails(collection, table, pointer, depth);
}

void FormDrawer::DrawDetails(SettingsJson const& collection, editor::RecordTable const& table,
    Pointer const& pointer, int depth)
{
    for (std::size_t row = 0; row < table.rows.size(); ++row)
    {
        Pointer const recordPointer = pointer / table.rows[row];
        SettingsJson const& record = collection.at(Pointer() / table.rows[row]);
        std::string const rowLabel = table.keyed ? table.rows[row] : ElementLabel(row, record);
        std::vector<Member> others;
        for (auto const& field : record.items())
        {
            Pointer const fieldPointer = recordPointer / field.key();
            bool const hasColumn = std::find(table.columns.begin(), table.columns.end(), field.key()) != table.columns.end();
            bool const editedInCell = hasColumn && editor::KindOf(field.value()) == SettingsKind::Field;
            bool const saidInCell = editor::SummaryIsComplete(field.value()) && !HoldsEditable(field.value(), fieldPointer);
            if (editedInCell || saidInCell)
            {
                continue;
            }
            Member member{editor::FieldCaption(field.key()), fieldPointer, &field.value()};
            if (hasColumn)
            {
                member.label = rowLabel + ": " + member.label;
                DrawSection(member, depth + 1);
            }
            else
            {
                others.push_back(std::move(member));
            }
        }
        if (others.empty())
        {
            continue;
        }
        std::string const title = rowLabel + ": other settings###" + recordPointer.to_string() + "/others";
        if (ImGui::TreeNodeEx(title.c_str(), ImGuiTreeNodeFlags_SpanAvailWidth))
        {
            DrawMembers(others, depth + 1);
            ImGui::TreePop();
        }
    }
}

void FormDrawer::DrawSection(Member const& member, int depth)
{
    std::string const path = member.pointer.to_string();
    std::string const title = SectionTitle(member.label, *member.value) + "###" + path;
    // Top-level sections look like the groups of the Training page; nested ones are indented.
    bool const open = depth == 0 ? ImGui::CollapsingHeader(title.c_str(), ImGuiTreeNodeFlags_DefaultOpen)
                                 : ImGui::TreeNodeEx(title.c_str(), ImGuiTreeNodeFlags_SpanAvailWidth);
    ItemTooltip(path.c_str());
    if (!open)
    {
        return;
    }
    ImGui::PushID(path.c_str());
    if (editor::KindOf(*member.value) == SettingsKind::Records)
    {
        DrawRecords(*member.value, member.pointer, depth);
    }
    else
    {
        DrawContainer(*member.value, member.pointer, depth + 1);
    }
    ImGui::PopID();
    if (depth != 0)
    {
        ImGui::TreePop();
    }
}

void FormDrawer::Draw(SettingsJson const& value, Pointer const& pointer)
{
    // The root has no title of its own: the page already names the file.
    switch (editor::KindOf(value))
    {
    case SettingsKind::Field:
        DrawValue(value, pointer, false);
        break;
    case SettingsKind::Records:
        DrawRecords(value, pointer, 0);
        break;
    case SettingsKind::Group:
        DrawContainer(value, pointer, 0);
        break;
    }
}

void FormDrawer::DrawContainer(SettingsJson const& container, Pointer const& pointer, int depth)
{
    DrawMembers(MembersOf(container, pointer), depth);
}

void FormDrawer::DrawMembers(std::vector<Member> const& members, int depth)
{
    std::vector<Member> fields;
    for (Member const& member : members)
    {
        if (editor::KindOf(*member.value) == SettingsKind::Field)
        {
            fields.push_back(member);
        }
    }
    if (!fields.empty())
    {
        DrawFields(fields);
    }
    for (Member const& member : members)
    {
        if (editor::KindOf(*member.value) != SettingsKind::Field)
        {
            DrawSection(member, depth);
        }
    }
}

} // namespace

void DrawSettingsForm(SettingsJson const& value, SettingsJson::json_pointer const& pointer,
    SettingsFormAccess* access, std::string const& currentRecord)
{
    FormDrawer drawer(access, currentRecord);
    ImGui::PushID(pointer.to_string().c_str());
    drawer.Draw(value, pointer);
    ImGui::PopID();
}

namespace {

/** @brief True when a value at or under `pointer` may be edited. */
bool HoldsEditable(SettingsJson const& value, Pointer const& pointer, SettingsFormAccess const& access)
{
    if (!value.is_structured())
    {
        return access.CanEdit(pointer.to_string());
    }
    for (auto const& item : value.items())
    {
        if (HoldsEditable(item.value(), pointer / item.key(), access))
        {
            return true;
        }
    }
    return false;
}

/** @brief True for a short list of plain values, shown and edited on one row. */
bool IsInlineList(SettingsJson const& value)
{
    if (!value.is_array() || value.empty() || value.size() > editor::MaximumInlineValues)
    {
        return false;
    }
    for (SettingsJson const& element : value)
    {
        if (!editor::IsPlainValue(element))
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief Collects the editable values of the object at `pointer`, then of the objects it holds.
 * @param title Name of the object as shown.
 * @param path Names of the objects that hold it, outermost first.
 */
void CollectEditable(SettingsJson const& object, Pointer const& pointer, std::string const& title, std::string const& path,
    SettingsFormAccess const& access, EditableLayout& layout)
{
    EditableGroup group{title, path, {}};
    for (auto const& item : object.items())
    {
        Pointer const member = pointer / item.key();
        bool const row = editor::IsPlainValue(item.value()) || IsInlineList(item.value());
        if (row && HoldsEditable(item.value(), member, access))
        {
            group.settings.push_back({member.to_string(), editor::FieldCaption(item.key())});
        }
    }
    if (!group.settings.empty())
    {
        layout.groups.push_back(std::move(group));
    }
    // The objects it holds follow, each a group of its own; a table of records keeps its form.
    std::string const inner = path.empty() ? title : path + " / " + title;
    for (auto const& item : object.items())
    {
        Pointer const member = pointer / item.key();
        if (item.value().is_object())
        {
            CollectEditable(item.value(), member, editor::FieldCaption(item.key()), pointer.empty() ? std::string() : inner,
                access, layout);
        }
        else if (item.value().is_array() && !IsInlineList(item.value()) && HoldsEditable(item.value(), member, access))
        {
            layout.tables.push_back({member.to_string(), editor::FieldCaption(item.key())});
        }
    }
}

} // namespace

EditableLayout LayOutEditable(SettingsJson const& document, SettingsFormAccess const& access)
{
    EditableLayout layout;
    if (document.is_object())
    {
        CollectEditable(document, Pointer{}, "General", {}, access, layout);
    }
    return layout;
}

void DrawEditableSetting(SettingsJson const& document, std::string const& pointer, SettingsFormAccess& access)
{
    Pointer const where(pointer);
    std::string const noCurrentRecord;
    FormDrawer drawer(&access, noCurrentRecord);
    drawer.DrawSetting(document.at(where), where);
}

} // namespace ppokit::studio
