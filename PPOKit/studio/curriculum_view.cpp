/**
 * @file PPOKit/studio/curriculum_view.cpp
 * @brief Drawing of the curriculum editor.
 */
#include "curriculum_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/settings_layout.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::SamplerKind;
using schema::ParameterType;
using schema::ScenarioParameter;

constexpr float PreviewPlotHeight = 150.F;
/** @brief Width of the bar that locates a draw within the limits of its setting. */
constexpr float LimitsBarInEms = 9.F;
/** @brief A stage name: letters, digits and '_', as train.json requires. */
constexpr std::size_t StageNameCapacity = 64;

constexpr std::array<SamplerKind, 5> Kinds{SamplerKind::TaskDefault, SamplerKind::Fixed, SamplerKind::Uniform,
    SamplerKind::Normal, SamplerKind::Choice};

/** @brief How a stage draws a setting, as the "Drawn as" column says it. */
char const* KindName(SamplerKind kind) noexcept
{
    switch (kind)
    {
    case SamplerKind::TaskDefault:
        return "default";
    case SamplerKind::Fixed:
        return "fixed";
    case SamplerKind::Uniform:
        return "between";
    case SamplerKind::Normal:
        return "around";
    case SamplerKind::Choice:
        return "one of";
    }
    return "";
}

char const* KindHelp(SamplerKind kind) noexcept
{
    switch (kind)
    {
    case SamplerKind::TaskDefault:
        return "Not written in the stage: the default of task.json applies.";
    case SamplerKind::Fixed:
        return "The same value in every episode of the stage.";
    case SamplerKind::Uniform:
        return "Any value between low and high, all equally likely (whole numbers for int parameters).";
    case SamplerKind::Normal:
        return "Values around a mean, with a spread; draws are kept inside the parameter's range.";
    case SamplerKind::Choice:
        return "One of a few values, each with a weight: weight 3 is three times as likely as weight 1.";
    }
    return "";
}

/** @brief "float in [0, 25], default 0", for the parameter tooltip. */
std::string Describe(ScenarioParameter const& parameter)
{
    char text[160];
    switch (parameter.type)
    {
    case ParameterType::Bool:
        return "true or false";
    case ParameterType::Enum:
    {
        std::string values = "one of:";
        for (std::string const& value : parameter.values)
        {
            values += " " + value;
        }
        return values;
    }
    case ParameterType::Int:
        std::snprintf(text, sizeof(text), "whole number in [%g, %g]", parameter.minimum, parameter.maximum);
        return text;
    case ParameterType::Float:
        std::snprintf(text, sizeof(text), "number in [%g, %g]", parameter.minimum, parameter.maximum);
        return text;
    }
    return {};
}

/** @brief One value of the parameter, with the widget of its type; true when changed. */
bool ValueWidget(char const* id, ScenarioParameter const& parameter, double& value)
{
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 8.F);
    switch (parameter.type)
    {
    case ParameterType::Bool:
    {
        bool checked = value != 0.0;
        bool const changed = ImGui::Checkbox(id, &checked);
        value = checked ? 1.0 : 0.0;
        return changed;
    }
    case ParameterType::Enum:
    {
        int index = static_cast<int>(value);
        bool changed = false;
        std::string const& current = parameter.values.at(static_cast<std::size_t>(index));
        if (ImGui::BeginCombo(id, current.c_str()))
        {
            for (std::size_t option = 0; option < parameter.values.size(); ++option)
            {
                if (ImGui::Selectable(parameter.values[option].c_str(), static_cast<int>(option) == index))
                {
                    value = static_cast<double>(option);
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }
        return changed;
    }
    case ParameterType::Int:
    {
        double const one = 1.0;
        bool const changed = ImGui::InputScalar(id, ImGuiDataType_Double, &value, &one, nullptr, "%.0f");
        value = std::clamp(std::round(value), parameter.minimum, parameter.maximum);
        return changed;
    }
    case ParameterType::Float:
    {
        float const speed = static_cast<float>(std::max(parameter.maximum - parameter.minimum, 1e-6) / 500.0);
        return ImGui::DragScalar(id, ImGuiDataType_Double, &value, speed, &parameter.minimum, &parameter.maximum,
            "%.4g", ImGuiSliderFlags_AlwaysClamp);
    }
    }
    return false;
}

/** @brief Stage name for a new stage: "stage_N" not used yet. */
std::string FreshStageName(editor::EditableCurriculum const& curriculum)
{
    for (std::size_t number = curriculum.stages.size() + 1;; ++number)
    {
        std::string const name = "stage_" + std::to_string(number);
        bool const used = std::any_of(curriculum.stages.begin(), curriculum.stages.end(),
            [&name](editor::EditableStage const& stage) { return stage.name == name; });
        if (!used)
        {
            return name;
        }
    }
}

/** @brief Name of a scenario setting as shown: "start_distance" reads "Start distance". */
std::string SettingName(ScenarioParameter const& parameter)
{
    return editor::FieldCaption(parameter.name);
}

/** @brief Lowest and highest value a stage may draw for a setting, whatever its rule. */
std::pair<double, double> DrawnRange(ScenarioParameter const& parameter, editor::EditableSampler const& sampler)
{
    switch (sampler.kind)
    {
    case SamplerKind::TaskDefault:
        return {*parameter.defaultValue, *parameter.defaultValue};
    case SamplerKind::Fixed:
        return {sampler.value, sampler.value};
    case SamplerKind::Uniform:
        return {sampler.low, sampler.high};
    case SamplerKind::Normal:
        // Nearly every draw is within two deviations of the mean.
        return {sampler.mean - 2.0 * sampler.deviation, sampler.mean + 2.0 * sampler.deviation};
    case SamplerKind::Choice:
    {
        if (sampler.choices.empty())
        {
            return {parameter.minimum, parameter.minimum};
        }
        auto const [lowest, highest] = std::minmax_element(sampler.choices.begin(), sampler.choices.end(),
            [](schema::WeightedValue const& left, schema::WeightedValue const& right) { return left.value < right.value; });
        return {lowest->value, highest->value};
    }
    }
    return {parameter.minimum, parameter.maximum};
}

/** @brief The bar of the "Within its limits" column; nothing for a switch or a list of names. */
void DrawLimits(ScenarioParameter const& parameter, editor::EditableSampler const& sampler)
{
    bool const numeric = parameter.type == ParameterType::Float || parameter.type == ParameterType::Int;
    double const span = parameter.maximum - parameter.minimum;
    if (!numeric || !(span > 0.0))
    {
        return;
    }
    std::pair<double, double> const range = DrawnRange(parameter, sampler);
    // The bar sits on the line of the fields of its row.
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ImGui::GetStyle().FramePadding.y);
    RangeBar(static_cast<float>((range.first - parameter.minimum) / span),
        static_cast<float>((range.second - parameter.minimum) / span), ImGui::GetFontSize() * LimitsBarInEms);
    ItemTooltip(Describe(parameter).c_str());
}

/** @brief Middle of the item just drawn. */
ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/** @brief True when the next item of `width` still fits on the line of the last one. */
bool FitsOnTheLine(float width)
{
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    return ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= lineEnd;
}

} // namespace

void CurriculumView::Draw()
{
    if (!document_.Task())
    {
        MutedWrapped("A valid task is required to edit curriculum stages: the scenario settings come from task.json.");
        return;
    }
    DrawSwitch();
    if (!document_.Curriculum())
    {
        DrawExplanation();
        return;
    }
    DrawStatus();
    // Each section edits a fresh copy: an edit of one is never undone by a stale copy of another.
    DrawStages();
    selected_ = std::min(selected_, document_.Curriculum()->stages.size() - 1);
    DrawPromotion();
    DrawStage();
    if (document_.Curriculum() && previewShown_)
    {
        selected_ = std::min(selected_, document_.Curriculum()->stages.size() - 1);
        DrawPreview();
    }
    activeLastFrame_ = ImGui::IsAnyItemActive();
}

bool CurriculumView::Continuing() const noexcept
{
    // The same widget held since the last frame: a drag or a typing goes on.
    return activeLastFrame_ && ImGui::IsAnyItemActive();
}

void CurriculumView::SetUsed(bool used)
{
    if (used == document_.Curriculum().has_value())
    {
        return;
    }
    if (!used)
    {
        setAside_ = *document_.Curriculum();
        document_.SetCurriculum(std::nullopt);
        return;
    }
    editor::EditableCurriculum curriculum;
    if (setAside_)
    {
        curriculum = *setAside_;
    }
    else
    {
        curriculum.stages.push_back(editor::NewStage(*document_.Task(), "start"));
        selected_ = 0;
    }
    document_.SetCurriculum(std::move(curriculum));
}

void CurriculumView::DrawSwitch()
{
    bool used = document_.Curriculum().has_value();
    bool const nothingToVary = document_.Task()->scenario.empty();
    ImGui::BeginDisabled(nothingToVary && !used);
    if (ImGui::Checkbox("Use a curriculum", &used))
    {
        SetUsed(used);
    }
    hotspots_.use = ItemCenter();
    ImGui::EndDisabled();
    ItemTooltip("On: training goes through the stages below, from easy to hard.\n"
                "Off: every episode uses the defaults of the scenario settings, and the stages leave the file "
                "at the next Save (Ctrl+Z brings them back).");
    ImGui::Spacing();
}

void CurriculumView::DrawExplanation()
{
    MutedWrapped("Without a curriculum, every episode uses the defaults of the scenario settings. A curriculum "
                 "trains on easy scenarios first, then harder ones: each stage says how to draw the scenario "
                 "settings, and training moves to the next stage once the success rate over a window of episodes "
                 "reaches a threshold.");
    if (document_.Task()->scenario.empty())
    {
        MutedWrapped("This task declares no scenario setting (\"scenario\" in task.json): there is nothing to vary.");
    }
}

void CurriculumView::DrawStatus()
{
    if (document_.Text() != checkedText_)
    {
        checkedText_ = document_.Text();
        problem_ = document_.CurriculumProblem();
    }
    if (!problem_.empty())
    {
        StatusLine(editor::Health::Watch, "Training would refuse this curriculum.", problem_.c_str());
        ImGui::Spacing();
    }
}

void CurriculumView::DrawStages()
{
    editor::EditableCurriculum curriculum = *document_.Curriculum();
    ImGuiStyle const& style = ImGui::GetStyle();
    char const* const arrow = "\xE2\x86\x92";
    float const arrowWidth = ImGui::CalcTextSize(arrow).x;
    for (std::size_t stage = 0; stage < curriculum.stages.size(); ++stage)
    {
        std::string const label = std::to_string(stage + 1) + "  " + curriculum.stages[stage].name + "###stage-"
            + std::to_string(stage);
        float const width = ImGui::CalcTextSize(label.c_str(), nullptr, true).x + style.FramePadding.x * 2.F;
        if (stage > 0)
        {
            // The arrow stays with the stage it leads to: both go to the next line together.
            if (FitsOnTheLine(arrowWidth + style.ItemSpacing.x + width))
            {
                ImGui::SameLine();
            }
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(FaintText, "%s", arrow);
            ImGui::SameLine();
        }
        if (ToggleChip(label.c_str(), stage == selected_, nullptr))
        {
            selected_ = stage;
        }
        if (stage == 0)
        {
            hotspots_.firstStage = ItemCenter();
        }
    }
    char const* const add = "+ Add stage";
    if (FitsOnTheLine(ImGui::CalcTextSize(add).x + style.FramePadding.x * 2.F))
    {
        ImGui::SameLine();
    }
    if (ImGui::Button(add))
    {
        curriculum.stages.push_back(editor::NewStage(*document_.Task(), FreshStageName(curriculum)));
        selected_ = curriculum.stages.size() - 1;
        Commit(curriculum);
    }
    hotspots_.addStage = ItemCenter();
    ItemTooltip("A new last stage, with every scenario setting at its default. "
                "\"Duplicate stage\" starts from the selected stage instead.");
    ImGui::Spacing();
}

void CurriculumView::DrawPromotion()
{
    editor::EditableCurriculum curriculum = *document_.Curriculum();
    bool changed = false;
    FillInSentence sentence;
    sentence.Text("Move to the next stage when success reaches");
    double promote = curriculum.promoteAt * 100.0;
    if (sentence.Number("##promote-at", promote, "%.0f", 3.5F))
    {
        curriculum.promoteAt = std::clamp(promote, 0.0, 100.0) / 100.0;
        changed = true;
    }
    ItemTooltip("Success rate over a full window that moves training to the next stage. 70 to 90 % is "
                "usual; too low and harder stages come before the policy is ready.");
    sentence.Text("% over the last");
    int window = static_cast<int>(curriculum.window);
    if (sentence.Whole("##window", window, 4.5F))
    {
        curriculum.window = static_cast<std::size_t>(std::max(window, 1));
        changed = true;
    }
    ItemTooltip("Episodes of the current stage over which the success rate is measured. Larger windows "
                "promote later but more surely. A stage can set its own.");
    sentence.Text("episodes. Keep");
    double rehearse = curriculum.rehearse * 100.0;
    if (sentence.Number("##rehearse", rehearse, "%.0f", 3.5F))
    {
        curriculum.rehearse = std::clamp(rehearse, 0.0, 50.0) / 100.0;
        changed = true;
    }
    ItemTooltip("Share of episodes that replay an earlier stage, so that the policy does not forget it. "
                "They never count for promotion. 5 to 20 % is usual.");
    sentence.Text("% of episodes from earlier stages so they are not forgotten.");
    if (changed)
    {
        document_.SetCurriculum(std::move(curriculum), Continuing());
    }
}

void CurriculumView::DrawStage()
{
    editor::EditableCurriculum curriculum = *document_.Curriculum();
    editor::EditableStage& edited = curriculum.stages[selected_];
    bool changed = false;
    std::string const title = "Stage " + std::to_string(selected_ + 1) + " \xC2\xB7 " + edited.name;
    SectionHeader(title.c_str(), allShown_ ? "every scenario setting" : "what changes in this stage");

    std::array<char, StageNameCapacity> name{};
    std::snprintf(name.data(), name.size(), "%s", edited.name.c_str());
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "Name");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12.F);
    if (ImGui::InputText("##stage-name", name.data(), name.size()))
    {
        edited.name = name.data();
        changed = true;
    }
    ItemTooltip("Letters, digits and _ (it names the stage in logs and checkpoints).");
    changed = DrawOwnRule(edited, curriculum) || changed;

    schema::TaskSchema const& task = *document_.Task();
    std::size_t kept = 0;
    for (editor::EditableSampler const& sampler : edited.samplers)
    {
        kept += sampler.kind == SamplerKind::TaskDefault ? 1U : 0U;
    }
    bool const anyRow = allShown_ || kept < task.scenario.size();
    if (anyRow && ImGui::BeginTable("##settings", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Scenario setting", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::TableSetupColumn("Drawn as", ImGuiTableColumnFlags_WidthStretch, 2.F);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 5.F);
        ImGui::TableSetupColumn("Within its limits", ImGuiTableColumnFlags_WidthStretch, 2.5F);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        for (std::size_t index = 0; index < task.scenario.size(); ++index)
        {
            if (!allShown_ && edited.samplers[index].kind == SamplerKind::TaskDefault)
            {
                continue;
            }
            ImGui::PushID(static_cast<int>(index));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(SettingName(task.scenario[index]).c_str());
            ItemTooltip((task.scenario[index].name + ": " + Describe(task.scenario[index])).c_str());
            changed = DrawSampler(task.scenario[index], edited.samplers[index]) || changed;
            ImGui::TableNextColumn();
            DrawLimits(task.scenario[index], edited.samplers[index]);
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (changed)
    {
        document_.SetCurriculum(std::move(curriculum), Continuing());
    }
    DrawOthers(kept);
    DrawStageActions();
}

bool CurriculumView::DrawOwnRule(editor::EditableStage& stage, editor::EditableCurriculum const& curriculum)
{
    bool changed = false;
    bool ownWindow = stage.window.has_value();
    if (ImGui::Checkbox("Own window", &ownWindow))
    {
        stage.window = ownWindow ? std::optional<std::size_t>(curriculum.window) : std::nullopt;
        changed = true;
    }
    ItemTooltip("This stage measures its success over its own number of episodes");
    if (stage.window)
    {
        ImGui::SameLine();
        int window = static_cast<int>(*stage.window);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4.5F);
        PushMonoFont();
        if (ImGui::InputInt("##stage-window", &window, 0, 0))
        {
            stage.window = static_cast<std::size_t>(std::max(window, 1));
            changed = true;
        }
        PopMonoFont();
        SettingUnit("episodes");
    }
    ImGui::SameLine(0.F, ImGui::GetFontSize() * 1.5F);
    bool ownRate = stage.promoteAt.has_value();
    if (ImGui::Checkbox("Own threshold", &ownRate))
    {
        stage.promoteAt = ownRate ? std::optional<double>(curriculum.promoteAt) : std::nullopt;
        changed = true;
    }
    ItemTooltip("This stage promotes at its own success rate");
    if (stage.promoteAt)
    {
        ImGui::SameLine();
        double rate = *stage.promoteAt * 100.0;
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 3.5F);
        PushMonoFont();
        if (ImGui::InputDouble("##stage-rate", &rate, 0.0, 0.0, "%.0f"))
        {
            stage.promoteAt = std::clamp(rate, 0.0, 100.0) / 100.0;
            changed = true;
        }
        PopMonoFont();
        SettingUnit("% success");
    }
    ImGui::Spacing();
    return changed;
}

void CurriculumView::DrawOthers(std::size_t kept)
{
    std::size_t const settings = document_.Task()->scenario.size();
    if (allShown_)
    {
        if (ImGui::TextLink("Show only what changes"))
        {
            allShown_ = false;
        }
        return;
    }
    if (kept == 0)
    {
        return;
    }
    std::string sentence = kept == settings && settings > 1 ? "The " + std::to_string(kept) + " scenario settings keep"
        : std::to_string(kept) + (kept == 1 ? " other setting keeps" : " other settings keep");
    if (kept == settings && settings == 1)
    {
        sentence = "The scenario setting keeps";
    }
    sentence += kept == 1 ? " its default value." : " their default value.";
    ImGui::TextColored(MutedText, "%s", sentence.c_str());
    ItemTooltip("Not written in the stage: the default of task.json applies.");
    ImGui::SameLine();
    if (ImGui::TextLink("Show all"))
    {
        allShown_ = true;
    }
    hotspots_.showAll = ItemCenter();
}

void CurriculumView::DrawStageActions()
{
    editor::EditableCurriculum curriculum = *document_.Curriculum();
    ImGui::Spacing();
    if (ImGui::Button(previewShown_ ? "Hide the preview" : "Preview 2 000 scenarios"))
    {
        previewShown_ = !previewShown_;
    }
    ItemTooltip("Scenarios drawn from this stage by the curriculum engine itself, as histograms.");
    ImGui::SameLine();
    if (ImGui::Button("Duplicate stage"))
    {
        // The next stage is usually a harder variant of this one.
        editor::EditableStage copy = curriculum.stages[selected_];
        copy.name = FreshStageName(curriculum);
        curriculum.stages.insert(curriculum.stages.begin() + static_cast<std::ptrdiff_t>(selected_ + 1), std::move(copy));
        ++selected_;
        Commit(curriculum);
        return;
    }
    ItemTooltip("A copy of this stage, right after it");
    ImGui::SameLine();
    ImGui::BeginDisabled(selected_ == 0);
    if (ImGui::Button("Move earlier"))
    {
        std::swap(curriculum.stages[selected_], curriculum.stages[selected_ - 1]);
        --selected_;
        Commit(curriculum);
        ImGui::EndDisabled();
        return;
    }
    ImGui::EndDisabled();
    ItemTooltip("Train this stage earlier");
    ImGui::SameLine();
    ImGui::BeginDisabled(selected_ + 1 >= curriculum.stages.size());
    if (ImGui::Button("Move later"))
    {
        std::swap(curriculum.stages[selected_], curriculum.stages[selected_ + 1]);
        ++selected_;
        Commit(curriculum);
        ImGui::EndDisabled();
        return;
    }
    ImGui::EndDisabled();
    ItemTooltip("Train this stage later");
    ImGui::SameLine();
    ImGui::BeginDisabled(curriculum.stages.size() <= 1);
    if (ImGui::Button("Remove"))
    {
        curriculum.stages.erase(curriculum.stages.begin() + static_cast<std::ptrdiff_t>(selected_));
        selected_ = std::min(selected_, curriculum.stages.size() - 1);
        Commit(curriculum);
    }
    hotspots_.remove = ItemCenter();
    ImGui::EndDisabled();
    ItemTooltip("Remove this stage (Ctrl+Z brings it back). A curriculum keeps at least one stage.");
}

bool CurriculumView::DrawSampler(ScenarioParameter const& parameter, editor::EditableSampler& sampler)
{
    bool changed = false;
    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.F);
    if (ImGui::BeginCombo("##rule", KindName(sampler.kind)))
    {
        for (SamplerKind const kind : Kinds)
        {
            if (kind == SamplerKind::TaskDefault && !parameter.defaultValue)
            {
                continue; // without a task default the stage must draw it
            }
            bool const discrete = parameter.type == schema::ParameterType::Bool
                || parameter.type == schema::ParameterType::Enum;
            if (discrete && (kind == SamplerKind::Uniform || kind == SamplerKind::Normal))
            {
                continue; // The training schema accepts only fixed values or choices for these types.
            }
            if (ImGui::Selectable(KindName(kind), kind == sampler.kind))
            {
                // Switching keeps the values typed for the other rules.
                sampler.kind = kind;
                changed = true;
            }
            ItemTooltip(KindHelp(kind));
        }
        ImGui::EndCombo();
    }
    ItemTooltip(KindHelp(sampler.kind));

    ImGui::TableNextColumn();
    switch (sampler.kind)
    {
    case SamplerKind::TaskDefault:
    {
        double shown = *parameter.defaultValue;
        ImGui::BeginDisabled();
        ValueWidget("##default", parameter, shown);
        ImGui::EndDisabled();
        break;
    }
    case SamplerKind::Fixed:
        changed = ValueWidget("##value", parameter, sampler.value) || changed;
        break;
    case SamplerKind::Uniform:
        changed = ValueWidget("##low", parameter, sampler.low) || changed;
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "and");
        ImGui::SameLine();
        changed = ValueWidget("##high", parameter, sampler.high) || changed;
        break;
    case SamplerKind::Normal:
    {
        changed = ValueWidget("##mean", parameter, sampler.mean) || changed;
        ItemTooltip("Mean of the draws");
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "\xC2\xB1");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6.F);
        double const zero = 0.0;
        float const speed = static_cast<float>(std::max(parameter.maximum - parameter.minimum, 1e-6) / 500.0);
        changed = ImGui::DragScalar("##spread", ImGuiDataType_Double, &sampler.deviation, speed, &zero, nullptr, "%.4g",
                      ImGuiSliderFlags_AlwaysClamp)
            || changed;
        ItemTooltip("Spread of the draws around the mean (standard deviation)");
        break;
    }
    case SamplerKind::Choice:
    {
        std::size_t removed = sampler.choices.size();
        for (std::size_t choice = 0; choice < sampler.choices.size(); ++choice)
        {
            ImGui::PushID(static_cast<int>(choice));
            changed = ValueWidget("##choice", parameter, sampler.choices[choice].value) || changed;
            ImGui::SameLine();
            ImGui::TextColored(MutedText, "weight");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 4.F);
            double const zero = 0.0;
            changed = ImGui::DragScalar("##weight", ImGuiDataType_Double, &sampler.choices[choice].weight, 0.05F, &zero,
                          nullptr, "%.3g", ImGuiSliderFlags_AlwaysClamp)
                || changed;
            ImGui::SameLine();
            if (ImGui::SmallButton("x"))
            {
                removed = choice;
            }
            ItemTooltip("Remove this value");
            ImGui::PopID();
        }
        if (removed < sampler.choices.size())
        {
            sampler.choices.erase(sampler.choices.begin() + static_cast<std::ptrdiff_t>(removed));
            changed = true;
        }
        if (ImGui::SmallButton("Add a value"))
        {
            sampler.choices.push_back({sampler.value, 1.0});
            changed = true;
        }
        break;
    }
    }
    return changed;
}

void CurriculumView::DrawPreview()
{
    if (!problem_.empty())
    {
        return;
    }
    if (document_.Text() != previewText_ || selected_ != previewStage_)
    {
        previewText_ = document_.Text();
        previewStage_ = selected_;
        preview_ = editor::PreviewStage(previewText_, *document_.Task(), selected_);
    }
    SectionHeader("Preview", "2 000 scenarios drawn from this stage");
    if (!ImGui::BeginTable("##preview", 3))
    {
        return;
    }
    for (editor::ParameterPreview const& parameter : preview_)
    {
        ImGui::TableNextColumn();
        std::vector<char const*> labels;
        for (std::string const& label : parameter.labels)
        {
            labels.push_back(label.c_str());
        }
        std::string const id = parameter.parameter + "##preview";
        if (ImPlot::BeginPlot(id.c_str(), ImVec2(-1.F, PreviewPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes(nullptr, "share", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupAxisTicks(ImAxis_X1, 0.0, static_cast<double>(labels.size() - 1),
                static_cast<int>(labels.size()), labels.data());
            ImPlot::PlotBars("##share", parameter.shares.data(), static_cast<int>(parameter.shares.size()), 0.67);
            ImPlot::EndPlot();
        }
    }
    ImGui::EndTable();
}

void CurriculumView::Commit(editor::EditableCurriculum curriculum)
{
    document_.SetCurriculum(std::move(curriculum));
}

} // namespace ppokit::studio
