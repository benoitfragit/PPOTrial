/**
 * @file PPOKit/studio/train_settings_view.cpp
 * @brief Drawing of the PPO parameter editor of train.json.
 */
#include "train_settings_view.hpp"

#include "help_tooltip.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

using core::PpoParameter;

/** @brief One of the settings shown first: its name and its explanation in plain words. */
struct MainSetting final
{
    PpoParameter parameter;
    char const* label;
    /** @brief One sentence; the horizon writes its own (HorizonExplanation). */
    char const* explanation;
    /** @brief Unit written after the value, or nullptr. */
    char const* unit;
};

/** @brief The five settings that matter most, in reading order; the others are advanced. */
constexpr std::array<MainSetting, 5> MainSettings{{
    {PpoParameter::ActorLearningRate, "Learning rate", "Size of each learning step. Lower it if the curves jump around.",
        nullptr},
    {PpoParameter::Gamma, "Horizon (gamma)", nullptr, nullptr},
    {PpoParameter::RolloutSteps, "Data per update", "Steps collected before each update. More is steadier but slower.",
        "steps"},
    {PpoParameter::EntropyCoefficient, "Exploration", "Higher keeps the agent trying new actions for longer.", nullptr},
    {PpoParameter::Environments, "Parallel environments", "Episodes run at the same time while collecting.", nullptr},
}};

/** @brief Number of advanced settings: every parameter that is not a main one, and the probes. */
constexpr std::size_t AdvancedCount = core::PpoParameterCount - MainSettings.size() + 1;

/** @brief The main setting of a parameter, or null for an advanced one. */
MainSetting const* FindMain(PpoParameter parameter) noexcept
{
    for (MainSetting const& setting : MainSettings)
    {
        if (setting.parameter == parameter)
        {
            return &setting;
        }
    }
    return nullptr;
}

/** @brief What gamma means: how many steps ahead a reward still counts (1 / (1 - gamma)). */
std::string HorizonExplanation(double gamma)
{
    if (gamma >= 1.0)
    {
        return "How far ahead the agent plans: the whole episode.";
    }
    return "How far ahead the agent plans: about " + std::to_string(std::lround(1.0 / (1.0 - gamma))) + " steps.";
}
/** @brief A drag over the whole range takes about this many pixels. */
constexpr double DragPixelsPerRange = 2000.0;
/** @brief Width of the widget of a value, in font sizes: it fits the value column of the page. */
constexpr float ValueWidthInEms = 8.F;
/** @brief Probe interval proposed when the probes are switched on. */
constexpr std::size_t DefaultProbeEvery = 10;

/** @brief A number as a user would read it (0.0003, 4096, 0.99). */
std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(10) << value;
    return text.str();
}

/** @brief Sizes that are usually powers of two get halve/double buttons. */
bool IsSize(PpoParameter parameter) noexcept
{
    return parameter == PpoParameter::RolloutSteps || parameter == PpoParameter::Minibatch;
}

/** @brief "key gamma · default 0.99 · range [0, 1]", the footer of a parameter's tooltip. */
std::string Footer(core::PpoParameterSpec const& spec, char const* gesture)
{
    return std::string("train.json key: ") + spec.name + "\nDefault " + Shown(spec.defaultValue) + ", range ["
        + Shown(spec.minimum) + ", " + Shown(spec.maximum) + "]\n" + gesture;
}

char const* GestureHint(PpoParameter parameter) noexcept
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    if (IsSize(parameter))
    {
        return "Type a whole number, or halve / double it with the buttons.";
    }
    if (spec.logarithmic)
    {
        return "Drag the slider (logarithmic scale), or Ctrl+click to type a value.";
    }
    if (spec.integral)
    {
        return "Type a whole number, or use the - / + buttons.";
    }
    return "Drag to adjust, or double-click to type a value.";
}

} // namespace

TrainSettingsView::TrainSettingsView(std::filesystem::path path, std::optional<schema::TaskSchema> task,
    bool separateTeamNetworks)
    : path_(std::move(path)), document_(editor::TrainSettingsDocument::Load(path_)),
      separateTeamNetworks_(separateTeamNetworks), curriculum_(document_)
{
    if (task)
    {
        document_.AttachTask(std::move(*task));
    }
}

void TrainSettingsView::Draw()
{
    if (document_.Text() != analysedText_)
    {
        Analyse();
    }
    HandleShortcuts();
    if (BeginViewColumn("training"))
    {
        DrawHeader();
        ImGui::BeginDisabled(!editingAllowed_);
        DrawVerdict();
        SectionHeader("Main settings");
        if (BeginSettings("main"))
        {
            for (MainSetting const& setting : MainSettings)
            {
                DrawRow(setting.parameter);
            }
            EndSettings();
        }
        ImGui::Spacing();
        std::string const summary = AdvancedSummary();
        if (AdvancedSettingsLink(AdvancedCount, advancedShown_, summary.c_str()) && BeginSettings("advanced"))
        {
            for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
            {
                if (FindMain(static_cast<PpoParameter>(index)) == nullptr)
                {
                    DrawRow(static_cast<PpoParameter>(index));
                }
            }
            DrawProbes();
            EndSettings();
        }
        DrawAdvice();
        ImGui::EndDisabled();
    }
    EndViewColumn();
}

void TrainSettingsView::DrawHeader()
{
    bool const exists = std::filesystem::exists(path_);
    std::string note;
    if (!exists)
    {
        note = "New file: Save creates it.";
    }
    else if (document_.Dirty())
    {
        note = "Unsaved changes";
    }
    else if (!statusIsError_)
    {
        note = status_;
    }
    std::string const file = path_.lexically_normal().string();
    std::string const saveHelp = "Write " + file + " (Ctrl+S). Only the parameters you set are written.";
    std::optional<std::size_t> const action = ViewHeader("Training",
        "How PPO learns. The five settings that matter most are here; the rest keeps working values.",
        {{"Reset to defaults", "Every parameter back to its default (Ctrl+Z undoes it).", editingAllowed_},
            {"Revert", "Drop the unsaved changes and read the file again.", editingAllowed_ && document_.Dirty() && exists},
            {"Save", saveHelp.c_str(), editingAllowed_ && document_.Dirty(), true}},
        note.empty() ? nullptr : note.c_str());
    if (action == std::optional<std::size_t>(0))
    {
        document_.ResetAll();
    }
    else if (action == std::optional<std::size_t>(1))
    {
        Revert();
    }
    else if (action == std::optional<std::size_t>(2))
    {
        Save();
    }
    if (statusIsError_)
    {
        StatusLine(editor::Health::Watch, status_.c_str());
    }
    if (!editingAllowed_)
    {
        MutedWrapped("Read-only while a process is running.");
    }
}

void TrainSettingsView::DrawVerdict()
{
    bool warned = false;
    for (editor::PpoAdvice const& entry : advice_)
    {
        if (entry.level == editor::AdviceLevel::Warning)
        {
            // What to change: the settings concerned are written in amber below.
            StatusLine(editor::Health::Watch, entry.message.c_str());
            warned = true;
        }
    }
    if (!warned)
    {
        StatusLine(editor::Health::Good, "These values work together.");
    }
}

std::string TrainSettingsView::AdvancedSummary() const
{
    std::string summary;
    for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
    {
        PpoParameter const parameter = static_cast<PpoParameter>(index);
        if (FindMain(parameter) != nullptr)
        {
            continue;
        }
        summary += (summary.empty() ? "" : " \xC2\xB7 ") + std::string(core::SpecOf(parameter).name) + " "
            + Shown(document_.Values()[parameter]);
    }
    return summary;
}

void TrainSettingsView::DrawCurriculum()
{
    HandleShortcuts();
    if (!editingAllowed_) ImGui::TextDisabled("Read-only while a process is running.");
    ImGui::BeginDisabled(!editingAllowed_);
    DrawToolbar(false);
    ImGui::Separator();
    if (document_.Task()) curriculum_.Draw();
    else ImGui::TextDisabled("A valid task is required to edit curriculum stages.");
    ImGui::EndDisabled();
}

bool TrainSettingsView::Save()
{
    if (!editingAllowed_)
    {
        status_ = "Not saved: a process is running.";
        statusIsError_ = true;
        return false;
    }
    try
    {
        document_.Save(path_);
        status_ = "Saved " + path_.filename().string() + ".";
        statusIsError_ = false;
        return true;
    }
    catch (std::exception const& error)
    {
        status_ = std::string("Not saved: ") + error.what();
        statusIsError_ = true;
        return false;
    }
}

void TrainSettingsView::Revert()
{
    if (!editingAllowed_) return;
    try
    {
        auto reloaded = editor::TrainSettingsDocument::Load(path_);
        if (document_.Task())
        {
            reloaded.AttachTask(*document_.Task());
        }
        document_ = std::move(reloaded);
        status_ = "Reloaded " + path_.filename().string() + ".";
        statusIsError_ = false;
    }
    catch (std::exception const& error)
    {
        // The file was broken by hand meanwhile: keep the edits on screen, say why.
        status_ = std::string("Cannot reload: ") + error.what();
        statusIsError_ = true;
    }
}

void TrainSettingsView::HandleShortcuts()
{
    if (!editingAllowed_ || ImGui::GetIO().WantTextInput)
    {
        return; // Ctrl+Z in a text field edits the text, not the document.
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z))
    {
        document_.Undo();
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y))
    {
        document_.Redo();
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S))
    {
        Save();
    }
}

void TrainSettingsView::DrawToolbar(bool parameterActions)
{
    MutedWrapped(path_.lexically_normal().string().c_str());

    ImGui::BeginDisabled(!document_.Dirty());
    if (ImGui::Button("Save"))
    {
        Save();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Write train.json (Ctrl+S). Only the parameters you set are written.");
    ImGui::SameLine();
    ImGui::BeginDisabled(!document_.Dirty() || !std::filesystem::exists(path_));
    if (ImGui::Button("Revert"))
    {
        Revert();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Drop the unsaved changes and reload the file");
    ImGui::SameLine();
    ImGui::BeginDisabled(!document_.CanUndo());
    if (ImGui::Button("Undo"))
    {
        document_.Undo();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Undo the last change (Ctrl+Z)");
    ImGui::SameLine();
    ImGui::BeginDisabled(!document_.CanRedo());
    if (ImGui::Button("Redo"))
    {
        document_.Redo();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Redo (Ctrl+Y)");
    if (parameterActions)
    {
        ImGui::SameLine();
        if (ImGui::Button("All defaults"))
        {
            document_.ResetAll();
        }
        ImGui::SetItemTooltip("Every parameter back to its default (can be undone)");
    }

    ImGui::SameLine();
    DrawStatus();
}

void TrainSettingsView::DrawStatus()
{
    if (statusIsError_)
    {
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", status_.c_str());
        return;
    }
    if (!std::filesystem::exists(path_))
    {
        ImGui::TextColored(HealthColor(editor::Health::Watch), "New file: Save creates it.");
        return;
    }
    if (document_.Dirty())
    {
        ImGui::TextColored(HealthColor(editor::Health::Watch), "Unsaved changes");
        return;
    }
    ImGui::TextColored(HealthColor(editor::Health::Good), "%s", status_.empty() ? "Up to date" : status_.c_str());
}

void TrainSettingsView::DrawRow(PpoParameter parameter)
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    editor::HelpEntry const* const help = editor::FindHelp(spec.name);
    MainSetting const* const main = FindMain(parameter);
    ImGui::PushID(spec.name);
    // Name: in amber when a warning above is about it; its tooltip keeps the detail.
    char const* title = help != nullptr ? help->title : spec.name;
    if (main != nullptr)
    {
        title = main->label;
    }
    BeginSettingRow(title, warned_[static_cast<std::size_t>(parameter)]);
    if (help != nullptr)
    {
        HelpTooltip(*help, Footer(spec, GestureHint(parameter)));
    }
    std::string explanation = help != nullptr ? help->what : "";
    if (parameter == PpoParameter::Gamma)
    {
        explanation = HorizonExplanation(document_.Values()[parameter]);
    }
    else if (main != nullptr)
    {
        explanation = main->explanation;
    }
    SettingExplanation(explanation.c_str());

    if (parameter == PpoParameter::ValueCoefficient && separateTeamNetworks_)
    {
        ImGui::TextDisabled("Not applicable");
        ImGui::SetItemTooltip("The team actor and critic have separate optimizers; this coefficient is unused.");
        SettingState(SettingMark::None);
        ImGui::PopID();
        return;
    }
    double value = document_.Values()[parameter];
    if (DrawValue(parameter, value))
    {
        document_.Set(parameter, value, ImGui::IsItemActive() && !ImGui::IsItemActivated());
    }
    if (main != nullptr && main->unit != nullptr)
    {
        SettingUnit(main->unit);
    }

    // State: the default applies, or the file sets the value and Reset removes it from the file.
    if (document_.IsSet(parameter))
    {
        std::string const fallback = "default " + Shown(spec.defaultValue);
        if (SettingState(SettingMark::Changed, fallback.c_str()))
        {
            document_.Reset(parameter);
        }
    }
    else if (parameter == PpoParameter::Environments)
    {
        // A useful comparison: more environments than threads do not collect faster.
        std::string const threads = "this PC has " + std::to_string(std::thread::hardware_concurrency()) + " threads";
        SettingState(SettingMark::Default, threads.c_str());
    }
    else
    {
        SettingState(SettingMark::Default);
    }
    ImGui::PopID();
}

bool TrainSettingsView::DrawValue(PpoParameter parameter, double& value)
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    float const width = ImGui::GetFontSize() * ValueWidthInEms;
    if (spec.logarithmic)
    {
        ImGui::SetNextItemWidth(width);
        return ImGui::SliderScalar("##value", ImGuiDataType_Double, &value, &spec.minimum, &spec.maximum, "%.2e",
            ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
    }
    if (spec.integral)
    {
        double const one = 1.0;
        double const ten = 10.0;
        bool changed = false;
        if (IsSize(parameter))
        {
            // Sizes are usually powers of two: halve and double are one click away.
            ImGui::SetNextItemWidth(width - ImGui::GetFontSize() * 4.F);
            changed = ImGui::InputScalar("##value", ImGuiDataType_Double, &value, nullptr, nullptr, "%.0f");
            ImGui::SameLine();
            if (ImGui::SmallButton("/2"))
            {
                value = std::floor(value / 2.0);
                changed = true;
            }
            ImGui::SetItemTooltip("Halve");
            ImGui::SameLine();
            if (ImGui::SmallButton("x2"))
            {
                value *= 2.0;
                changed = true;
            }
            ImGui::SetItemTooltip("Double");
            return changed;
        }
        ImGui::SetNextItemWidth(width);
        return ImGui::InputScalar("##value", ImGuiDataType_Double, &value, &one, &ten, "%.0f");
    }
    ImGui::SetNextItemWidth(width);
    float const speed = static_cast<float>((spec.maximum - spec.minimum) / DragPixelsPerRange);
    return ImGui::DragScalar("##value", ImGuiDataType_Double, &value, speed, &spec.minimum, &spec.maximum, "%.4g",
        ImGuiSliderFlags_AlwaysClamp);
}

void TrainSettingsView::DrawProbes()
{
    std::size_t const every = document_.ProbeEvery();
    bool enabled = every != 0;
    ImGui::PushID("probes");
    SettingLabel("Probe the network blocks",
        "Measures every block of the actor and critic during a probed update: what it outputs and how much "
        "gradient reaches it. Shown in the Probes tab of Run; a probed update is a little slower.");
    if (ImGui::Checkbox("##enabled", &enabled))
    {
        document_.SetProbeEvery(enabled ? DefaultProbeEvery : 0);
    }
    if (enabled)
    {
        ImGui::SameLine();
        int interval = static_cast<int>(every);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 5.F);
        if (ImGui::InputInt("##every", &interval, 0, 0))
        {
            document_.SetProbeEvery(static_cast<std::size_t>(std::max(interval, 1)));
        }
        ImGui::SetItemTooltip("Updates between two probed updates: 1 probes every update; 10 is enough to follow a long run.");
        SettingUnit("updates");
    }
    if (SettingState(enabled ? SettingMark::Changed : SettingMark::Default, enabled ? "default off" : "off by default"))
    {
        document_.SetProbeEvery(0);
    }
    ImGui::PopID();
}

void TrainSettingsView::DrawAdvice()
{
    bool titled = false;
    for (editor::PpoAdvice const& entry : advice_)
    {
        if (entry.level != editor::AdviceLevel::Info)
        {
            continue;
        }
        if (!titled)
        {
            SectionHeader("How these values fit together");
            titled = true;
        }
        MutedWrapped(entry.message.c_str());
    }
}

void TrainSettingsView::Analyse()
{
    advice_ = editor::CheckPpoParameters(document_.Values());
    warned_.fill(false);
    for (editor::PpoAdvice const& entry : advice_)
    {
        if (entry.level != editor::AdviceLevel::Warning)
        {
            continue;
        }
        for (PpoParameter const parameter : entry.parameters)
        {
            warned_[static_cast<std::size_t>(parameter)] = true;
        }
    }
    analysedText_ = document_.Text();
}

} // namespace ppokit::studio
