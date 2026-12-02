/** @file scenario_view.cpp
 * @brief Display the configured JSON sources with their actual paths and parse diagnostics.
 */
#include "scenario_view.hpp"
#include "settings_form.hpp"
#include "studio_theme.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <random>
#include <utility>

#include <fstream>
#include <imgui.h>

namespace ppokit::studio {
namespace {
using Json = nlohmann::ordered_json;

/** @brief Load a new snapshot on open or refresh. An invalid file clears the old snapshot. */
Json Read(std::filesystem::path const& path, std::string& error)
{
    error.clear();
    try
    {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("Cannot open file");
        auto document = Json::parse(input);
        if (!document.is_object()) throw std::runtime_error("Expected a JSON object");
        return document;
    }
    catch (std::exception const& failure)
    {
        error = path.lexically_normal().string() + ": " + failure.what();
        return nullptr;
    }
}

/** @brief The path of a configuration file, muted, above what was read from it. */
void DrawPath(std::filesystem::path const& path)
{
    MutedWrapped(path.lexically_normal().string().c_str());
}

/** @brief Width of the "Find a setting" field, in font sizes. */
constexpr float FindWidthInEms = 22.F;

/** @brief Number of values that differ between two documents of the same shape. */
std::size_t CountDifferences(Json const& first, Json const& second)
{
    bool const sameShape = first.is_structured() && first.type() == second.type() && first.size() == second.size();
    if (!sameShape)
    {
        return first == second ? 0 : 1;
    }
    std::size_t count = 0;
    if (first.is_array())
    {
        for (std::size_t index = 0; index < first.size(); ++index)
        {
            count += CountDifferences(first[index], second[index]);
        }
        return count;
    }
    for (auto const& item : first.items())
    {
        count += second.contains(item.key()) ? CountDifferences(item.value(), second[item.key()]) : 1;
    }
    return count;
}

/** @brief Whether the name or the place of a setting contains the text searched, whatever the case. */
bool Matches(EditableSetting const& setting, std::string const& wanted)
{
    if (wanted.empty())
    {
        return true;
    }
    auto const contains = [&wanted](std::string const& text) {
        return std::search(text.begin(), text.end(), wanted.begin(), wanted.end(), [](char first, char second) {
            return std::tolower(static_cast<unsigned char>(first)) == std::tolower(static_cast<unsigned char>(second));
        }) != text.end();
    };
    return contains(setting.label) || contains(setting.pointer);
}

/** @brief Show a read-only configuration file as a form, or explain why it could not be read. */
void DrawSource(std::filesystem::path const& path, Json const& root, std::string const& error)
{
    DrawPath(path);
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
    else DrawSettingsForm(root, Json::json_pointer{}, nullptr);
}

/** @brief A private validation folder; never write candidate settings to the active project. */
class ValidationFolder final
{
public:
    ValidationFolder()
    {
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt)
        {
            auto candidate = std::filesystem::temp_directory_path() / ("ppokit-scenario-" + std::to_string(random()));
            if (std::filesystem::create_directory(candidate))
            {
                path_ = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("Cannot allocate a private scenario validation folder");
    }
    ~ValidationFolder()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    ValidationFolder(ValidationFolder const&) = delete;
    ValidationFolder& operator=(ValidationFolder const&) = delete;
    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

/** @brief Editing rights of the scenario file: the environment decides, value by value. */
class ScenarioAccess final : public SettingsFormAccess
{
public:
    explicit ScenarioAccess(ScenarioView& view) noexcept : view_(view) {}
    bool CanEdit(std::string const& pointer) const override { return view_.CanEdit(pointer); }
    void Set(std::string const& pointer, Json value) override { view_.SetScalar(pointer, std::move(value)); }

private:
    ScenarioView& view_;
};

/** @brief Editing rights of the common curriculum file: the gate settings the runner accepts. */
class CurriculumAccess final : public SettingsFormAccess
{
public:
    explicit CurriculumAccess(ScenarioView& view) noexcept : view_(view) {}
    bool CanEdit(std::string const& pointer) const override { return view_.CanEditExternal(pointer); }
    void Set(std::string const& pointer, Json value) override { view_.SetExternalScalar(pointer, std::move(value)); }

private:
    ScenarioView& view_;
};
} // namespace

ScenarioView::ScenarioView(schema::Project const& project, std::vector<std::filesystem::path> const& programs)
    : project_(project)
{
    if (!project_.environmentLibrary.empty() && project_.SettingsFile())
    {
        try
        {
            auto const path = schema::FindLibrary(project_, project_.environmentLibrary, programs);
            if (path.empty()) throw std::runtime_error("Environment module not found");
            auto const provider = environment::EnvironmentLibrary::Open(path.string(), {}, project_.environmentRunProfile);
            provider->VerifyTaskContract(schema::SemanticHash(schema::LoadTaskSchema(project_.Task())));
            if (provider->HasScenarioEditor()) provider_ = provider;
        }
        catch (std::exception const& error) { providerError_ = error.what(); }
    }
    Reload();
}

ViewProblem ScenarioView::EnvironmentProblem() const
{
    if (!scenarioError_.empty())
    {
        return {"The scenario cannot be read.", scenarioError_ + ". Fix the file, then reload the settings."};
    }
    if (!providerError_.empty())
    {
        return {"The environment module cannot be used: the scenario is read-only.", providerError_ + "."};
    }
    return {};
}

ViewProblem ScenarioView::CurriculumProblem() const
{
    if (!project_.externalCurriculum.empty())
    {
        if (!externalCurriculumError_.empty())
        {
            return {"The curriculum cannot be read.", externalCurriculumError_ + ". Fix the file, then open this section again."};
        }
        if (!externalPlanError_.empty())
        {
            return {"ppokit-run would refuse this curriculum.", externalPlanError_ + ". Fix the file, then open this section again."};
        }
        return {};
    }
    // A scenario that does not read is the problem of Environment; its curriculum follows from it.
    if (project_.curriculumPointer.empty() || !scenarioError_.empty() || curriculumError_.empty())
    {
        return {};
    }
    return {"The curriculum cannot be read.", curriculumError_ + " in " + project_.settings + "."};
}

bool ScenarioView::Editable() const noexcept
{
    return editingAllowed_ && provider_ && scenarioError_.empty() && scenario_.is_object();
}

bool ScenarioView::CanEdit(std::string const& pointer) const noexcept
{
    return Editable() && provider_->CanEditScenario(pointer);
}

bool ScenarioView::SetScalar(std::string const& pointer, Json value)
{
    if (!CanEdit(pointer)) return false;
    try
    {
        auto& old = scenario_.at(Json::json_pointer(pointer));
        if ((!old.is_number() && !old.is_boolean()) || old.type() != value.type()
            || (value.is_number_float() && !std::isfinite(value.get<double>()))) return false;
        old = std::move(value);
        dirty_ = scenario_ != savedScenario_;
        status_.clear();
        return true;
    }
    catch (Json::exception const&) { return false; }
}

bool ScenarioView::CanEditExternal(std::string const& pointer) const noexcept
{
    try
    {
        if (!editingAllowed_ || !externalCurriculumError_.empty() || !externalCurriculum_.is_object()
            || externalCurriculum_.value("formatVersion", 0) != 2
            || externalCurriculum_.value("contractId", std::string{}) != "triangular-v1"
            || externalCurriculum_.value("maxTeamSize", 0) != 4) return false;
        if (pointer == "/rehearsalEveryBlocks") return true;
        constexpr char prefix[] = "/gates/";
        if (pointer.compare(0, sizeof(prefix) - 1, prefix) != 0) return false;
        auto const separator = pointer.find('/', sizeof(prefix) - 1);
        if (separator == std::string::npos || separator == sizeof(prefix) - 1) return false;
        if (!std::all_of(pointer.begin() + sizeof(prefix) - 1, pointer.begin() + separator,
                [](char c) { return c >= '0' && c <= '9'; })) return false;
        auto const field = pointer.substr(separator + 1);
        if (field != "thresholdPercent" && field != "maxSeconds"
            && field != "autoAdvance" && field != "hostileZones") return false;
        return externalCurriculum_.contains(Json::json_pointer(pointer));
    }
    catch (...) { return false; }
}

bool ScenarioView::SetExternalScalar(std::string const& pointer, Json value)
{
    if (!CanEditExternal(pointer)) return false;
    try
    {
        auto& old = externalCurriculum_.at(Json::json_pointer(pointer));
        if (old.type() != value.type()) return false;
        auto const field = pointer.substr(pointer.find_last_of('/') + 1);
        if (pointer == "/rehearsalEveryBlocks")
        {
            if (!value.is_number_unsigned() || value.get<std::uint64_t>() < 2
                || value.get<std::uint64_t>() > 100)
            {
                status_ = "Rehearsal period must be between 2 and 100 blocks.";
                statusIsError_ = true;
                return false;
            }
        }
        else if (field == "thresholdPercent")
        {
            if (!value.is_number()) return false;
            double const threshold = value.get<double>();
            if (!std::isfinite(threshold) || threshold <= 0. || threshold > 100.)
            {
                status_ = "Threshold must be greater than 0 and at most 100 percent.";
                statusIsError_ = true;
                return false;
            }
        }
        else if (field == "maxSeconds")
        {
            if (!value.is_number_unsigned() || value.get<std::uint64_t>() < 1
                || value.get<std::uint64_t>() > 18000)
            {
                status_ = "Gate duration must be between 1 and 18000 seconds.";
                statusIsError_ = true;
                return false;
            }
        }
        else if (!value.is_boolean()) return false;
        old = std::move(value);
        externalDirty_ = externalCurriculum_ != savedExternalCurriculum_;
        status_.clear();
        return true;
    }
    catch (Json::exception const&) { return false; }
}

bool ScenarioView::Save()
{
    if (dirty_ && !SaveScenario()) return false;
    return !externalDirty_ || SaveExternal();
}

bool ScenarioView::SaveScenario()
{
    try
    {
        if (!Editable()) throw std::runtime_error("The native scenario editor is unavailable while a run is active");
        auto const path = *project_.SettingsFile();
        std::string error;
        auto const current = Read(path, error);
        if (!error.empty() || current != savedScenario_)
            throw std::runtime_error("Scenario changed on disk. Revert and reload before saving.");
        ValidationFolder folder;
        auto const candidate = folder.Path() / "scenario.json";
        artifacts::WriteFileAtomically(candidate, [&](std::ostream& out) { out << scenario_.dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "scenario candidate");
        provider_->ValidateScenario(project_.root, candidate);
        // Native validation may take time. Recheck the source before replacing it.
        if (Read(path, error) != savedScenario_ || !error.empty())
            throw std::runtime_error("Scenario changed during validation. Revert and reload before saving.");
        artifacts::WriteFileAtomically(path, [&](std::ostream& out) { out << scenario_.dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "scenario settings");
        savedScenario_ = scenario_;
        dirty_ = false;
        status_ = "Scenario validated by the environment and saved.";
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

bool ScenarioView::SaveExternal()
{
    try
    {
        if (!editingAllowed_) throw std::runtime_error("Curriculum editing is unavailable while a run is active");
        auto const path = project_.root / project_.externalCurriculum;
        std::string error;
        if (Read(path, error) != savedExternalCurriculum_ || !error.empty())
            throw std::runtime_error("Curriculum changed on disk. Discard and reload before saving.");
        artifacts::WriteFileAtomically(path, [&](std::ostream& out) { out << externalCurriculum_.dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "external curriculum");
        savedExternalCurriculum_ = externalCurriculum_;
        externalDirty_ = false;
        ReloadCurriculumPlan();
        status_ = "Curriculum saved; resume will refuse state from the previous plan, so start a fresh run.";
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

void ScenarioView::Revert()
{
    dirty_ = false;
    status_.clear();
    Reload();
}

void ScenarioView::RevertExternal()
{
    externalDirty_ = false;
    status_.clear();
    Reload();
}

void ScenarioView::ReloadCurriculumPlan()
{
    externalPlan_.reset();
    externalPlanError_.clear();
    if (!externalCurriculumError_.empty())
    {
        return; // The file does not read: that is said first.
    }
    try
    {
        // The reader ppokit-run uses: the stages are the ones training goes through.
        externalPlan_ = runtime::LoadOrchestrationPlan(project_.root / project_.externalCurriculum);
    }
    catch (std::exception const& error)
    {
        externalPlanError_ = error.what();
    }
}

void ScenarioView::Reload()
{
    if (auto const file = project_.SettingsFile())
    {
        if (!dirty_)
        {
            scenario_ = Read(*file, scenarioError_);
            savedScenario_ = scenario_;
        }
        curriculumError_ = scenarioError_;
        if (!project_.curriculumPointer.empty())
        {
            if (curriculumError_.empty() && !scenario_.contains(Json::json_pointer(project_.curriculumPointer)))
                curriculumError_ = "Missing curriculum at " + project_.curriculumPointer;
            ReloadPublishedState();
        }
    }
    if (!project_.learnerSettings.empty())
        learnerSettings_ = Read(project_.root / project_.learnerSettings, learnerError_);
    if (!project_.externalCurriculum.empty())
    {
        if (!externalDirty_)
        {
            externalCurriculum_ = Read(project_.root / project_.externalCurriculum, externalCurriculumError_);
            savedExternalCurriculum_ = externalCurriculum_;
            ReloadCurriculumPlan();
        }
        ReloadCurriculumStatus();
    }
}

void ScenarioView::ReloadCurriculumStatus()
{
    externalProgress_ = nullptr;
    externalProgressError_.clear();
    if (project_.externalCurriculum.empty() || project_.externalCurriculumProgress.empty())
    {
        return;
    }
    auto const progress = project_.root / project_.externalCurriculumProgress;
    std::error_code error;
    bool const exists = std::filesystem::exists(progress, error);
    if (error) externalProgressError_ = error.message();
    else if (exists) externalProgress_ = Read(progress, externalProgressError_);
}

void ScenarioView::ReloadPublishedState()
{
    stateUpdate_.reset();
    publishedState_ = nullptr;
    stateError_.clear();
    try
    {
        auto const generation = runtime::ReadPublicationManifest(project_);
        if (!generation) return;
        stateUpdate_ = generation->update;
        if (!generation->state.empty())
        {
            // The environment ABI also permits plain text.
            publishedState_ = Json::parse(generation->state, nullptr, false);
            if (publishedState_.is_discarded()) publishedState_ = generation->state;
            else if (publishedState_.is_object()
                && publishedState_.value("schema", std::string{}) == "ppokit.run-training-state/1")
            {
                for (char const* field : {"environment", "curriculum"})
                {
                    if (!publishedState_.contains(field) || !publishedState_.at(field).is_string()) continue;
                    Json const nested = Json::parse(publishedState_.at(field).get<std::string>(), nullptr, false);
                    if (!nested.is_discarded()) publishedState_[field] = nested;
                }
            }
        }
    }
    catch (std::exception const& error) { stateError_ = error.what(); }
}

void ScenarioView::SetFind(std::string const& text)
{
    std::size_t const length = std::min(text.size(), find_.size() - 1);
    std::copy_n(text.begin(), length, find_.begin());
    find_[length] = '\0';
}

std::size_t ScenarioView::UnsavedScenarioChanges() const
{
    return CountDifferences(scenario_, savedScenario_);
}

void ScenarioView::DrawEnvironment()
{
    if (BeginViewColumn("environment"))
    {
        std::size_t const changes = dirty_ ? std::max<std::size_t>(1, UnsavedScenarioChanges()) : 0;
        std::string const note = changes == 0 ? std::string()
            : std::to_string(changes) + (changes == 1 ? " unsaved change" : " unsaved changes");
        bool const savable = provider_ != nullptr && editingAllowed_ && dirty_;
        std::optional<std::size_t> const action = ViewHeader("Environment",
            "What the simulation does in each episode. The environment checks every value before it is saved.",
            {{"Revert", "Drop the unsaved changes and read the file again.", savable},
                {"Save", "Have the environment validate the values, then write the file. They apply at the next launch.",
                    savable, true}},
            note.empty() ? nullptr : note.c_str());
        if (action == std::optional<std::size_t>(0))
        {
            Revert();
        }
        else if (action == std::optional<std::size_t>(1))
        {
            SaveScenario();
        }
        DrawEnvironmentSettings();
    }
    EndViewColumn();
}

void ScenarioView::DrawEnvironmentSettings()
{
    std::optional<std::filesystem::path> const path = project_.SettingsFile();
    if (!path)
    {
        MutedWrapped("This project declares no separate scenario settings file. Its settings belong to the environment module.");
        return;
    }
    if (!scenarioError_.empty())
    {
        // The first line of the view says that the scenario does not read, and why.
        DrawPath(*path);
        if (ImGui::TextLink("Read the file again"))
        {
            Reload();
        }
        return;
    }
    if (!status_.empty())
    {
        // What the environment answered to the last Save: its refusal must be read.
        if (statusIsError_)
        {
            StatusLine(editor::Health::Watch, status_.c_str());
        }
        else
        {
            StatusLine(editor::Health::Good, status_.c_str());
        }
    }
    if (provider_ == nullptr)
    {
        MutedWrapped("Read only: this environment exposes no validated editing of its scenario. The values below are "
                     "the file as it is.");
        DrawWholeScenario(*path);
        return;
    }
    if (!editingAllowed_)
    {
        MutedWrapped("Read-only while a process is running.");
    }

    ImGui::SetNextItemWidth(ImGui::GetFontSize() * FindWidthInEms);
    ImGui::InputTextWithHint("##find", "Find a setting\xE2\x80\xA6", find_.data(), find_.size());
    std::string const wanted = find_.data();
    // No task-specific list of fields is kept in the Studio: the environment says, value by
    // value, what may be edited, and the file gives the groups.
    ScenarioAccess access(*this);
    EditableLayout const layout = LayOutEditable(scenario_, access);
    bool any = false;
    for (EditableGroup const& group : layout.groups)
    {
        any = DrawEnvironmentGroup(group, wanted, access) || any;
    }
    for (EditableSetting const& table : layout.tables)
    {
        if (!Matches(table, wanted))
        {
            continue;
        }
        any = true;
        SectionHeader(table.label.c_str(), "a table: its values are edited in place");
        DrawSettingsForm(scenario_.at(Json::json_pointer(table.pointer)), Json::json_pointer(table.pointer), &access);
    }
    if (!any)
    {
        MutedWrapped(wanted.empty() ? "The environment lets no value of this scenario be edited here."
                                    : "No editable setting matches this search.");
    }
    ImGui::Spacing();
    if (ImGui::TextLink(wholeFileShown_ ? "Hide the whole file###whole-file" : "Show the whole file###whole-file"))
    {
        wholeFileShown_ = !wholeFileShown_;
    }
    ItemTooltip("Every value of the scenario file, read only: also those the environment keeps to itself.");
    if (wholeFileShown_)
    {
        DrawWholeScenario(*path);
    }
}

bool ScenarioView::DrawEnvironmentGroup(EditableGroup const& group, std::string const& wanted, SettingsFormAccess& access)
{
    bool const any = std::any_of(group.settings.begin(), group.settings.end(),
        [&wanted](EditableSetting const& setting) { return Matches(setting, wanted); });
    if (!any)
    {
        return false;
    }
    SectionHeader(group.title.c_str(), group.path.empty() ? nullptr : group.path.c_str());
    std::string const identifier = "settings" + group.path + "/" + group.title;
    if (!BeginSettings(identifier.c_str()))
    {
        return true;
    }
    ImGui::BeginDisabled(!editingAllowed_);
    for (EditableSetting const& setting : group.settings)
    {
        if (!Matches(setting, wanted))
        {
            continue;
        }
        Json::json_pointer const pointer(setting.pointer);
        ImGui::PushID(setting.pointer.c_str());
        BeginSettingRow(setting.label.c_str());
        // The tooltip says where the value is in the file.
        ItemTooltip(setting.pointer.c_str());
        SettingExplanation(nullptr);
        DrawEditableSetting(scenario_, setting.pointer, access);
        // "changed" compares with the file: Reset puts back the value it holds.
        bool const changed = !savedScenario_.contains(pointer) || scenario_.at(pointer) != savedScenario_.at(pointer);
        if (SettingState(changed ? SettingMark::Changed : SettingMark::None) && savedScenario_.contains(pointer))
        {
            scenario_.at(pointer) = savedScenario_.at(pointer);
            dirty_ = scenario_ != savedScenario_;
            status_.clear();
        }
        ImGui::PopID();
    }
    ImGui::EndDisabled();
    EndSettings();
    return true;
}

void ScenarioView::DrawWholeScenario(std::filesystem::path const& path)
{
    SectionHeader("The whole file", "read only");
    DrawPath(path);
    ImGui::TextWrapped("Environment module  %s", project_.environmentLibrary.empty()
        ? schema::CommandExecutable(project_, schema::ProjectCommand::Inference).c_str() : project_.environmentLibrary.c_str());
    if (ImGui::TextLink("Copy the path"))
    {
        ImGui::SetClipboardText(path.lexically_normal().string().c_str());
    }
    ImGui::SameLine();
    if (ImGui::TextLink("Read the file again"))
    {
        Reload();
    }
    DrawSettingsForm(scenario_, Json::json_pointer{}, nullptr);
}

bool ScenarioView::CurriculumEditable() const noexcept
{
    if (!project_.externalCurriculum.empty())
    {
        // The gate schedule the Studio knows: its first threshold tells whether the file is one.
        return CanEditExternal("/gates/0/thresholdPercent");
    }
    return !project_.curriculumPointer.empty() && Editable();
}

void ScenarioView::DrawCurriculumHeader()
{
    char const* const title = "Curriculum";
    char const* const purpose = "Optional. Train on easy scenarios first and move on once the agent succeeds.";
    bool const external = !project_.externalCurriculum.empty();
    bool const changed = external ? externalDirty_ : dirty_;
    if (!changed && !CurriculumEditable())
    {
        // Nothing can be changed here: the header offers no action.
        ViewHeader(title, purpose);
        return;
    }
    std::optional<std::size_t> const action = ViewHeader(title, purpose,
        {{"Revert", "Drop the unsaved changes and read the file again.", editingAllowed_ && changed},
            {"Save", external ? "Write the curriculum file." : "The environment checks the scenario, then it is written.",
                editingAllowed_ && changed, true}},
        changed ? "Unsaved changes" : nullptr);
    if (action == std::optional<std::size_t>(0))
    {
        if (external) RevertExternal();
        else Revert();
    }
    else if (action == std::optional<std::size_t>(1))
    {
        if (external) SaveExternal();
        else SaveScenario();
    }
}

void ScenarioView::DrawCurriculumProgress() const
{
    if (!externalProgressError_.empty())
    {
        StatusLine(editor::Health::Watch, "The progress of the curriculum cannot be read.", externalProgressError_.c_str());
        return;
    }
    if (externalProgress_.is_null())
    {
        StatusLine(editor::Health::Unknown, "No progress has been published yet: training starts at the first stage.");
        return;
    }
    auto const progress = editor::ReadCurriculumProgress(externalProgress_);
    if (!progress)
    {
        StatusLine(editor::Health::Unknown, "The progress file is not a curriculum status this Studio knows.",
            "It is shown as written under \"Show the progress file\".");
        return;
    }
    StatusLine(editor::Health::Good, progress->position.c_str(), progress->rule.c_str());
    if (!progress->window.empty()) ImGui::TextWrapped("%s", progress->window.c_str());
    if (!progress->reason.empty()) MutedWrapped(("Last decision: " + progress->reason).c_str());
}

void ScenarioView::DrawCurriculumSaveStatus() const
{
    if (!status_.empty())
    {
        StatusLine(statusIsError_ ? editor::Health::Watch : editor::Health::Good, status_.c_str());
    }
}

void ScenarioView::SelectCurriculumStage(std::size_t stage) noexcept
{
    selectedStage_ = stage;
}

void ScenarioView::DrawCurriculumStages(std::optional<editor::CurriculumProgress> const& progress)
{
    std::vector<runtime::OrchestrationStage> const& stages = externalPlan_->stages;
    // The stage training is at; none once the curriculum is completed or before any progress.
    std::optional<std::size_t> const current = progress && !progress->completed && progress->index < stages.size()
        ? std::optional<std::size_t>(progress->index) : std::nullopt;
    std::size_t const selected = std::min(selectedStage_.value_or(current.value_or(0)), stages.size() - 1);
    ImGuiStyle const& style = ImGui::GetStyle();
    char const* const arrow = "\xE2\x86\x92";
    float const arrowWidth = ImGui::CalcTextSize(arrow).x;
    for (std::size_t stage = 0; stage < stages.size(); ++stage)
    {
        std::string const shown = std::to_string(stage + 1) + "  " + stages[stage].name
            + (current == std::optional<std::size_t>(stage) ? " \xC2\xB7 now" : "");
        std::string const label = shown + "###stage-" + std::to_string(stage);
        float const width = ImGui::CalcTextSize(shown.c_str()).x + style.FramePadding.x * 2.F;
        if (stage > 0)
        {
            // The arrow stays with the stage it leads to: both go to the next line together.
            float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            if (ImGui::GetItemRectMax().x + style.ItemSpacing.x * 3.F + arrowWidth + width <= lineEnd)
            {
                ImGui::SameLine();
            }
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(FaintText, "%s", arrow);
            ImGui::SameLine();
        }
        if (ToggleChip(label.c_str(), stage == selected,
                current == std::optional<std::size_t>(stage) ? "Training is at this stage." : nullptr))
        {
            selectedStage_ = stage;
        }
    }
    ImGui::Spacing();
    DrawCurriculumStage(selected, current == std::optional<std::size_t>(selected));
}

void ScenarioView::DrawCurriculumStage(std::size_t stage, bool current)
{
    runtime::OrchestrationStage const& planned = externalPlan_->stages[stage];
    std::string const title = "Stage " + std::to_string(stage + 1) + " \xC2\xB7 " + planned.name;
    SectionHeader(title.c_str(), current ? "training is at this stage" : nullptr);
    // The rule is the one of the file as saved: an edit shows in it after Save.
    ImGui::PushTextWrapPos(0.F);
    ImGui::TextUnformatted(editor::PromotionRule(planned).c_str());
    ImGui::PopTextWrapPos();
    if (externalDirty_)
    {
        ImGui::SameLine();
        ImGui::TextColored(FaintText, "(as saved)");
    }
    // The stages are the entries of one list of the file ("stages", "gates"): the entry of
    // this stage holds what it sets, with the fields the Studio may change.
    for (auto const& member : externalCurriculum_.items())
    {
        bool const list = member.value().is_array() && member.value().size() == externalPlan_->stages.size();
        if (!list || !member.value()[stage].is_object())
        {
            continue;
        }
        Json::json_pointer const pointer = Json::json_pointer("/" + member.key()) / stage;
        ImGui::PushID(static_cast<int>(stage));
        DrawStageEntry(member.value()[stage], pointer);
        ImGui::PopID();
        return;
    }
}

void ScenarioView::DrawStageEntry(Json const& entry, Json::json_pointer const& pointer)
{
    CurriculumAccess access(*this);
    auto const payload = entry.find("payload");
    if (payload == entry.end() || !payload->is_object())
    {
        // A list of gates: the entry is the stage, with the fields the Studio may change.
        DrawSettingsForm(entry, pointer, &access);
        return;
    }
    // The common format: the payload is what the stage sets in the environment. Its name is
    // the title above and its promotion the sentence above; other fields follow.
    if (payload->empty())
    {
        MutedWrapped("This stage sets nothing: the environment runs as configured.");
    }
    else
    {
        ImGui::TextColored(MutedText, "This stage sets");
        ImGui::PushID("payload");
        DrawSettingsForm(*payload, pointer / "payload", &access);
        ImGui::PopID();
    }
    Json others = Json::object();
    for (auto const& member : entry.items())
    {
        if (member.key() != "name" && member.key() != "payload" && member.key() != "promotion")
        {
            others[member.key()] = member.value();
        }
    }
    if (!others.empty())
    {
        ImGui::PushID("others");
        DrawSettingsForm(others, pointer, &access);
        ImGui::PopID();
    }
}

void ScenarioView::DrawCurriculumRest()
{
    // What the file says for every stage: its values other than the list of stages.
    Json rest = Json::object();
    for (auto const& member : externalCurriculum_.items())
    {
        bool const stages = member.value().is_array() && externalPlan_
            && member.value().size() == externalPlan_->stages.size() && !member.value().empty()
            && member.value().front().is_object();
        if (!stages)
        {
            rest[member.key()] = member.value();
        }
    }
    if (rest.empty())
    {
        return;
    }
    SectionHeader("For every stage");
    CurriculumAccess access(*this);
    ImGui::PushID("every-stage");
    DrawSettingsForm(rest, Json::json_pointer{}, &access);
    ImGui::PopID();
}

void ScenarioView::DrawCommonCurriculum()
{
    auto const source = project_.root / project_.externalCurriculum;
    auto const progress = editor::ReadCurriculumProgress(externalProgress_);
    if (!project_.externalCurriculumProgress.empty()) DrawCurriculumProgress();
    DrawCurriculumSaveStatus();
    if (!externalCurriculumError_.empty())
    {
        StatusLine(editor::Health::Watch, "The curriculum file cannot be read.", externalCurriculumError_.c_str());
    }
    else if (!externalPlan_)
    {
        // The file reads but ppokit-run would refuse it: its values are shown as written.
        StatusLine(editor::Health::Watch, "ppokit-run would refuse this curriculum.", externalPlanError_.c_str());
        SectionHeader("The file as written", source.filename().string().c_str());
        DrawSettingsForm(externalCurriculum_, Json::json_pointer{}, nullptr);
    }
    else
    {
        ImGui::Spacing();
        if (!editingAllowed_) MutedWrapped("Read-only while a process is running.");
        else if (CurriculumEditable())
            MutedWrapped("Thresholds, durations, zone and advance options, and the rehearsal period can be changed here. "
                "Gate order and team sizes follow the project contract.");
        else MutedWrapped("The stages are read-only here: edit the file to change them.");
        ImGui::BeginDisabled(!editingAllowed_);
        DrawCurriculumStages(progress);
        DrawCurriculumRest();
        ImGui::EndDisabled();
    }
    SectionHeader("File");
    MutedWrapped("Studio, CLI and CI execute this schedule through ppokit-run. Progress belongs to the "
        "same published generation as learner and environment state; a changed plan is refused on resume.");
    DrawPath(source);
    if (ImGui::TextLink("Copy the path")) ImGui::SetClipboardText(source.lexically_normal().string().c_str());
    ImGui::SameLine();
    if (ImGui::TextLink("Read the file again")) Reload();
    if (externalProgress_.is_null())
    {
        return;
    }
    ImGui::SameLine();
    if (ImGui::TextLink(progressFileShown_ ? "Hide the progress file###progress-file" : "Show the progress file###progress-file"))
    {
        progressFileShown_ = !progressFileShown_;
    }
    if (progressFileShown_)
    {
        ImGui::PushID("progress-file");
        DrawSource(project_.root / project_.externalCurriculumProgress, externalProgress_, externalProgressError_);
        ImGui::PopID();
    }
}

void ScenarioView::DrawNativeCurriculum()
{
    auto const file = *project_.SettingsFile();
    DrawCurriculumSaveStatus();
    // The curriculum is a section of the scenario file: say which one.
    SectionHeader("Stages and rules", (file.filename().string() + "  " + project_.curriculumPointer).c_str());
    if (!curriculumError_.empty())
    {
        StatusLine(editor::Health::Watch, "The curriculum of the scenario cannot be read.", curriculumError_.c_str());
    }
    else
    {
        if (!provider_)
            MutedWrapped("Read-only: this environment exposes no validated editing of its scenario.");
        else if (!editingAllowed_) MutedWrapped("Read-only while a process is running.");
        else MutedWrapped("Save has the environment check the values. Changes apply at the next launch and may "
            "affect learned behaviour.");
        auto const pointer = Json::json_pointer(project_.curriculumPointer);
        ScenarioAccess access(*this);
        DrawSettingsForm(scenario_.at(pointer), pointer, provider_ ? &access : nullptr);
    }
    DrawPublishedState();
    ImGui::Spacing();
    DrawPath(file);
    if (ImGui::TextLink("Read the files again")) Reload();
}

void ScenarioView::DrawCurriculum()
{
    if (!project_.externalCurriculum.empty())
    {
        DrawCommonCurriculum();
    }
    else if (!project_.curriculumPointer.empty())
    {
        DrawNativeCurriculum();
    }
}

void ScenarioView::DrawPublishedState() const
{
    auto const file = project_.Checkpoints() / "generation.json";
    std::string const subtitle = stateUpdate_ ? "checkpoint update " + std::to_string(*stateUpdate_) : std::string();
    SectionHeader("Last published training state", subtitle.empty() ? nullptr : subtitle.c_str());
    if (!stateError_.empty())
    {
        StatusLine(editor::Health::Watch, "The published state cannot be read.", stateError_.c_str());
        DrawPath(file);
        return;
    }
    if (!stateUpdate_)
    {
        MutedWrapped("Nothing has been published yet: this project has no PPOKit generation manifest.");
        return;
    }
    if (publishedState_.is_null()) MutedWrapped("The environment supplied no state.");
    else
    {
        ImGui::PushID("published-state");
        DrawSettingsForm(publishedState_, Json::json_pointer{}, nullptr);
        ImGui::PopID();
    }
    DrawPath(file);
}

void ScenarioView::DrawLearnerSettings() const
{
    if (!project_.learnerSettings.empty())
    {
        auto const path = project_.root / project_.learnerSettings;
        MutedWrapped("Native learner configuration (read-only in the Studio).");
        if (ImGui::Button("Copy learner settings path"))
            ImGui::SetClipboardText(path.lexically_normal().string().c_str());
        DrawSource(path, learnerSettings_, learnerError_);
    }
    else if (auto const source = project_.SettingsFile())
    {
        DrawPath(*source);
        if (!scenarioError_.empty()) ImGui::TextWrapped("%s", scenarioError_.c_str());
        else if (scenario_.contains("training"))
            DrawSettingsForm(scenario_.at("training"), Json::json_pointer("/training"), nullptr);
        else MutedWrapped("No training section is declared in this configuration.");
    }
}
} // namespace ppokit::studio
