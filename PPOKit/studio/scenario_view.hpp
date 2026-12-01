/** @file scenario_view.hpp
 * @brief Inspection and validated editing of a project's native scenario and curriculum.
 */
#pragma once

#include "settings_form.hpp"
#include "view_layout.hpp"

#include "ppokit/schema/project.hpp"
#include "ppokit/environment/environment_library.hpp"
#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class ScenarioView final
{
public:
    explicit ScenarioView(schema::Project const& project,
        std::vector<std::filesystem::path> const& programs = {});
    /** @brief True when the native provider can validate scenario changes. */
    bool Editable() const noexcept;
    /** @brief The provider authorizes this scalar path, and editing is currently enabled. */
    bool CanEdit(std::string const& pointer) const noexcept;
    bool Dirty() const noexcept { return dirty_ || externalDirty_; }
    /** @brief Number of values of the scenario that differ from the file. */
    std::size_t UnsavedScenarioChanges() const;
    /** @brief Text typed in "Find a setting": only the settings whose name or place contains it are listed. */
    void SetFind(std::string const& text);
    /** @brief Shows or hides the whole file under the editable settings, as its link would. */
    void SetWholeFileShown(bool shown) noexcept { wholeFileShown_ = shown; }
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief Change an existing scalar in an editable section; no structural or contract changes. */
    bool SetScalar(std::string const& pointer, nlohmann::ordered_json value);
    /**
     * @brief Change a supported adaptive-gate setting after checking its runtime limits.
     * @param pointer JSON pointer to the existing gate setting.
     * @param value New value of the same JSON type.
     * @return True when the value was accepted into the draft.
     */
    bool SetExternalScalar(std::string const& pointer, nlohmann::ordered_json value);
    /**
     * @brief Check whether an adaptive-gate scalar can be changed in the current state.
     * @param pointer JSON pointer to the existing gate setting.
     * @return True for a supported scalar while editing is enabled.
     */
    bool CanEditExternal(std::string const& pointer) const noexcept;
    /** @brief Validate a staged copy with the native provider before atomically saving. */
    bool Save();
    void Revert();
    std::string const& Status() const noexcept { return status_; }
    /**
     * @brief Why the scenario file or the environment module cannot be used, in plain words.
     * @return No problem when both can be used, or when the project has no scenario file.
     */
    ViewProblem EnvironmentProblem() const;
    /**
     * @brief Why the curriculum the project declares cannot be read, in plain words.
     * @return No problem when it reads, or when the project declares none.
     */
    ViewProblem CurriculumProblem() const;
    /** @brief Reload the configured source files, retaining read errors for display. */
    void Reload();
    /** @brief Reads again the status the curriculum run by ppokit-run publishes; the files being edited are left alone. */
    void ReloadCurriculumStatus();
    void DrawEnvironment();
    /**
     * @brief Header of the Curriculum page of a project that declares a curriculum: title,
     *        purpose, and Revert and Save when the Studio may change it. Drawn apart so that
     *        the caller may put the switch of the curriculum under it.
     */
    void DrawCurriculumHeader();
    /** @brief Under the header: where the declared curriculum stands, its stages as a form, its files. */
    void DrawCurriculum();
    /** @brief Whether the Studio may change values of the curriculum the project declares. */
    bool CurriculumEditable() const noexcept;
    void DrawLearnerSettings() const;
    /**
     * @brief The status the curriculum run by ppokit-run last published
     *        ("ppokit.curriculum-status/1"); null without such a curriculum or before its first run.
     */
    nlohmann::ordered_json const& CurriculumStatus() const noexcept { return externalProgress_; }

private:
    /** @brief Snapshot the committed metadata when opening or refreshing the native curriculum. */
    void ReloadPublishedState();
    void DrawPublishedState() const;
    /** @brief The curriculum ppokit-run executes: where it stands, then its stages as a form. */
    void DrawCommonCurriculum();
    /** @brief The curriculum an environment keeps in its scenario: its section as a form, then the published state. */
    void DrawNativeCurriculum();
    /** @brief What the last Save of the curriculum answered. */
    void DrawCurriculumSaveStatus() const;
    /** @brief Stage, promotion rule and last decision of the common curriculum, in sentences. */
    void DrawCurriculumProgress() const;
    /** @brief Under the header of Environment: the search, the editable settings by group, then the whole file. */
    void DrawEnvironmentSettings();
    /**
     * @brief One group of editable settings: a section with a row per setting that matches the search.
     * @return True when the group has a setting to show.
     */
    bool DrawEnvironmentGroup(EditableGroup const& group, std::string const& wanted, SettingsFormAccess& access);
    /** @brief The scenario file as it is, read only, with its path and its module. */
    void DrawWholeScenario(std::filesystem::path const& path);
    bool SaveScenario();
    bool SaveExternal();
    void RevertExternal();

    schema::Project const& project_;
    nlohmann::ordered_json scenario_;
    nlohmann::ordered_json savedScenario_;
    std::shared_ptr<environment::EnvironmentLibrary const> provider_;
    std::string providerError_;
    bool dirty_ = false;
    bool editingAllowed_ = true;
    std::string status_;
    /** @brief True when status_ is a refusal of the last Save. */
    bool statusIsError_ = false;
    /** @brief Text of "Find a setting", and whether the whole file is shown. */
    std::array<char, 64> find_{};
    bool wholeFileShown_ = false;
    /** @brief Whether the status file of the common curriculum is shown as written. */
    bool progressFileShown_ = false;
    nlohmann::ordered_json learnerSettings_;
    std::string scenarioError_;
    std::string learnerError_;
    std::string curriculumError_;
    nlohmann::ordered_json externalCurriculum_;
    nlohmann::ordered_json savedExternalCurriculum_;
    bool externalDirty_ = false;
    nlohmann::ordered_json externalProgress_;
    std::string externalCurriculumError_;
    std::string externalProgressError_;
    std::optional<std::uint64_t> stateUpdate_;
    nlohmann::ordered_json publishedState_;
    std::string stateError_;
};
} // namespace ppokit::studio
