/**
 * @file PPOKit/studio/train_settings_view.hpp
 * @brief ImGui editor of a train.json: PPO parameters and probes on the Training page, and
 *        its curriculum (when the task is known) on the Curriculum page.
 * @details The Training page reads from top to bottom in one column. A status line says
 * whether the values work together, or what to change. Then the five settings that matter
 * most (learning rate, horizon, data per update, exploration, parallel environments), each
 * with a sentence that explains it, a widget suited to the value (logarithmic slider for
 * learning rates, halve/double for sizes) and its state: "default", or the default value
 * with a Reset link once the file sets it. The other settings are behind "Show advanced
 * settings", summed up on one line while hidden. A setting a warning is about is written in
 * amber; its tooltip keeps the detail. Ctrl+S saves, Ctrl+Z / Ctrl+Y undo and redo.
 *
 * Needs a current ImGui context, nothing else (the tests run it headless).
 */
#pragma once

#include "curriculum_view.hpp"

#include "ppokit/editor/train_settings_document.hpp"

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class TrainSettingsView final
{
public:
    /**
     * @brief Edits `path`; a missing file is created by the first save.
     * @param task The task of the run: with it, DrawCurriculum edits the stages.
     * @param separateTeamNetworks True when the team backend optimizes actor and critic separately.
     * @throws schema::SchemaError for an invalid file (reported before the window opens).
     */
    explicit TrainSettingsView(std::filesystem::path path, std::optional<schema::TaskSchema> task = std::nullopt,
        bool separateTeamNetworks = false);
    TrainSettingsView(TrainSettingsView const&) = delete;
    TrainSettingsView& operator=(TrainSettingsView const&) = delete;

    /** @brief Draws the Training page (PPO and GAE parameters, probes, remarks) in the current ImGui window. */
    void Draw();
    /** @brief Draws the Curriculum page: the curriculum editor of the same document, with Revert and Save. */
    void DrawCurriculum();
    /** @brief The curriculum editor of the page, for tests and for opening a stage. */
    CurriculumView& Curriculum() noexcept { return curriculum_; }
    /** @brief Prevent edits, including keyboard shortcuts, while a process is active. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }

    editor::TrainSettingsDocument& Document() noexcept { return document_; }
    bool Dirty() const noexcept { return document_.Dirty(); }
    /** @brief Writes the file; on failure the message is shown and false returned. */
    bool Save();
    /** @brief Reloads the file from disk, dropping unsaved changes. */
    void Revert();
    std::string const& Status() const noexcept { return status_; }
    /**
     * @brief Brings a setting into view at the next Draw and marks its row, for a link that
     *        says to change it (a verdict of Run). The advanced settings open when it is one of them.
     * @param parameter The setting to show.
     */
    void Focus(core::PpoParameter parameter);
    /** @brief The setting marked by Focus, until another page is shown or it is changed. */
    std::optional<core::PpoParameter> Focused() const noexcept { return focused_; }
    /** @brief Shows or hides the advanced settings, as a click on their link would. */
    void SetAdvancedShown(bool shown) noexcept { advancedShown_ = shown; }
    bool AdvancedShown() const noexcept { return advancedShown_; }

private:
    void HandleShortcuts();
    /** @brief Title, purpose, and the actions of the page: Reset to defaults, Revert, Save. */
    void DrawHeader();
    /** @brief The warnings on the values, or one line saying they work together. */
    void DrawVerdict();
    /** @brief The values of the advanced settings on one line ("lambda 0.95 · epochs 10"). */
    std::string AdvancedSummary() const;
    /** @brief Title, purpose, Revert and Save of the Curriculum page. */
    void DrawCurriculumHeader();
    /** @brief State of the file for a header: a new file, unsaved changes, or the last save. */
    std::string HeaderNote() const;
    /** @brief Under a header: the refusal of the last Save, and why the page is read-only. */
    void DrawHeaderState();
    /** @brief One setting: its name and explanation, its value, then "default" or the default with Reset. */
    void DrawRow(core::PpoParameter parameter);
    /** @brief The value widget; true when the user changed the value. */
    bool DrawValue(core::PpoParameter parameter, double& value);
    /** @brief The row of the probes: on or off, and their interval. */
    void DrawProbes();
    void DrawAdvice();
    /** @brief Recomputes the remarks and the warned parameters (when the document changed). */
    void Analyse();

    std::filesystem::path path_;
    editor::TrainSettingsDocument document_;
    std::vector<editor::PpoAdvice> advice_;
    /** @brief Text of the document the remarks were computed for. */
    std::string analysedText_;
    std::array<bool, core::PpoParameterCount> warned_{};
    std::string status_;
    bool statusIsError_ = false;
    bool editingAllowed_ = true;
    bool separateTeamNetworks_ = false;
    /** @brief Whether the settings rarely needed are shown. */
    bool advancedShown_ = false;
    /** @brief Setting a link asked to show, and whether its row still has to be scrolled into view. */
    std::optional<core::PpoParameter> focused_;
    bool scrollToFocused_ = false;
    /** @brief Screen position of the row of the focused setting in the frame being drawn. */
    std::optional<float> focusedRowY_;
    CurriculumView curriculum_;
};

} // namespace ppokit::studio
