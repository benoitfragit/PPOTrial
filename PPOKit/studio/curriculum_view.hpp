/**
 * @file PPOKit/studio/curriculum_view.hpp
 * @brief ImGui editor of the curriculum of a train.json: whether there is one, its stages,
 *        their draw rules, a preview.
 * @details From top to bottom: the switch "Use a curriculum" (off: only the explanation);
 * the stages in training order, as a row of buttons linked by arrows, and "+ Add stage";
 * the promotion rule as a sentence to fill in (threshold, window, rehearsal share); then the
 * selected stage: its name, its own window or threshold when it has one, and one row per
 * scenario setting it changes (how it is drawn, its values, where they sit within the
 * limits of the setting). The settings left at their task default are counted in one line
 * and shown by "Show all". Preview, Duplicate, Move earlier, Move later and Remove act on
 * the selected stage. When training would refuse the curriculum, a status line says why
 * (the training parser's own message).
 *
 * Edits go through the TrainSettingsDocument, so Save, Undo and Redo of the settings view
 * apply to them. Needs a current ImGui and ImPlot context.
 */
#pragma once

#include "ppokit/editor/curriculum_editing.hpp"
#include "ppokit/editor/train_settings_document.hpp"

#include <imgui.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class CurriculumView final
{
public:
    /** @param document A document with a task attached; it must outlive the view. */
    explicit CurriculumView(editor::TrainSettingsDocument& document) noexcept : document_(document) {}

    void Draw();

    void SelectStage(std::size_t stage) noexcept { selected_ = stage; }
    /**
     * @brief Switches the curriculum on or off, as the "Use a curriculum" box does.
     * @param used On: the stages set aside by the last switch off come back, else one stage
     *        "start" is created. Off: the stages leave the document (one undo step).
     */
    void SetUsed(bool used);
    /** @brief Shows every scenario setting of the selected stage, or only those it changes. */
    void SetAllShown(bool shown) noexcept { allShown_ = shown; }
    /** @brief Shows or hides the histograms of the selected stage. */
    void SetPreviewShown(bool shown) noexcept { previewShown_ = shown; }

    /** @brief Where the last frame drew its controls, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        /** @brief The box "Use a curriculum". */
        ImVec2 use;
        /** @brief The button of the first stage, and "+ Add stage" at the end of the row. */
        ImVec2 firstStage;
        ImVec2 addStage;
        /** @brief The link "Show all" and the button "Remove" of the selected stage. */
        ImVec2 showAll;
        ImVec2 remove;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    void DrawSwitch();
    void DrawExplanation();
    void DrawStatus();
    void DrawStages();
    void DrawPromotion();
    void DrawStage();
    /** @brief Own window and own threshold of a stage; true when changed. */
    bool DrawOwnRule(editor::EditableStage& stage, editor::EditableCurriculum const& curriculum);
    /** @brief Draw rule and values of one parameter; true when changed. */
    bool DrawSampler(schema::ScenarioParameter const& parameter, editor::EditableSampler& sampler);
    /** @brief "N other settings keep their default value." and the link that shows them. */
    void DrawOthers(std::size_t kept);
    void DrawStageActions();
    void DrawPreview();
    /** @brief Writes an edited copy back to the document, one undo step. */
    void Commit(editor::EditableCurriculum curriculum);
    /** @brief True while the widget being edited was already held last frame (one undo step per gesture). */
    bool Continuing() const noexcept;

    editor::TrainSettingsDocument& document_;
    std::size_t selected_ = 0;
    /** @brief The stages as they were when the curriculum was switched off, for switching it on again. */
    std::optional<editor::EditableCurriculum> setAside_;
    bool allShown_ = false;
    bool previewShown_ = false;
    Hotspots hotspots_;
    /** @brief Status and preview are recomputed only when the text or the stage changes. */
    std::string checkedText_;
    std::string problem_;
    std::string previewText_;
    std::size_t previewStage_ = 0;
    std::vector<editor::ParameterPreview> preview_;
    bool activeLastFrame_ = false;
};

} // namespace ppokit::studio
