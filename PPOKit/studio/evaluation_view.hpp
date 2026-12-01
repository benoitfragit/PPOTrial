/**
 * @file PPOKit/studio/evaluation_view.hpp
 * @brief ImGui editor of the evaluation suites of a project (eval/<suite>.json), and their results.
 * @details One column, from top to bottom:
 * - the header: "Evaluate now", Revert and Save;
 * - one tab per suite, and "+ Add suite";
 * - the results of the selected suite first: its BEST, the last evaluation on demand, then
 *   the campaigns of the training journal, latest first (the conditions in the header, the
 *   values in the cells, "passed" or the first condition that failed in plain words);
 * - its rules, as sentences to fill in: the scenarios played (seeds, episodes per seed),
 *   the conditions for a campaign to pass (a metric among the built-in ones and the episode
 *   metrics of task.json, "is at least" or "is at most", a threshold), whether a campaign
 *   runs every N updates during training and the further conditions for the training to be
 *   finished, then the ordered criteria that decide whether a passing campaign replaces the
 *   BEST. A status line says whether ppokit-run would accept the suite (its parser's own
 *   message).
 * Save writes the suites; a suite training would refuse is never saved.
 *
 * Needs a current ImGui context, nothing else (the tests run it headless).
 */
#pragma once

#include "view_layout.hpp"

#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/policy_reference.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class EvaluationView final
{
public:
    /**
     * @param folder The eval/ folder of the project (created by the first save).
     * @param checkpoints The checkpoints folder, where the BEST manifests are.
     * @param metrics Episode metrics of the task.
     * @param references Archived actors supplied by the project catalog.
     * @throws schema::SchemaError for a suite file that does not read.
     */
    EvaluationView(std::filesystem::path folder, std::filesystem::path checkpoints,
        std::vector<schema::EpisodeMetric> metrics, std::vector<schema::PolicyReference> const& references = {});

    /**
     * @brief Draws the page.
     * @param journal The campaigns of the run (null without one).
     * @param canEvaluate Whether "Evaluate now" may start an evaluation.
     * @return True when "Evaluate now" was clicked: the caller starts the evaluation.
     */
    bool Draw(runtime::RunLog const* journal, bool canEvaluate);

    editor::EvaluationDocument& Document() noexcept { return document_; }
    bool Dirty() const { return document_.Dirty(); }
    /** @brief Temporarily blocks suite mutations and persistence while a run is active. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief Writes the suites; on failure the message is shown and false returned. */
    bool Save();
    void Revert();
    /** @brief Reread the last completed evaluation and the verified BEST on the next frame. */
    void RefreshResults() noexcept;
    std::string const& Status() const noexcept { return status_; }
    std::size_t Selected() const noexcept { return selected_; }
    void Select(std::size_t suite) noexcept { selected_ = suite; }
    /** @brief Shows every campaign of the journal, or the latest ones only. */
    void SetAllCampaignsShown(bool shown) noexcept { allCampaignsShown_ = shown; }
    /** @brief Shows or hides the editor of the BEST criteria, as the link "Change" does. */
    void SetRankingShown(bool shown) noexcept { rankingShown_ = shown; }

    /** @brief Where the last frame drew its controls, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        /** @brief The button "+ Add suite". */
        ImVec2 addSuite;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Title, purpose, Evaluate now, Revert and Save; true when "Evaluate now" was clicked. */
    bool DrawHeader(bool canEvaluate);
    /** @brief One tab per suite, then "+ Add suite". */
    void DrawSuiteTabs();
    /** @brief The BEST, the last evaluation on demand and the campaigns of the journal, latest first. */
    void DrawResults(editor::EditableSuite const& suite, runtime::RunLog const* journal);
    /** @brief The table of campaigns, the latest ones or all of them. */
    void DrawCampaigns(std::vector<runtime::EvaluationRecord const*> const& campaigns);
    /** @brief One campaign: its update, the value of each condition, its goal, its result. */
    void DrawCampaignRow(runtime::EvaluationRecord const& campaign, bool withGoal);
    /** @brief The rules of a suite as sentences, then Duplicate and Remove. */
    void DrawRules(editor::EditableSuite& suite);
    void DrawCampaign(editor::EditableSuite& suite);
    /**
     * @brief Conditions in the flow of a sentence: metric, comparison, threshold, "x", then "+ condition".
     * @param afterOthers True when the sentence already states a condition: the first one here follows an "and".
     */
    void DrawConditions(FillInSentence& sentence, char const* id, std::vector<editor::EditableGate>& conditions,
        bool afterOthers);
    void DrawGates(editor::EditableSuite& suite);
    void DrawTraining(editor::EditableSuite& suite);
    void DrawRanking(editor::EditableSuite& suite);
    void DrawVerdict();
    /** @brief Display the last on-demand report, reading its file only after a change. */
    void DrawSavedEvaluation(std::filesystem::path const& file, std::string const& suite);
    void DrawBest(std::string const& suite);
    /** @brief Rereads the BEST manifest of `suite` when it is another suite or the file changed. */
    void RefreshBest(std::string const& suite);
    /** @brief A combo of the metric names; true when changed. */
    bool MetricCombo(char const* id, std::string& metric) const;

    editor::EvaluationDocument document_;
    std::filesystem::path checkpoints_;
    std::size_t selected_ = 0;
    std::string status_;
    bool statusIsError_ = false;
    bool editingAllowed_ = true;
    bool allCampaignsShown_ = false;
    bool rankingShown_ = false;
    Hotspots hotspots_;
    /** @brief The BEST manifest last read, its suite and its date: not reread every frame. */
    std::string bestSuite_;
    std::filesystem::file_time_type bestTime_{};
    std::optional<eval::BestRecord> best_;
    std::string bestError_;
    std::optional<schema::PolicyReference> historicalBest_;
    std::filesystem::path bestFile_;
    std::filesystem::file_time_type bestFileTime_{};
    std::filesystem::path evaluationFile_;
    std::filesystem::file_time_type evaluationTime_{};
    std::optional<eval::SavedEvaluation> savedEvaluation_;
    std::string evaluationError_;
};

} // namespace ppokit::studio
