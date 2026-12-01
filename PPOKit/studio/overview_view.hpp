/**
 * @file PPOKit/studio/overview_view.hpp
 * @brief The Overview answers one question: where does my project stand?
 * @details One block, "Last training": when it ran and for how long, the curve of the mean
 * episode reward, then three figures (BEST, LATEST, the last evaluation) and, only for a
 * project that has a curriculum, one line saying the stage it stands at. A project that was
 * never trained shows nothing: Train is in the top bar.
 *
 * The figures are built by the functions below from what the project folder holds; drawing
 * needs current ImGui and ImPlot contexts.
 */
#pragma once

#include "ppokit/editor/run_series.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <nlohmann/json.hpp>

#include <ctime>
#include <optional>
#include <string>

namespace ppokit::studio {

/** @brief One figure of the Overview: a value, and a line that says what it means. */
struct OverviewFigure final
{
    /** @brief The figure ("0.95", "4210", "passed"), or a dash when there is none yet. */
    std::string value;
    /** @brief What the figure means ("success_rate · update 4200", "Train resumes here"). */
    std::string note;
};

/** @brief Where the curriculum of the project stands, on one line. */
struct OverviewCurriculum final
{
    /** @brief "stage 3 / 6 · downwind", followed by "· completed" once the last stage is passed. */
    std::string stage;
    /** @brief Share of the last episodes that succeeded (0 to 1), when the curriculum counts them. */
    std::optional<float> progress;
    /** @brief The same share and the one that promotes ("78 % / 92 %"); empty without them. */
    std::string figures;
};

/** @brief What the Overview shows. */
struct OverviewModel final
{
    /** @brief False for a project that was never trained: nothing is drawn. */
    bool trained = false;
    /** @brief When the last training wrote its journal ("today 06:10"). */
    std::string when;
    /** @brief How long the training ran ("2 h 04 min"). */
    std::string duration;
    /** @brief Mean episode return, update by update. */
    editor::Series meanReturn;
    OverviewFigure best;
    OverviewFigure latest;
    OverviewFigure evaluation;
    /** @brief Absent for a project without curriculum, or with its curriculum switched off. */
    std::optional<OverviewCurriculum> curriculum;
};

/**
 * @brief When a file was written, for a reader: "today 06:10", "yesterday 18:42", else the
 *        date and the time ("2026-11-30 09:15"). Local time.
 * @param written When the file was written.
 * @param now The current time.
 */
std::string WhenText(std::time_t written, std::time_t now);

/**
 * @brief The BEST figure: the value of the metric that ranks the BEST, and its update.
 * @param best The BEST of the suite, if a campaign promoted one.
 * @param rankedBy First metric of the suite's ranking; empty ranks by the success rate.
 */
OverviewFigure BestFigure(std::optional<eval::BestRecord> const& best, std::string const& rankedBy);

/**
 * @brief The LATEST figure: the update of the training checkpoint, and what Train does with it.
 * @param checkpoint The checkpoint on disk, if there is one.
 * @param start What the launch settings ask of it.
 */
OverviewFigure LatestFigure(std::optional<editor::TrainCheckpoint> const& checkpoint, editor::TrainStart start);

/** @brief The last evaluation of the run: "passed" or "failed", its suite and its update. */
OverviewFigure EvaluationFigure(runtime::RunLog const& log);

/**
 * @brief The curriculum line, from the status ppokit-run publishes ("ppokit.curriculum-status/1").
 * @return Nothing when `status` is not such a document.
 */
std::optional<OverviewCurriculum> CurriculumLine(nlohmann::ordered_json const& status);

/**
 * @brief Draws the Overview in the current ImGui window; nothing for a project never trained.
 * @return True when "Open run" was clicked.
 */
bool DrawOverview(OverviewModel const& model);

} // namespace ppokit::studio
