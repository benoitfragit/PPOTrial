/**
 * @file PPOKit/studio/overview_view.cpp
 * @brief The Overview: the last training of the project, on one screen.
 */
#include "overview_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Shown in place of a figure that does not exist yet. */
constexpr char NoFigure[] = "\xE2\x80\x94";
/** @brief Separator of the parts of a line ("validation · update 4200"). */
constexpr char Dot[] = " \xC2\xB7 ";
/** @brief The title of the block is this much larger than body text. */
constexpr float TitleScale = 1.3F;
/** @brief A figure is this much larger than body text. */
constexpr float FigureScale = 1.3F;
/** @brief Height of the curve, in pixels at the studio font size. */
constexpr float CurveHeight = 190.F;
/** @brief Widest progress bar of the curriculum line, in font sizes. */
constexpr float CurriculumBarInEms = 16.F;
/** @brief Seconds in a day. */
constexpr std::time_t Day = 24 * 60 * 60;

/** @brief `time` as local calendar time. */
std::tm LocalTime(std::time_t time)
{
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    return local;
}

bool SameDay(std::tm const& first, std::tm const& second) noexcept
{
    return first.tm_year == second.tm_year && first.tm_yday == second.tm_yday;
}

/** @brief A value of a report with three significant digits ("0.95", "547"). */
std::string FigureText(double value)
{
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%.3g", value);
    return text.data();
}

/** @brief A share as a whole percentage ("78 %"). */
std::string PercentText(double share)
{
    return std::to_string(static_cast<int>(std::lround(share * 100.))) + " %";
}

/**
 * @brief Value of a metric of a report: a built-in one, or an aggregate of the episode
 *        metrics ("stopped.rate").
 * @return Nothing when the report has no such metric.
 */
std::optional<double> MetricOf(eval::EvaluationReport const& report, std::string const& name)
{
    for (eval::NamedValue const& aggregate : report.aggregates)
    {
        if (aggregate.name == name)
        {
            return aggregate.value;
        }
    }
    try
    {
        return report.Metric(name);
    }
    catch (std::invalid_argument const&)
    {
        return std::nullopt;
    }
}

/** @brief A whole number of a status document, or nothing when the field is absent or of another type. */
std::optional<std::size_t> CountOf(Json const& object, char const* field)
{
    auto const found = object.find(field);
    if (found == object.end() || !found->is_number_unsigned())
    {
        return std::nullopt;
    }
    return found->get<std::size_t>();
}

/** @brief One figure: its caption, the value in the monospace font, then what it means. */
void DrawFigure(char const* caption, OverviewFigure const& figure)
{
    ImGui::TextColored(FaintText, "%s", caption);
    PushMonoFont();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * FigureScale);
    ImGui::TextUnformatted(figure.value.c_str());
    ImGui::PopFont();
    PopMonoFont();
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TextWrapped("%s", figure.note.c_str());
    ImGui::PopStyleColor();
}

/** @brief The curve of the mean episode reward, without legend: its caption says what it is. */
void DrawCurve(editor::Series const& series)
{
    ImGui::TextColored(MutedText, "Mean episode reward");
    float const height = CurveHeight * ImGui::GetFontSize() / StudioFontSize;
    constexpr ImPlotFlags flags = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect
        | ImPlotFlags_NoMouseText;
    if (!ImPlot::BeginPlot("##mean-episode-reward", ImVec2(-1.F, height), flags))
    {
        return;
    }
    ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
    ImPlot::SetNextLineStyle(PrimaryAccent);
    ImPlot::PlotLine("Mean episode reward", series.updates.data(), series.values.data(),
        static_cast<int>(series.values.size()), ImPlotLineFlags_SkipNaN);
    ImPlot::EndPlot();
}

/** @brief The three figures side by side, between two thin lines. */
void DrawFigures(OverviewModel const& model)
{
    ImGui::Separator();
    if (ImGui::BeginTable("##figures", 3, ImGuiTableFlags_SizingStretchSame))
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        DrawFigure("BEST", model.best);
        ImGui::TableNextColumn();
        DrawFigure("LATEST", model.latest);
        ImGui::TableNextColumn();
        DrawFigure("Last evaluation", model.evaluation);
        ImGui::EndTable();
    }
}

/** @brief One line: the stage, a thin bar of the progress towards the next one, and the two shares. */
void DrawCurriculum(OverviewCurriculum const& curriculum)
{
    ImGui::Separator();
    ImGui::TextColored(MutedText, "Curriculum");
    ImGui::SameLine();
    MonoText(curriculum.stage.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (!curriculum.progress)
    {
        return;
    }
    ImGui::SameLine();
    float const figuresWidth = ImGui::CalcTextSize(curriculum.figures.c_str()).x + ImGui::GetStyle().ItemSpacing.x;
    float const width = std::min(ImGui::GetContentRegionAvail().x - figuresWidth,
        ImGui::GetFontSize() * CurriculumBarInEms);
    ThinBar(*curriculum.progress, std::max(0.F, width));
    ImGui::SameLine();
    MonoText(curriculum.figures.c_str(), FaintText);
}

} // namespace

std::string WhenText(std::time_t written, std::time_t now)
{
    std::tm const local = LocalTime(written);
    std::array<char, 32> text{};
    char const* format = "%Y-%m-%d %H:%M";
    if (SameDay(local, LocalTime(now)))
    {
        format = "today %H:%M";
    }
    else if (SameDay(local, LocalTime(now - Day)))
    {
        format = "yesterday %H:%M";
    }
    std::strftime(text.data(), text.size(), format, &local);
    return text.data();
}

OverviewFigure BestFigure(std::optional<eval::BestRecord> const& best, std::string const& rankedBy)
{
    if (!best)
    {
        return {NoFigure, "No BEST yet: an evaluation that passes promotes one."};
    }
    std::string const update = "update " + std::to_string(best->update);
    std::optional<double> const ranked = rankedBy.empty() ? std::nullopt : MetricOf(best->report, rankedBy);
    if (ranked)
    {
        return {FigureText(*ranked), rankedBy + Dot + update};
    }
    return {FigureText(best->report.successRate), std::string("success rate") + Dot + update};
}

OverviewFigure LatestFigure(std::optional<editor::TrainCheckpoint> const& checkpoint, editor::TrainStart start)
{
    if (!checkpoint || !checkpoint->update)
    {
        return {NoFigure, "No checkpoint: Train starts a new training."};
    }
    char const* const note = start == editor::TrainStart::Fresh ? "Train starts over (launch settings)."
                                                                : "Train resumes here";
    return {std::to_string(*checkpoint->update), note};
}

OverviewFigure EvaluationFigure(runtime::RunLog const& log)
{
    if (log.evaluations.empty())
    {
        return {NoFigure, "No evaluation ran during this training."};
    }
    runtime::EvaluationRecord const& last = log.evaluations.back();
    return {last.passed ? "passed" : "failed", last.suite + Dot + "update " + std::to_string(last.update)};
}

std::optional<OverviewCurriculum> CurriculumLine(Json const& status)
{
    if (!status.is_object() || status.value("schema", std::string{}) != "ppokit.curriculum-status/1")
    {
        return std::nullopt;
    }
    std::optional<std::size_t> const index = CountOf(status, "index");
    std::optional<std::size_t> const count = CountOf(status, "count");
    if (!index || !count)
    {
        return std::nullopt;
    }
    OverviewCurriculum line;
    line.stage = "stage " + std::to_string(*index + 1) + " / " + std::to_string(*count);
    std::string const name = status.value("stage", std::string{});
    if (!name.empty())
    {
        line.stage += Dot + name;
    }
    if (status.value("completed", false))
    {
        line.stage += std::string(Dot) + "completed";
        return line;
    }
    // A curriculum that promotes on the episodes of the training counts them in a window.
    auto const window = status.find("window");
    auto const criterion = status.find("criterion");
    if (window == status.end() || !window->is_object() || criterion == status.end() || !criterion->is_object())
    {
        return line;
    }
    std::optional<std::size_t> const episodes = CountOf(*window, "episodes");
    std::optional<std::size_t> const successes = CountOf(*window, "successes");
    auto const threshold = criterion->find("threshold");
    if (!episodes || !successes || *episodes == 0 || threshold == criterion->end() || !threshold->is_number())
    {
        return line;
    }
    double const share = static_cast<double>(*successes) / static_cast<double>(*episodes);
    line.progress = static_cast<float>(std::clamp(share, 0., 1.));
    line.figures = PercentText(share) + " / " + PercentText(threshold->get<double>());
    return line;
}

bool DrawOverview(OverviewModel const& model)
{
    if (!model.trained)
    {
        // Nothing to say about a project that was never trained: Train is in the top bar.
        return false;
    }
    bool openRun = false;
    if (BeginViewColumn("overview"))
    {
        float const lineStart = ImGui::GetCursorPosX();
        float const available = ImGui::GetContentRegionAvail().x;
        TitleText("Last training", TitleScale);
        ImGui::SameLine();
        std::string const when = model.when + Dot + model.duration;
        ImGui::TextColored(FaintText, "%s", when.c_str());
        ImGui::SameLine(lineStart + available - ImGui::CalcTextSize("Open run").x);
        openRun = ImGui::TextLink("Open run");
        ImGui::Spacing();
        DrawCurve(model.meanReturn);
        DrawFigures(model);
        if (model.curriculum)
        {
            DrawCurriculum(*model.curriculum);
        }
    }
    EndViewColumn();
    return openRun;
}

} // namespace ppokit::studio
