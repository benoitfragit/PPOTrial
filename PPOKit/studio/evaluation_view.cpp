/**
 * @file PPOKit/studio/evaluation_view.cpp
 * @brief Drawing of the evaluation suites editor and of their campaigns.
 */
#include "evaluation_view.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief A suite name: letters, digits and '_', as the suite file requires. */
constexpr std::size_t NameCapacity = 64;
/** @brief Campaigns of the journal shown for a suite until "Show all", most recent first. */
constexpr std::size_t ShownCampaigns = 5;

/** @brief File change marker used to avoid reading the policy or its manifest in every frame. */
std::filesystem::file_time_type FileTime(std::filesystem::path const& file) noexcept
{
    if (file.empty()) return std::filesystem::file_time_type::min();
    std::error_code error;
    return std::filesystem::last_write_time(file, error);
}

/** @brief The text of a value: "n/a" for NaN (a metric that never applied). */
std::string ValueText(double value)
{
    if (!std::isfinite(value))
    {
        return "n/a";
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

/** @brief "stopped.rate below 0.92": what a condition that does not hold says, in plain words. */
std::string Shortfall(std::string const& metric, bool atLeast, double threshold)
{
    return metric + (atLeast ? " below " : " above ") + ValueText(threshold);
}

/** @brief "passed", or "failed: stopped.rate below 0.92" with the first condition that does not hold. */
std::string CampaignResult(runtime::EvaluationRecord const& campaign)
{
    if (campaign.passed)
    {
        return "passed";
    }
    std::string reason;
    std::size_t others = 0;
    for (runtime::EvaluationGate const& gate : campaign.gates)
    {
        if (gate.passed)
        {
            continue;
        }
        if (reason.empty())
        {
            reason = Shortfall(gate.metric, gate.comparison == ">=", gate.threshold);
        }
        else
        {
            ++others;
        }
    }
    if (reason.empty())
    {
        return "failed";
    }
    return "failed: " + reason + (others == 0 ? "" : " (+" + std::to_string(others) + " more)");
}

/** @brief "passed", or "failed: ..." with the first condition of a saved report that does not hold. */
std::string ReportResult(eval::EvaluationReport const& report)
{
    if (report.Passed())
    {
        return "passed";
    }
    for (auto const& gate : report.gates)
    {
        if (!gate.passed)
        {
            return "failed: "
                + Shortfall(gate.gate.metric, gate.gate.comparison == eval::Comparison::GreaterOrEqual, gate.gate.threshold);
        }
    }
    return "failed";
}

/** @brief Swaps elements `index` and `index + offset` when both exist. */
template<typename Item>
void Move(std::vector<Item>& items, std::size_t index, int offset)
{
    std::size_t const other = index + static_cast<std::size_t>(offset);
    if (offset < 0 && index == 0)
    {
        return;
    }
    if (other < items.size())
    {
        std::swap(items[index], items[other]);
    }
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

EvaluationView::EvaluationView(std::filesystem::path folder, std::filesystem::path checkpoints,
    std::vector<schema::EpisodeMetric> metrics, std::vector<schema::PolicyReference> const& references)
    : document_(std::move(folder), std::move(metrics)), checkpoints_(std::move(checkpoints))
{
    for (auto const& ref : references)
        if (ref.role == "HISTORICAL_BEST") historicalBest_ = ref;
}

bool EvaluationView::Save()
{
    if (!editingAllowed_)
    {
        status_ = "Stop the active run before saving evaluation suites.";
        statusIsError_ = true;
        return false;
    }
    std::string error;
    bool const saved = document_.Save(error);
    statusIsError_ = !saved;
    status_ = saved ? "Suites saved." : error;
    return saved;
}

void EvaluationView::Revert()
{
    if (!editingAllowed_)
    {
        status_ = "Stop the active run before reverting evaluation suites.";
        statusIsError_ = true;
        return;
    }
    document_.Revert();
    RefreshResults();
    selected_ = std::min(selected_, document_.Suites().empty() ? 0 : document_.Suites().size() - 1);
    status_ = "Reloaded from the files.";
    statusIsError_ = false;
}

void EvaluationView::RefreshResults() noexcept
{
    bestSuite_.clear();
    evaluationFile_.clear();
}

bool EvaluationView::Draw(runtime::RunLog const* journal, bool canEvaluate)
{
    bool evaluate = false;
    if (BeginViewColumn("evaluation"))
    {
        evaluate = DrawHeader(canEvaluate);
        DrawSuiteTabs();
        if (document_.Suites().empty())
        {
            MutedWrapped("No evaluation suite yet. A suite plays a policy on seeds training never uses and checks its "
                         "metrics. Select \"+ Add suite\", review its rules, save, then use Evaluate now.");
        }
        else
        {
            selected_ = std::min(selected_, document_.Suites().size() - 1);
            editor::EditableSuite& suite = document_.Suite(selected_);
            DrawResults(suite, journal);
            ImGui::BeginDisabled(!editingAllowed_);
            DrawRules(suite);
            ImGui::EndDisabled();
        }
    }
    EndViewColumn();
    return evaluate;
}

bool EvaluationView::DrawHeader(bool canEvaluate)
{
    std::string note;
    if (document_.Dirty())
    {
        note = "Unsaved changes";
    }
    else if (!statusIsError_)
    {
        note = status_;
    }
    bool const changed = editingAllowed_ && document_.Dirty();
    std::optional<std::size_t> const action = ViewHeader("Evaluation",
        "Checks the agent on scenarios it never trained on, and decides which policy is kept as BEST.",
        {{"Evaluate now", "Play the campaigns of the suites on the trained policy. Unsaved changes are saved first.",
             canEvaluate && !document_.Suites().empty()},
            {"Revert", "Drop the unsaved changes and read the files again.", changed},
            {"Save", "Write the suites; a suite ppokit-run would refuse is not saved.", changed, true}},
        note.empty() ? nullptr : note.c_str());
    if (action == std::optional<std::size_t>(1))
    {
        Revert();
    }
    else if (action == std::optional<std::size_t>(2))
    {
        Save();
    }
    if (statusIsError_ && !status_.empty())
    {
        StatusLine(editor::Health::Watch, "The suites were not saved.", status_.c_str());
    }
    if (!editingAllowed_)
    {
        MutedWrapped("Read-only while a process is running.");
    }
    return action == std::optional<std::size_t>(0);
}

void EvaluationView::DrawSuiteTabs()
{
    ImGuiStyle const& style = ImGui::GetStyle();
    for (std::size_t index = 0; index < document_.Suites().size(); ++index)
    {
        editor::EditableSuite const& suite = document_.Suites()[index];
        std::string const label = suite.name + "###suite-" + std::to_string(index);
        float const width = ImGui::CalcTextSize(suite.name.c_str()).x + style.FramePadding.x * 2.F;
        if (index > 0 && FitsOnTheLine(width))
        {
            ImGui::SameLine();
        }
        std::string const help = suite.duringTraining
            ? "Runs during training, every " + std::to_string(suite.everyUpdates) + " updates, and on demand."
            : "Runs on demand only (Evaluate now).";
        if (ToggleChip(label.c_str(), index == selected_, help.c_str()))
        {
            selected_ = index;
        }
    }
    char const* const add = "+ Add suite";
    if (!document_.Suites().empty() && FitsOnTheLine(ImGui::CalcTextSize(add).x + style.FramePadding.x * 2.F))
    {
        ImGui::SameLine();
    }
    ImGui::BeginDisabled(!editingAllowed_);
    if (ImGui::Button(add))
    {
        selected_ = document_.Add();
    }
    hotspots_.addSuite = ItemCenter();
    ImGui::EndDisabled();
    ItemTooltip("A new suite: ten seeds, one episode each, success_rate >= 0.9.");
    ImGui::Spacing();
}

void EvaluationView::DrawResults(editor::EditableSuite const& suite, runtime::RunLog const* journal)
{
    SectionHeader("Results", "latest first");
    auto const file = eval::EvaluationReportPath(checkpoints_, suite.name);
    if (file.empty())
    {
        MutedWrapped("The results are filed under the name of the suite: give it a valid name first.");
        return;
    }
    DrawBest(suite.name);
    DrawSavedEvaluation(file, suite.name);
    std::vector<runtime::EvaluationRecord const*> campaigns;
    if (journal != nullptr)
    {
        for (auto record = journal->evaluations.rbegin(); record != journal->evaluations.rend(); ++record)
        {
            if (record->suite == suite.name)
            {
                campaigns.push_back(&*record);
            }
        }
    }
    if (campaigns.empty())
    {
        if (!savedEvaluation_) MutedWrapped("No campaign has been played for this suite yet.");
    }
    else
    {
        DrawCampaigns(campaigns);
    }
    if (ImGui::TextLink("Read the results again")) RefreshResults();
}

void EvaluationView::DrawCampaigns(std::vector<runtime::EvaluationRecord const*> const& campaigns)
{
    bool const anyGoal = std::any_of(campaigns.begin(), campaigns.end(),
        [](runtime::EvaluationRecord const* campaign) { return !campaign->goal.empty(); });
    std::vector<runtime::EvaluationGate> const& gates = campaigns.front()->gates;
    int const columns = 2 + static_cast<int>(gates.size()) + (anyGoal ? 1 : 0);
    if (ImGui::BeginTable("evaluation-campaigns", columns, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp))
    {
        ImGui::TableSetupColumn("Campaign");
        for (runtime::EvaluationGate const& gate : gates)
        {
            // The condition is in the header: the cells keep the values.
            ImGui::TableSetupColumn((gate.metric + " " + gate.comparison + " " + ValueText(gate.threshold)).c_str());
        }
        if (anyGoal)
        {
            ImGui::TableSetupColumn("Goal");
        }
        ImGui::TableSetupColumn("Result");
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        std::size_t const shown = allCampaignsShown_ ? campaigns.size() : std::min(campaigns.size(), ShownCampaigns);
        for (std::size_t row = 0; row < shown; ++row)
        {
            DrawCampaignRow(*campaigns[row], anyGoal);
        }
        ImGui::EndTable();
    }
    if (campaigns.size() <= ShownCampaigns)
    {
        return;
    }
    std::string const label = allCampaignsShown_
        ? std::string("Show the latest campaigns only###all-campaigns")
        : "Show all " + std::to_string(campaigns.size()) + " campaigns###all-campaigns";
    if (ImGui::TextLink(label.c_str()))
    {
        allCampaignsShown_ = !allCampaignsShown_;
    }
    ImGui::SameLine();
}

void EvaluationView::DrawCampaignRow(runtime::EvaluationRecord const& campaign, bool withGoal)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    MonoText(("update " + std::to_string(campaign.update)).c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (best_ && best_->update == campaign.update)
    {
        ImGui::SameLine();
        ImGui::TextColored(PrimaryAccent, "BEST");
        ItemTooltip("The policy of this update is the BEST of the suite.");
    }
    else if (campaign.promoted)
    {
        ImGui::SameLine();
        ImGui::TextColored(FaintText, "was BEST");
        ItemTooltip("This campaign made its policy the BEST; a later one replaced it.");
    }
    for (runtime::EvaluationGate const& gate : campaign.gates)
    {
        ImGui::TableNextColumn();
        MonoText(ValueText(gate.value).c_str(),
            gate.passed ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : HealthColor(editor::Health::Watch));
    }
    if (withGoal)
    {
        ImGui::TableNextColumn();
        if (!campaign.goal.empty())
        {
            ImGui::TextColored(campaign.goalReached ? HealthColor(editor::Health::Good) : MutedText,
                campaign.goalReached ? "reached" : "not yet");
        }
    }
    ImGui::TableNextColumn();
    ImGui::TextColored(HealthColor(campaign.passed ? editor::Health::Good : editor::Health::Watch), "%s",
        CampaignResult(campaign).c_str());
}

void EvaluationView::DrawRules(editor::EditableSuite& suite)
{
    SectionHeader("Rules", "read as sentences, edit the values");
    DrawVerdict();
    char name[NameCapacity];
    std::snprintf(name, sizeof(name), "%s", suite.name.c_str());
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "Name");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 14.F);
    if (ImGui::InputText("##suite-name", name, sizeof(name)))
    {
        suite.name = name;
    }
    ItemTooltip("The file is eval/<name>.json; letters, digits and '_'.");
    DrawCampaign(suite);
    DrawGates(suite);
    DrawTraining(suite);
    DrawRanking(suite);
    ImGui::Spacing();
    if (ImGui::Button("Duplicate suite"))
    {
        selected_ = document_.Duplicate(selected_);
        return;
    }
    ItemTooltip("A copy of this suite, under a free name.");
    ImGui::SameLine();
    if (ImGui::Button("Remove suite"))
    {
        document_.Remove(selected_);
        selected_ = selected_ == 0 ? 0 : selected_ - 1;
    }
    ItemTooltip("Remove this suite; its file is deleted at the next Save.");
}

void EvaluationView::DrawVerdict()
{
    std::string const problem = document_.Problem(selected_);
    if (problem.empty())
    {
        StatusLine(editor::Health::Good, "ppokit-run accepts this suite.");
    }
    else
    {
        StatusLine(editor::Health::Watch, "ppokit-run would refuse this suite.", problem.c_str());
    }
    ImGui::Spacing();
}

void EvaluationView::DrawCampaign(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    if (!suite.seedList.empty())
    {
        std::string const listed = "Play the " + std::to_string(suite.seedList.size()) + " seeds listed in the file,";
        sentence.Text(listed.c_str());
    }
    else
    {
        sentence.Text("Play");
        int count = static_cast<int>(suite.seedCount);
        if (sentence.Whole("##seeds", count, 4.F))
        {
            suite.seedCount = static_cast<std::size_t>(std::max(count, 1));
        }
        ItemTooltip("Number of seeds: the environment is created once per seed.");
        sentence.Text("scenarios, from seed");
        int first = static_cast<int>(std::min<std::uint32_t>(suite.firstSeed, INT32_MAX));
        if (sentence.Whole("##first-seed", first, 6.F))
        {
            suite.firstSeed = static_cast<std::uint32_t>(std::max(first, 0));
        }
        ItemTooltip("Seeds training never uses: the episodes are new to the policy.");
        sentence.Text("on, with");
    }
    int episodes = static_cast<int>(suite.episodesPerSeed);
    if (sentence.Whole("##episodes", episodes, 3.5F))
    {
        suite.episodesPerSeed = static_cast<std::size_t>(std::max(episodes, 1));
    }
    ItemTooltip("Episodes per seed. The environment is created once per seed; each episode knows its place in the "
                "campaign, so the starts can be spread over it.");
    std::string const total = "episode(s) each, never used in training: " + std::to_string(suite.Seeds().size() * suite.episodesPerSeed)
        + " episodes per campaign.";
    sentence.Text(total.c_str());
    if (!suite.seedList.empty() && sentence.Link("Use a range"))
    {
        suite.firstSeed = suite.seedList.front();
        suite.seedCount = suite.seedList.size();
        suite.seedList.clear();
    }
    if (!suite.seedList.empty())
    {
        ItemTooltip("Replace the list by consecutive seeds from its first one.");
    }
}

void EvaluationView::DrawConditions(FillInSentence& sentence, char const* id, std::vector<editor::EditableGate>& conditions,
    bool afterOthers)
{
    static char const* const Comparisons[] = {"is at least", "is at most"};
    std::vector<std::string> const& names = document_.MetricNames();
    std::vector<char const*> labels;
    labels.reserve(names.size());
    for (std::string const& name : names)
    {
        labels.push_back(name.c_str());
    }
    ImGui::PushID(id);
    std::size_t removed = conditions.size();
    for (std::size_t index = 0; index < conditions.size(); ++index)
    {
        editor::EditableGate& gate = conditions[index];
        ImGui::PushID(static_cast<int>(index));
        if (index > 0 || afterOthers)
        {
            sentence.Text("and");
        }
        // A metric the task no longer has shows an empty selector; the status line above names it.
        int metric = static_cast<int>(std::find(names.begin(), names.end(), gate.metric) - names.begin());
        metric = metric == static_cast<int>(names.size()) ? -1 : metric;
        if (sentence.Choice("##metric", metric, labels.data(), static_cast<int>(labels.size()), 11.F))
        {
            gate.metric = names[static_cast<std::size_t>(metric)];
        }
        int comparison = gate.atLeast ? 0 : 1;
        if (sentence.Choice("##comparison", comparison, Comparisons, 2, 7.5F))
        {
            gate.atLeast = comparison == 0;
        }
        sentence.Number("##threshold", gate.threshold, "%.4g", 5.F);
        if (sentence.Button("x"))
        {
            removed = index;
        }
        ItemTooltip("Remove this condition");
        ImGui::PopID();
    }
    if (removed < conditions.size())
    {
        conditions.erase(conditions.begin() + static_cast<std::ptrdiff_t>(removed));
    }
    if (sentence.Link("+ condition"))
    {
        conditions.push_back({names.back(), true, 0.9});
    }
    ItemTooltip("m.rate: share of episodes where the flag m is set; m.mean: mean of m over the "
                "episodes where it applies.");
    ImGui::PopID();
}

void EvaluationView::DrawGates(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    sentence.Text("The campaign passes when");
    DrawConditions(sentence, "gates", suite.gates, false);
}

void EvaluationView::DrawTraining(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    sentence.Checkbox("During training, run it every", suite.duringTraining);
    ItemTooltip("A campaign every N updates and after the last one, on the policy just saved. "
                "Unchecked, the suite runs on demand only.");
    if (!suite.duringTraining)
    {
        sentence.Text("N updates.");
        return;
    }
    int every = static_cast<int>(suite.everyUpdates);
    if (sentence.Whole("##every", every, 4.F))
    {
        suite.everyUpdates = static_cast<std::size_t>(std::max(every, 1));
    }
    sentence.Text("updates.");
    FillInSentence goal;
    goal.Text("Training is finished when the campaign passes");
    DrawConditions(goal, "goal", suite.goal, true);
    MonoText(("ppokit-run train --until-passed " + suite.name + " stops at the first such campaign.").c_str(), FaintText);
}

void EvaluationView::DrawRanking(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    if (suite.ranking.empty())
    {
        sentence.Text("Without criteria, the suite keeps no BEST.");
    }
    else
    {
        sentence.Text("A passing campaign becomes BEST when it is better on, in order:");
        std::string order;
        for (editor::EditableRank const& rank : suite.ranking)
        {
            order += (order.empty() ? "" : " \xC2\xB7 ") + rank.metric + (rank.higher ? " \xE2\x86\x91" : " \xE2\x86\x93");
        }
        PushMonoFont();
        sentence.Text(order.c_str());
        PopMonoFont();
    }
    if (sentence.Link(rankingShown_ ? "Done###change-ranking" : "Change###change-ranking"))
    {
        rankingShown_ = !rankingShown_;
    }
    ItemTooltip("A passing campaign replaces the BEST when it wins on the first criterion that differs. "
                "An arrow up prefers higher values, an arrow down lower ones.");
    if (!rankingShown_)
    {
        return;
    }
    std::size_t removed = suite.ranking.size();
    for (std::size_t index = 0; index < suite.ranking.size(); ++index)
    {
        editor::EditableRank& rank = suite.ranking[index];
        ImGui::PushID(static_cast<int>(index) + 1000);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "%zu.", index + 1);
        ImGui::SameLine();
        MetricCombo("##metric", rank.metric);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6.F);
        if (ImGui::BeginCombo("##prefer", rank.higher ? "higher" : "lower"))
        {
            if (ImGui::Selectable("higher", rank.higher))
            {
                rank.higher = true;
            }
            if (ImGui::Selectable("lower", !rank.higher))
            {
                rank.higher = false;
            }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button("Up"))
        {
            Move(suite.ranking, index, -1);
        }
        ImGui::SameLine();
        if (ImGui::Button("Down"))
        {
            Move(suite.ranking, index, 1);
        }
        ImGui::SameLine();
        if (ImGui::Button("Remove"))
        {
            removed = index;
        }
        ImGui::PopID();
    }
    if (removed < suite.ranking.size())
    {
        suite.ranking.erase(suite.ranking.begin() + static_cast<std::ptrdiff_t>(removed));
    }
    if (ImGui::Button("Add a criterion"))
    {
        suite.ranking.push_back({"success_rate", true});
    }
}

bool EvaluationView::MetricCombo(char const* id, std::string& metric) const
{
    bool changed = false;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12.F);
    if (ImGui::BeginCombo(id, metric.c_str()))
    {
        for (std::string const& name : document_.MetricNames())
        {
            if (ImGui::Selectable(name.c_str(), name == metric))
            {
                metric = name;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

void EvaluationView::DrawSavedEvaluation(std::filesystem::path const& file, std::string const& suite)
{
    std::error_code error;
    auto const time = std::filesystem::last_write_time(file, error);
    if (evaluationFile_ != file || evaluationTime_ != time)
    {
        evaluationFile_ = file;
        evaluationTime_ = time;
        savedEvaluation_.reset();
        evaluationError_.clear();
        if (!error)
        {
            try
            {
                auto result = eval::ReadSavedEvaluation(file);
                if (result.report.suite != suite)
                    throw std::runtime_error(file.string() + " belongs to suite " + result.report.suite);
                savedEvaluation_ = std::move(result);
            }
            catch (std::exception const& failure) { evaluationError_ = failure.what(); }
        }
        else if (error != std::errc::no_such_file_or_directory) evaluationError_ = file.string() + ": " + error.message();
    }
    if (!evaluationError_.empty())
    {
        StatusLine(editor::Health::Watch, "The last evaluation cannot be read.", evaluationError_.c_str());
    }
    if (!savedEvaluation_) return;
    auto const& result = *savedEvaluation_;
    std::string detail = result.policyRole;
    if (result.update) detail += (detail.empty() ? "" : " \xC2\xB7 ") + ("update " + std::to_string(*result.update));
    detail += (detail.empty() ? "" : " \xC2\xB7 ") + std::to_string(result.episodeCount) + " episodes \xC2\xB7 mean return "
        + ValueText(result.report.meanReturn);
    StatusLine(result.report.Passed() ? editor::Health::Good : editor::Health::Watch,
        ("Last evaluation on demand: " + ReportResult(result.report)).c_str(), detail.c_str());
    for (auto const& gate : result.report.gates)
    {
        std::string const line = gate.gate.metric + "  " + ValueText(gate.value) + "  ("
            + (gate.gate.comparison == eval::Comparison::GreaterOrEqual ? ">= " : "<= ") + ValueText(gate.gate.threshold) + ")";
        MonoText(line.c_str(), gate.passed ? MutedText : HealthColor(editor::Health::Watch));
    }
    if (!result.report.policySha256.empty())
    {
        MonoText(("policy SHA-256 " + result.report.policySha256).c_str(), FaintText);
    }
    ImGui::Spacing();
}

void EvaluationView::RefreshBest(std::string const& suite)
{
    auto const time = FileTime(eval::BestManifest(checkpoints_, suite));
    bool const hasHistorical = historicalBest_ && historicalBest_->suite == suite;
    if (suite == bestSuite_ && time == bestTime_ && FileTime(bestFile_) == bestFileTime_)
    {
        return;
    }
    if (suite != bestSuite_) bestFile_.clear();
    bestSuite_ = suite;
    bestTime_ = time;
    bestError_.clear();
    try
    {
        best_ = eval::ReadBest(checkpoints_, suite);
        if (best_) bestFile_ = best_->policy;
        else if (hasHistorical)
        {
            bestFile_ = historicalBest_->file;
            if (artifacts::Sha256OfFile(bestFile_) != historicalBest_->sha256)
                throw std::runtime_error(bestFile_.string() + ": HISTORICAL_BEST SHA-256 differs");
        }
        else bestFile_.clear();
    }
    catch (std::exception const& failure)
    {
        best_.reset();
        bestError_ = failure.what();
    }
    bestFileTime_ = FileTime(bestFile_);
}

void EvaluationView::DrawBest(std::string const& suite)
{
    RefreshBest(suite);
    if (!bestError_.empty())
    {
        StatusLine(editor::Health::Watch, "The BEST policy cannot be used.", bestError_.c_str());
        return;
    }
    if (!best_)
    {
        if (historicalBest_ && historicalBest_->suite == suite)
        {
            std::string line = "Packaged BEST  " + historicalBest_->role;
            if (historicalBest_->sourceUpdate) line += "  update " + std::to_string(*historicalBest_->sourceUpdate);
            ImGui::TextUnformatted(line.c_str());
            MutedWrapped(historicalBest_->file.string().c_str());
        }
        else MutedWrapped("No BEST policy yet.");
        return;
    }
    std::string values = "update " + std::to_string(best_->update) + " \xC2\xB7 success rate " + ValueText(best_->report.successRate);
    for (eval::NamedValue const& aggregate : best_->report.aggregates)
    {
        values += " \xC2\xB7 " + aggregate.name + " " + ValueText(aggregate.value);
    }
    ImGui::TextColored(PrimaryAccent, "BEST");
    ImGui::SameLine();
    MonoText(values.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    ItemTooltip(best_->policy.string().c_str());
}

} // namespace ppokit::studio
