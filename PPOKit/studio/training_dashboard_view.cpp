/**
 * @file PPOKit/studio/training_dashboard_view.cpp
 * @brief Drawing of the run dashboard: its state, its summary line, and the tabs Rewards,
 *        Learning, Probes and Settings.
 */
#include "training_dashboard_view.hpp"

#include "help_tooltip.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Frames between two checks of the journal on disk while following (~0.5 s at 60 Hz). */
constexpr int FollowInterval = 30;
/** @brief Frames between two attempts to attach to a run's live channel. */
constexpr int AttachInterval = 60;

/** @brief Number of events of a journal, to see whether a live one grew. */
std::size_t EventCount(runtime::RunLog const& log) noexcept
{
    return log.updates.size() + log.weightChanges.size() + log.probes.size();
}
constexpr float RewardPlotHeight = 240.F;
constexpr float MetricPlotHeight = 150.F;
/** @brief A run with no new update for this long (and three update intervals) looks stopped. */
constexpr double StoppedAfterSeconds = 120.0;
/** @brief Width of the bar of a channel's share of the return, in font sizes. */
constexpr float ShareBarInEms = 10.F;

constexpr editor::RewardView RewardViews[] = {editor::RewardView::WeightedStepMean,
    editor::RewardView::EpisodeMean, editor::RewardView::Cumulative, editor::RewardView::StepMean};

/** @brief Journal metrics compared with the target KL of the run. */
bool IsKlMetric(std::string const& name)
{
    return name == "approx_kl" || name == "max_approx_kl" || name == "max_sampled_kl";
}

/** @brief A setting of the journal header, or nothing. */
std::optional<double> SettingOf(runtime::RunLog const& log, char const* wanted)
{
    for (auto const& [name, value] : log.header.settings)
    {
        if (name == wanted)
        {
            return value;
        }
    }
    return std::nullopt;
}

/** @brief A reward with its sign, as the breakdown shows it: "+12.1", "-0.4". */
std::string SignedText(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%+.3g", value);
    return text;
}

/** @brief Name of a network of the probes as a choice: "actor" reads "Actor". */
std::string Capitalised(std::string text)
{
    if (!text.empty())
    {
        text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    }
    return text;
}

/** @brief One curve in the accent color: a plot that holds a single series needs no legend. */
void PlotAccent(editor::Series const& series)
{
    if (series.values.empty())
    {
        return;
    }
    ImPlot::SetNextLineStyle(PrimaryAccent);
    ImPlot::PlotLine(series.label.c_str(), series.updates.data(), series.values.data(),
        static_cast<int>(series.values.size()), ImPlotLineFlags_SkipNaN);
}

/**
 * @brief A level a curve is compared with: an amber horizontal line, named on the axis.
 * @param series The curve compared: the line spans its updates, so that the axis fits both.
 */
void PlotReference(editor::Series const* series, double level, char const* label)
{
    ImVec4 const color = HealthColor(editor::Health::Watch);
    if (series != nullptr && !series->updates.empty())
    {
        double const updates[2] = {series->updates.front(), series->updates.back()};
        double const levels[2] = {level, level};
        ImPlot::SetNextLineStyle(color);
        ImPlot::PlotLine(label, updates, levels, 2);
    }
    ImPlot::TagY(level, color, "%s", label);
}

void PlotSeries(editor::Series const& series)
{
    if (series.values.empty())
    {
        return;
    }
    ImPlot::PlotLine(series.label.c_str(), series.updates.data(), series.values.data(),
        static_cast<int>(series.values.size()), ImPlotLineFlags_SkipNaN);
}

} // namespace

TrainingDashboardView::TrainingDashboardView(std::filesystem::path journal, bool legacyControl)
    : path_(std::move(journal)), weights_(path_), legacyControl_(legacyControl)
{
    Refresh();
}

void TrainingDashboardView::SetRewardView(editor::RewardView view)
{
    view_ = view;
    RebuildSeries();
}

bool TrainingDashboardView::Refresh()
{
    std::error_code error;
    std::uintmax_t const size = std::filesystem::file_size(path_, error);
    if (error)
    {
        error_ = "Waiting for " + path_.filename().string() + " (no journal yet)";
        return false;
    }
    std::filesystem::file_time_type const time = std::filesystem::last_write_time(path_, error);
    if (log_ && size == fileSize_ && time == fileTime_)
    {
        return false;
    }
    try
    {
        ShowLog(runtime::LoadRunLog(path_));
    }
    catch (schema::SchemaError const& failure)
    {
        // Keep the last good journal on screen.
        error_ = failure.what();
        return false;
    }
    fileSize_ = size;
    fileTime_ = time;
    return true;
}

void TrainingDashboardView::ShowLog(runtime::RunLog log)
{
    log_ = std::move(log);
    error_.clear();
    shownEvents_ = EventCount(*log_);
    if (visible_.size() != log_->header.channels.size())
    {
        visible_.assign(log_->header.channels.size(), true);
    }
    RebuildSeries();
    weights_.Sync(*log_);
}

void TrainingDashboardView::SetSupervisor(ipc::Supervisor* supervisor) noexcept
{
    supervisor_ = supervisor;
    live_.reset();
}

void TrainingDashboardView::PollLive()
{
    if (supervisor_)
    {
        if (auto answer = supervisor_->TakeAnswer()) weights_.Receive(*answer);
        return;
    }
    if (!legacyControl_) return;
    if (!Live())
    {
        live_.reset();
        if (++framesSinceAttach_ < AttachInterval)
        {
            return;
        }
        framesSinceAttach_ = 0;
        live_ = live::LiveClient::Attach(path_.parent_path());
        if (!live_)
        {
            return;
        }
    }
    live_->Poll();
    if (live_->HasLog() && (!log_ || EventCount(live_->Log()) != shownEvents_
                               || live_->Log().header.task != log_->header.task))
    {
        ShowLog(live_->Log());
    }
    while (std::optional<runtime::WeightAnswer> const answer = live_->TakeAnswer())
    {
        weights_.Receive(*answer);
    }
}

void TrainingDashboardView::RebuildSeries()
{
    if (!log_)
    {
        return;
    }
    rewardSeries_ = editor::RewardSeries(*log_, view_);
    returnSeries_ = editor::ReturnSeries(*log_);
    metricSeries_.clear();
    for (std::string const& name : editor::MetricNames(*log_))
    {
        metricSeries_.push_back(editor::MetricSeries(*log_, name));
    }
    health_ = editor::RunHealth(*log_);
    summary_ = editor::SummariseRun(health_);
    questions_ = editor::LearningQuestions(*log_);
    breakdown_ = editor::ReturnBreakdown(*log_);
    weightChanges_.clear();
    for (runtime::WeightChange const& change : log_->weightChanges)
    {
        weightChanges_.push_back(static_cast<double>(change.fromUpdate));
    }
}

std::string TrainingDashboardView::Subtitle() const
{
    if (!log_)
    {
        return {};
    }
    std::size_t const updates = log_->updates.size();
    double const elapsed = updates == 0 ? 0.0 : log_->updates.back().elapsedSeconds;
    return "Update " + std::to_string(updates) + " \xC2\xB7 trained " + editor::FormatDuration(elapsed);
}

std::optional<std::string> TrainingDashboardView::TakeSettingRequest()
{
    std::optional<std::string> request = std::move(settingRequest_);
    settingRequest_.reset();
    return request;
}

void TrainingDashboardView::Draw()
{
    PollLive();
    if (!Live() && follow_ && ++framesSinceRefresh_ >= FollowInterval)
    {
        framesSinceRefresh_ = 0;
        Refresh();
        if (!supervisor_ && legacyControl_) weights_.Poll();
    }
    DrawRunLine();
    if (!log_)
    {
        MutedWrapped("No training journal is available yet. Start a run with Train above if needed. "
                     "After its first update, results appear here automatically.");
        return;
    }
    StatusLine(summary_.health, summary_.headline.c_str(), summary_.sentence.c_str());
    ImGui::Spacing();
    if (ImGui::BeginTabBar("dashboard", ImGuiTabBarFlags_DrawSelectedOverline))
    {
        // The tab title says when edited weights are not sent yet.
        int const rewardFlags = TabFlags(Tab::Rewards)
            | (weights_.AnyEdited() ? ImGuiTabItemFlags_UnsavedDocument : ImGuiTabItemFlags_None);
        if (ImGui::BeginTabItem("Rewards", nullptr, rewardFlags))
        {
            DrawRewards();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Learning", nullptr, TabFlags(Tab::Learning)))
        {
            DrawLearning();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Probes", nullptr, TabFlags(Tab::Probes)))
        {
            DrawProbes();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Settings", nullptr, TabFlags(Tab::Settings)))
        {
            DrawSettings();
            ImGui::EndTabItem();
        }
        pendingTab_.reset();
        ImGui::EndTabBar();
    }
}

int TrainingDashboardView::TabFlags(Tab tab) const noexcept
{
    return pendingTab_ == tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
}

void TrainingDashboardView::DrawRunLine()
{
    if (log_)
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "%s", log_->header.task.c_str());
        ImGui::SameLine();
        if (Live())
        {
            DrawLiveState();
        }
        else
        {
            std::size_t const updates = log_->updates.size();
            DrawRunState(updates, updates == 0 ? 0.0 : log_->updates.back().elapsedSeconds);
        }
    }
    else
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "%s", path_.filename().string().c_str());
    }
    ImGui::SameLine();
    ImGui::Checkbox("Follow", &follow_);
    ItemTooltip("Re-read the journal while the run writes it");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if (ImGui::TextLink("Reload"))
    {
        fileSize_ = 0;
        Refresh();
    }
    ItemTooltip(path_.string().c_str());
    if (!error_.empty())
    {
        if (log_)
        {
            // The last good journal stays on screen.
            StatusLine(editor::Health::Watch, "The journal cannot be read any further.", error_.c_str());
        }
        else
        {
            MutedWrapped(error_.c_str());
        }
    }
    DrawWindowRewards();
}

void TrainingDashboardView::DrawRunState(std::size_t updates, double elapsed)
{
    // The journal is written at each update: its age says whether the run still trains.
    double const age = std::chrono::duration<double>(std::filesystem::file_time_type::clock::now() - fileTime_).count();
    double const interval = updates == 0 ? 0.0 : elapsed / static_cast<double>(updates);
    bool const live = age < std::max(StoppedAfterSeconds, 3.0 * interval);
    ImGui::AlignTextToFramePadding();
    if (live)
    {
        ImGui::TextColored(HealthColor(editor::Health::Good), "\xC2\xB7 training (last update %s ago)",
            editor::FormatDuration(age).c_str());
    }
    else
    {
        ImGui::TextColored(MutedText, "\xC2\xB7 stopped or paused (no update for %s)", editor::FormatDuration(age).c_str());
    }
}

void TrainingDashboardView::DrawLiveState()
{
    std::optional<live::RunStatus> const& status = live_->Status();
    ImGui::AlignTextToFramePadding();
    if (!status)
    {
        ImGui::TextColored(MutedText, "\xC2\xB7 live, waiting for the run's status");
        return;
    }
    bool const running = status->state == live::RunState::Running;
    ImGui::TextColored(running ? HealthColor(editor::Health::Good) : HealthColor(editor::Health::Watch),
        "\xC2\xB7 live: %s, %llu steps, %llu episodes", live::RunStateName(status->state),
        static_cast<unsigned long long>(status->steps), static_cast<unsigned long long>(status->episodes));
    bool const ended = status->state == live::RunState::Stopping || status->state == live::RunState::Finished;
    ImGui::SameLine();
    ImGui::BeginDisabled(ended);
    if (running)
    {
        if (ImGui::Button("Pause##live"))
        {
            live_->Pause();
        }
        ItemTooltip("Hold the run between two steps; nothing is lost");
    }
    else if (ImGui::Button("Play##live"))
    {
        live_->Play();
    }
    ImGui::SameLine();
    if (ImGui::Button("Stop##live"))
    {
        live_->Stop();
    }
    ItemTooltip("Save the training, then end the run");
    ImGui::EndDisabled();
}

void TrainingDashboardView::DrawWindowRewards() const
{
    if (!Live() || !log_)
    {
        return;
    }
    std::optional<live::RunStatus> const& status = live_->Status();
    if (!status || status->windowSteps == 0 || log_->header.channels.size() != status->windowRewards.size())
    {
        return;
    }
    // The rewards of the window being collected, before the update that will summarize them.
    std::string window = "Collecting: " + std::to_string(status->windowSteps) + " steps, mean reward per step";
    for (std::size_t channel = 0; channel < status->windowRewards.size(); ++channel)
    {
        char value[64];
        std::snprintf(value, sizeof(value), "  %s %.4g", log_->header.channels[channel].label.c_str(),
            status->windowRewards[channel] / static_cast<double>(status->windowSteps));
        window += value;
    }
    MutedWrapped(window.c_str());
}

bool TrainingDashboardView::WeightsEditable() const
{
    return supervisor_ ? supervisor_->Connected() : (legacyControl_ && log_->header.acceptsWeightRequests);
}

void TrainingDashboardView::DrawRewards()
{
    DrawReturn();
    DrawBreakdown();
    ImGui::Spacing();
    if (!log_->weightChanges.empty())
    {
        if (ImGui::TextLink(historyShown_ ? "Hide the weight history###weight-history" : "Weight history###weight-history"))
        {
            historyShown_ = !historyShown_;
        }
        ItemTooltip("The weight changes made during this run, update by update.");
        ImGui::SameLine();
    }
    if (ImGui::TextLink(curvesShown_ ? "Hide the reward curves per channel###reward-curves"
                                     : "Show the reward curves per channel###reward-curves"))
    {
        curvesShown_ = !curvesShown_;
    }
    ItemTooltip("One curve per reward channel: per step, per episode or cumulated.");
    if (historyShown_)
    {
        DrawWeightHistory();
    }
    if (curvesShown_)
    {
        DrawRewardCurves();
    }
}

void TrainingDashboardView::DrawReturn()
{
    TitleText("Return per episode");
    // The first card of the run is the episode return: its value, then what its trend means.
    if (!health_.empty())
    {
        editor::HealthCard const& card = health_.front();
        ImGui::SameLine();
        MonoText(card.value.c_str(), HealthColor(card.health));
        ImGui::TextColored(MutedText, "%s", card.message.c_str());
    }
    if (ImPlot::BeginPlot("##return", ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
    {
        ImPlot::SetupAxes("update", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        PlotAccent(returnSeries_);
        if (!weightChanges_.empty())
        {
            ImPlot::SetNextLineStyle(FaintText);
            ImPlot::PlotInfLines("weights changed", weightChanges_.data(), static_cast<int>(weightChanges_.size()));
        }
        ImPlot::EndPlot();
    }
    if (!weightChanges_.empty())
    {
        ImGui::TextColored(FaintText, "Vertical lines: the reward weights changed.");
    }
}

void TrainingDashboardView::DrawBreakdown()
{
    bool const editable = WeightsEditable();
    SectionHeader("Where the return comes from",
        editable ? "per episode \xC2\xB7 change a weight and it applies to the running training" : "per episode");
    if (!editable && !(supervisor_ || (legacyControl_ && log_->header.acceptsWeightRequests)))
    {
        MutedWrapped("This run does not take weight changes while it trains (it was started without a "
                     "settings file it can update, or its trainer does not support it). The weights in "
                     "force are shown below; change them in the run's settings and restart it.");
    }
    if (breakdown_.empty())
    {
        MutedWrapped("No episode has ended yet: the rewards per episode and their shares come with the first one.");
    }
    if (ImGui::BeginTable("breakdown", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Channel", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthStretch, 2.5F);
        ImGui::TableSetupColumn("Reward", ImGuiTableColumnFlags_WidthStretch, 1.5F);
        ImGui::TableSetupColumn("Weight", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        for (std::size_t channel = 0; channel < weights_.Channels(); ++channel)
        {
            DrawChannelRow(channel, editable);
        }
        ImGui::EndTable();
    }
    if (editable)
    {
        DrawWeightActions();
    }
}

void TrainingDashboardView::DrawChannelRow(std::size_t channel, bool editable)
{
    runtime::RunChannel const& entry = log_->header.channels[channel];
    ImGui::PushID(static_cast<int>(channel));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(entry.label.c_str());
    ItemTooltip(("Channel " + entry.name + ". Its weighted contribution is shown before any final reward clamp.").c_str());
    ImGui::TableNextColumn();
    if (channel < breakdown_.size())
    {
        // The bar sits on the line of the fields of its row.
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ImGui::GetStyle().FramePadding.y);
        ThinBar(static_cast<float>(breakdown_[channel].share), ImGui::GetFontSize() * ShareBarInEms);
        char share[32];
        std::snprintf(share, sizeof(share), "%.0f %% of the rewards per episode", 100.0 * breakdown_[channel].share);
        ItemTooltip(share);
    }
    ImGui::TableNextColumn();
    if (channel < breakdown_.size())
    {
        ImGui::AlignTextToFramePadding();
        MonoText(SignedText(breakdown_[channel].reward).c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    ImGui::TableNextColumn();
    if (!editable)
    {
        char weight[32];
        std::snprintf(weight, sizeof(weight), "%g", weights_.Current(channel));
        ImGui::AlignTextToFramePadding();
        MonoText(weight, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    else
    {
        double draft = weights_.Draft(channel);
        // About 1 % of the weight per pixel, so that small and large weights both drag well.
        float const speed = static_cast<float>(std::max(std::abs(weights_.Current(channel)), 0.1) * 0.01);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.F);
        PushMonoFont();
        if (ImGui::DragScalar("##draft", ImGuiDataType_Double, &draft, speed, nullptr, nullptr, "%.4g"))
        {
            weights_.SetDraft(channel, draft);
        }
        PopMonoFont();
        char help[160];
        std::snprintf(help, sizeof(help), "Drag, or double-click to type. Sent only when you press Apply.\n"
                                          "In force: %g (at start: %g)", weights_.Current(channel), entry.weight);
        ItemTooltip(help);
        if (weights_.Edited(channel))
        {
            ImGui::SameLine();
            ImGui::TextColored(HealthColor(editor::Health::Watch), "edited \xC2\xB7 in force %g", weights_.Current(channel));
        }
    }
    ImGui::PopID();
}

void TrainingDashboardView::DrawWeightActions()
{
    bool const pending = weights_.Status() == editor::LiveWeights::State::Pending;
    ImGui::BeginDisabled(!weights_.AnyEdited() || pending);
    if (ImGui::Button("Apply at next update"))
    {
        SendWeights();
    }
    ItemTooltip("Send the edited weights to the run; it answers at its next update, saves them with its "
                "settings, and the change appears as a vertical line on the return.");
    ImGui::SameLine();
    if (ImGui::Button("Discard"))
    {
        weights_.Discard();
    }
    ItemTooltip("Back to the weights in force");
    ImGui::EndDisabled();
    ImGui::SameLine();
    switch (weights_.Status())
    {
    case editor::LiveWeights::State::Idle:
        break;
    case editor::LiveWeights::State::Pending:
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s (the run must be training)", weights_.Message().c_str());
        break;
    case editor::LiveWeights::State::Applied:
        ImGui::TextColored(HealthColor(editor::Health::Good), "%s", weights_.Message().c_str());
        break;
    case editor::LiveWeights::State::Refused:
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", weights_.Message().c_str());
        break;
    }
}

void TrainingDashboardView::SendWeights()
{
    if (supervisor_)
    {
        if (auto request = weights_.SendLive())
            if (!supervisor_->SetRewards(*request))
                weights_.Receive({request->id, false, "Another command is pending or the request is too large"});
        return;
    }
    if (!Live())
    {
        if (legacyControl_) weights_.Send();
        return;
    }
    if (std::optional<runtime::WeightRequest> const request = weights_.SendLive())
    {
        live_->SendWeights(*request);
    }
}

void TrainingDashboardView::DrawWeightHistory()
{
    SectionHeader("Weight history", "changes during this run");
    for (runtime::WeightChange const& change : log_->weightChanges)
    {
        std::string line = "From update " + std::to_string(change.fromUpdate) + ":";
        for (std::size_t channel = 0; channel < change.weights.size() && channel < change.previous.size(); ++channel)
        {
            if (change.weights[channel] != change.previous[channel])
            {
                std::ostringstream text;
                text << "  " << log_->header.channels[channel].label << " " << change.previous[channel] << " -> "
                     << change.weights[channel];
                line += text.str();
            }
        }
        ImGui::TextUnformatted(line.c_str());
    }
}

void TrainingDashboardView::DrawRewardCurves()
{
    SectionHeader("Reward per channel");
    bool first = true;
    for (editor::RewardView const view : RewardViews)
    {
        editor::HelpEntry const* const help = editor::FindHelp(editor::RewardViewName(view));
        if (!first)
        {
            ImGui::SameLine();
        }
        first = false;
        if (ToggleChip(help->title, view_ == view, nullptr))
        {
            SetRewardView(view);
        }
        HelpTooltip(*help);
    }
    // Channel toggles, with their label and weight.
    for (std::size_t channel = 0; channel < log_->header.channels.size(); ++channel)
    {
        runtime::RunChannel const& entry = log_->header.channels[channel];
        bool visible = visible_[channel];
        ImGui::PushID(static_cast<int>(channel));
        if (channel != 0)
        {
            ImGui::SameLine();
        }
        if (ImGui::Checkbox(entry.label.c_str(), &visible))
        {
            visible_[channel] = visible;
        }
        ImGui::PopID();
        char help[160];
        std::snprintf(help, sizeof(help), "Channel %s\nweight now: %g (at start: %g)", entry.name.c_str(),
            weights_.Current(channel), entry.weight);
        ItemTooltip(help);
    }
    if (ImPlot::BeginPlot("##rewards", ImVec2(-1.F, RewardPlotHeight)))
    {
        ImPlot::SetupAxes("update", editor::FindHelp(editor::RewardViewName(view_))->title,
            ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_Outside);
        for (std::size_t channel = 0; channel < rewardSeries_.size(); ++channel)
        {
            if (visible_[channel])
            {
                PlotSeries(rewardSeries_[channel]);
            }
        }
        if (view_ == editor::RewardView::EpisodeMean)
        {
            PlotSeries(returnSeries_);
        }
        if (!weightChanges_.empty())
        {
            ImPlot::PlotInfLines("weights changed", weightChanges_.data(), static_cast<int>(weightChanges_.size()));
        }
        ImPlot::EndPlot();
    }
}

editor::Series const* TrainingDashboardView::SeriesOf(std::string const& metric) const
{
    auto const found = std::find_if(metricSeries_.begin(), metricSeries_.end(),
        [&metric](editor::Series const& series) { return series.name == metric; });
    return found != metricSeries_.end() ? &*found : nullptr;
}

std::vector<editor::Series const*> TrainingDashboardView::OtherStatistics() const
{
    std::vector<editor::Series const*> others;
    for (editor::Series const& series : metricSeries_)
    {
        bool const asked = std::any_of(questions_.begin(), questions_.end(), [&series](editor::LearningQuestion const& question) {
            return std::any_of(question.figures.begin(), question.figures.end(),
                [&series](editor::LearningFigure const& figure) { return figure.metric == series.name; });
        });
        if (!asked)
        {
            others.push_back(&series);
        }
    }
    return others;
}

void TrainingDashboardView::DrawLearning()
{
    if (metricSeries_.empty())
    {
        MutedWrapped("No update yet: the statistics of PPO come with the first one.");
        return;
    }
    for (editor::LearningQuestion const& question : questions_)
    {
        ImGui::PushID(question.question.c_str());
        DrawQuestion(question);
        ImGui::PopID();
    }
    std::vector<editor::Series const*> const others = OtherStatistics();
    if (others.empty())
    {
        return;
    }
    bool const policyLoss = std::any_of(others.begin(), others.end(),
        [](editor::Series const* series) { return series->name == "policy_loss"; });
    std::size_t const further = others.size() - (policyLoss ? 1U : 0U);
    std::string label = otherStatisticsShown_ ? "Hide " : "Show ";
    if (policyLoss)
    {
        label += "policy loss";
        if (further != 0)
        {
            label += " and " + std::to_string(further) + " other statistic" + (further == 1 ? "" : "s");
        }
    }
    else
    {
        label += std::to_string(further) + " other statistic" + (further == 1 ? "" : "s");
    }
    ImGui::Spacing();
    if (ImGui::TextLink((label + "###other-statistics").c_str()))
    {
        otherStatisticsShown_ = !otherStatisticsShown_;
    }
    if (otherStatisticsShown_)
    {
        DrawStatistics(others);
    }
}

void TrainingDashboardView::DrawQuestion(editor::LearningQuestion const& question)
{
    ImGui::Spacing();
    TitleText(question.question.c_str(), 1.15F);
    ImGui::TextColored(FaintText, "%s", question.technical.c_str());
    // The answer first, then the curves.
    StatusLine(question.health, question.verdict.c_str());
    if (!question.setting.empty())
    {
        editor::HelpEntry const* const help = editor::FindHelp(question.setting);
        std::string const link = std::string("Open \"") + (help != nullptr ? help->title : question.setting.c_str())
            + "\" in Training";
        ImGui::SameLine();
        if (ImGui::TextLink(link.c_str()))
        {
            settingRequest_ = question.setting;
        }
        ItemTooltip("Shows this setting on the Training page. A change applies to the next training.");
    }
    if (!ImGui::BeginTable("figures", static_cast<int>(std::max<std::size_t>(question.figures.size(), 2)),
            ImGuiTableFlags_SizingStretchSame))
    {
        return;
    }
    for (editor::LearningFigure const& figure : question.figures)
    {
        ImGui::TableNextColumn();
        editor::HelpEntry const* const help = editor::FindHelp(figure.metric);
        ImGui::TextColored(MutedText, "%s", help != nullptr ? help->title : figure.metric.c_str());
        if (help != nullptr)
        {
            HelpTooltip(*help);
        }
        ImGui::SameLine();
        MonoText(figure.text.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
        std::string const id = "##" + figure.metric;
        if (ImPlot::BeginPlot(id.c_str(), ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            editor::Series const* const series = SeriesOf(figure.metric);
            if (series != nullptr)
            {
                PlotAccent(*series);
            }
            if (figure.reference)
            {
                PlotReference(series, *figure.reference, figure.referenceLabel.c_str());
            }
            ImPlot::EndPlot();
        }
    }
    ImGui::EndTable();
}

void TrainingDashboardView::DrawStatistics(std::vector<editor::Series const*> const& statistics)
{
    if (!ImGui::BeginTable("statistics", 2, ImGuiTableFlags_SizingStretchSame))
    {
        return;
    }
    for (editor::Series const* series : statistics)
    {
        ImGui::TableNextColumn();
        editor::HelpEntry const* const help = editor::FindHelp(series->name);
        ImGui::TextColored(MutedText, "%s", series->label.c_str());
        if (help != nullptr)
        {
            HelpTooltip(*help);
        }
        std::string const id = "##" + series->name;
        if (ImPlot::BeginPlot(id.c_str(), ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            PlotAccent(*series);
            // A KL of any kind is read against the target of the run.
            std::optional<double> const target = SettingOf(*log_, "target_kl");
            if (IsKlMetric(series->name) && target && *target > 0.0)
            {
                PlotReference(series, *target, "target KL");
            }
            ImPlot::EndPlot();
        }
    }
    ImGui::EndTable();
}

void TrainingDashboardView::DrawProbes()
{
    std::vector<std::string> const networks = editor::ProbeNetworks(*log_);
    if (networks.empty())
    {
        DrawNoProbes();
        return;
    }
    probeNetwork_ = std::min(probeNetwork_, networks.size() - 1);
    for (std::size_t network = 0; network < networks.size(); ++network)
    {
        if (network != 0)
        {
            ImGui::SameLine(0.F, 0.F);
        }
        std::string const label = Capitalised(networks[network]) + "###network-" + std::to_string(network);
        if (ToggleChip(label.c_str(), probeNetwork_ == network, "The network whose blocks are shown."))
        {
            probeNetwork_ = network;
        }
    }
    ImGui::SameLine(0.F, ImGui::GetFontSize() * 1.5F);
    bool first = true;
    for (editor::ProbeStatistic const statistic : editor::ProbeStatistics)
    {
        editor::HelpEntry const* const help = editor::FindHelp(editor::ProbeStatisticName(statistic));
        if (!first)
        {
            ImGui::SameLine(0.F, 0.F);
        }
        first = false;
        if (ToggleChip(help->title, probeStatistic_ == statistic, nullptr))
        {
            probeStatistic_ = statistic;
        }
        HelpTooltip(*help);
    }
    ImGui::Spacing();
    DrawProbeRemarks(networks[probeNetwork_]);
    DrawProbePlot(networks[probeNetwork_]);
}

void TrainingDashboardView::DrawNoProbes() const
{
    // Probes measure what every block outputs and how much gradient reaches it.
    double const every = SettingOf(*log_, "probe_every").value_or(0.0);
    char text[512];
    if (every > 0.0)
    {
        std::snprintf(text, sizeof(text), "This run probes its networks every %g updates: the first probes appear at "
                      "update %g. They show what each block outputs (spread, dead or saturated units) and how "
                      "much gradient reaches it.", every, every);
    }
    else
    {
        std::snprintf(text, sizeof(text), "No probes in this run. Probes show what each block of the actor and critic "
                      "outputs (spread, dead or saturated units) and how much gradient reaches it. In a PPOKit "
                      "example, switch them on in the training settings (Diagnostics) and restart the run; "
                      "FlightControl3D and Blue MAPPO probe every 10 updates.");
    }
    MutedWrapped(text);
}

void TrainingDashboardView::DrawProbeRemarks(std::string const& network)
{
    std::vector<editor::ProbeRemark> const remarks = editor::CheckProbes(*log_, network);
    if (remarks.empty())
    {
        std::string const healthy = "Every block of the " + network + " looks healthy.";
        StatusLine(editor::Health::Good, healthy.c_str(), "at the latest probed update");
    }
    for (editor::ProbeRemark const& remark : remarks)
    {
        // Each remark names its block, its problem and what to do.
        StatusLine(editor::Health::Watch, remark.message.c_str());
    }
}

void TrainingDashboardView::DrawProbePlot(std::string const& network)
{
    if (!ImPlot::BeginPlot("##probes", ImVec2(-1.F, RewardPlotHeight), ImPlotFlags_NoMenus))
    {
        return;
    }
    editor::HelpEntry const* const help = editor::FindHelp(editor::ProbeStatisticName(probeStatistic_));
    ImPlot::SetupAxes("update", help->title, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
    ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_Outside);
    if (probeStatistic_ == editor::ProbeStatistic::GradientNorm)
    {
        // Gradient sizes span orders of magnitude: a vanishing block must stay visible.
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
    }
    for (std::string const& block : editor::ProbeBlocks(*log_, network))
    {
        PlotSeries(editor::ProbeSeries(*log_, network, block, probeStatistic_));
    }
    ImPlot::EndPlot();
}

void TrainingDashboardView::DrawSettings()
{
    MutedWrapped("The settings this run was started with, read only. Training edits those of the next training.");
    if (!BeginSettings("run-settings"))
    {
        return;
    }
    for (auto const& [name, value] : log_->header.settings)
    {
        editor::HelpEntry const* const help = editor::FindHelp(name);
        ImGui::PushID(name.c_str());
        BeginSettingRow(help != nullptr ? help->title : name.c_str());
        if (help != nullptr)
        {
            HelpTooltip(*help);
        }
        SettingExplanation(help != nullptr ? help->what : nullptr);
        char text[32];
        std::snprintf(text, sizeof(text), "%g", value);
        ImGui::AlignTextToFramePadding();
        MonoText(text, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        SettingState(SettingMark::None);
        ImGui::PopID();
    }
    EndSettings();
}

} // namespace ppokit::studio
