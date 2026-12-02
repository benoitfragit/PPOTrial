/**
 * @file PPOKit/studio/training_dashboard_view.hpp
 * @brief ImGui + ImPlot dashboard of a training run, read from its journal (metrics.jsonl).
 * @details A line says whether the run is still training; a summary line says, in plain
 * words, whether it is going well (editor/run_health.hpp). Four tabs:
 * - Rewards: the return per episode and what its trend means; "Where the return comes from"
 *   (one row per reward channel: its share, its reward per episode, its weight, which can be
 *   changed while the run trains when the run reads weight requests); the weight history
 *   and the reward curves per channel (per step weighted or raw, per episode, cumulative)
 *   behind links;
 * - Learning: at most three questions, the verdict first then the curves with their
 *   thresholds (pace of the policy, exploration, critic), with a link to the Training
 *   setting a verdict says to change; the other statistics behind a link;
 * - Probes: the network and the statistic as segmented choices, a status line or one
 *   remark per block in plain words, one curve per block;
 * - Settings: the run's hyper-parameters, read only.
 * Every curve, statistic and parameter has a help tooltip (ppokit/editor/ppo_help.hpp).
 *
 * A run that announces a live channel (ppokit/live/live_channel.hpp) is followed live: the
 * view attaches by itself, receives each event as the run writes it and the rewards of the
 * window being collected, and offers Pause, Play and Stop; weights are sent on the same
 * channel. Otherwise, with "Follow" on, the journal is re-read when it grows.
 *
 * Needs a current ImGui and ImPlot context, nothing else (the tests run it headless).
 */
#pragma once

#include "ppokit/editor/live_weights.hpp"
#include "ppokit/editor/probe_series.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/live/live_channel.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class TrainingDashboardView final
{
public:
    enum class Tab : std::uint8_t
    {
        Rewards,
        Learning,
        Probes,
        Settings,
    };

    explicit TrainingDashboardView(std::filesystem::path journal, bool legacyControl = true);

    /** @brief Draws the state of the run, its summary line and the tabs in the current ImGui window. */
    void Draw();
    /** @brief "Update 4210 · trained 3 h 05": the run in a few words, for the header of the page; empty without journal. */
    std::string Subtitle() const;
    /**
     * @brief The Training setting a verdict link asked to open, once.
     * @return The name of a PPO parameter ("actor_learning_rate") after a click on such a link, else nothing.
     */
    std::optional<std::string> TakeSettingRequest();
    /** @brief Shows or hides the reward curves per channel, as their link does. */
    void SetCurvesShown(bool shown) noexcept { curvesShown_ = shown; }
    /** @brief Shows or hides the weight history, as its link does. */
    void SetHistoryShown(bool shown) noexcept { historyShown_ = shown; }
    /** @brief Shows or hides the statistics no question uses (policy loss...), as their link does. */
    void SetOtherStatisticsShown(bool shown) noexcept { otherStatisticsShown_ = shown; }
    /** @brief Chooses the network and the statistic of the Probes tab. */
    void SelectProbes(std::size_t network, editor::ProbeStatistic statistic) noexcept
    {
        probeNetwork_ = network;
        probeStatistic_ = statistic;
    }

    /**
     * @brief Re-reads the journal if it changed on disk.
     * @return True when a new version was loaded. A malformed journal keeps the last good
     *         one on screen and shows the error.
     */
    bool Refresh();

    /** @brief Loaded journal, or null before the run wrote its start event. */
    runtime::RunLog const* Log() const noexcept { return log_ ? &*log_ : nullptr; }
    std::string const& Error() const noexcept { return error_; }
    void SetFollow(bool follow) noexcept { follow_ = follow; }
    void SetRewardView(editor::RewardView view);
    /** @brief Opens a tab at the next Draw. */
    void SelectTab(Tab tab) noexcept { pendingTab_ = tab; }
    /** @brief The weights being edited for the running training. */
    editor::LiveWeights& Weights() noexcept { return weights_; }
    /** @brief True while attached to the run's live channel. */
    bool Live() const noexcept { return live_ && live_->Connected(); }
    /** @brief Attaches to the run if it announces a live channel, and reads what arrived. */
    void PollLive();
    /** @brief Route live edits to this owned process and read its durable journal from disk. */
    void SetSupervisor(ipc::Supervisor* supervisor) noexcept;


private:
    /** @brief SetSelected for the tab requested by SelectTab. */
    int TabFlags(Tab tab) const noexcept;
    /** @brief The task, whether the run still trains, Follow and Reload, then the journal error if any. */
    void DrawRunLine();
    /** @brief "training" or "stopped", from the age of the journal on disk. */
    void DrawRunState(std::size_t updates, double elapsed);
    /** @brief State and Pause / Play / Stop of a run followed live. */
    void DrawLiveState();
    /** @brief The rewards of the window a live run is collecting. */
    void DrawWindowRewards() const;
    /** @brief Takes a new journal (file or live) on screen. */
    void ShowLog(runtime::RunLog log);
    /** @brief Whether the run takes weight changes now. */
    bool WeightsEditable() const;
    void DrawRewards();
    /** @brief The return per episode: its latest value, what its trend means, its curve. */
    void DrawReturn();
    /** @brief "Where the return comes from": share, reward per episode and weight of each channel. */
    void DrawBreakdown();
    void DrawChannelRow(std::size_t channel, bool editable);
    /** @brief Apply at next update, Discard, and the answer of the run. */
    void DrawWeightActions();
    /** @brief Sends the edited weights: on the live channel when attached, else as a request file. */
    void SendWeights();
    void DrawWeightHistory();
    /** @brief One curve per channel, in the reward view chosen. */
    void DrawRewardCurves();
    void DrawLearning();
    /** @brief One question: its technical name, its verdict with a link to the setting, its curves. */
    void DrawQuestion(editor::LearningQuestion const& question);
    /** @brief The curve of a PPO statistic of the journal, or null. */
    editor::Series const* SeriesOf(std::string const& metric) const;
    /** @brief The statistics of the journal no question shows. */
    std::vector<editor::Series const*> OtherStatistics() const;
    void DrawStatistics(std::vector<editor::Series const*> const& statistics);
    void DrawProbes();
    /** @brief Why there are no probes yet, and when they come. */
    void DrawNoProbes() const;
    void DrawProbeRemarks(std::string const& network);
    void DrawProbePlot(std::string const& network);
    void DrawSettings();
    void RebuildSeries();

    std::filesystem::path path_;
    std::optional<runtime::RunLog> log_;
    std::string error_;
    std::uintmax_t fileSize_ = 0;
    std::filesystem::file_time_type fileTime_{};
    bool follow_ = true;
    int framesSinceRefresh_ = 0;
    editor::RewardView view_ = editor::RewardView::WeightedStepMean;
    std::optional<Tab> pendingTab_;
    std::vector<bool> visible_;
    std::vector<editor::Series> rewardSeries_;
    editor::Series returnSeries_;
    std::vector<editor::Series> metricSeries_;
    std::vector<editor::HealthCard> health_;
    editor::RunSummary summary_;
    std::vector<editor::LearningQuestion> questions_;
    std::vector<editor::ChannelShare> breakdown_;
    bool curvesShown_ = false;
    bool historyShown_ = false;
    bool otherStatisticsShown_ = false;
    std::optional<std::string> settingRequest_;
    std::vector<double> weightChanges_;
    editor::LiveWeights weights_;
    bool legacyControl_;
    ipc::Supervisor* supervisor_ = nullptr;
    std::optional<live::LiveClient> live_;
    int framesSinceAttach_ = 0;
    /** @brief Events of the journal shown, to take a live journal only when it grew. */
    std::size_t shownEvents_ = 0;
    std::size_t probeNetwork_ = 0;
    editor::ProbeStatistic probeStatistic_ = editor::ProbeStatistic::Deviation;
};

} // namespace ppokit::studio
