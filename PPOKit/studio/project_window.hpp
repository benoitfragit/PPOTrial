/**
 * @file PPOKit/studio/project_window.hpp
 * @brief One project open in the studio: a top bar (the project, what runs, Train, Evaluate
 *        and Play, or Pause and Stop while a program runs), a menu in three groups (Set up,
 *        Train, Follow) and the view of the section chosen.
 * @details Everything is read from and written to the project folder (schema/project.hpp).
 * A section whose configuration has a problem carries an amber dot in the menu: hovering it
 * shows the message, and the same message is the first line of its view.
 * Train, Evaluate and Play start the project's program in the background
 * (editor/process.hpp): its console shows live in Console, its curves in Run. Unsaved
 * network or training changes are saved before a launch, so that the program sees them.
 * Stop asks the supervised process to finish using UDP; training saves at an update boundary.
 * Kill ends it at once. Needs current ImGui, imnodes and ImPlot contexts.
 */
#pragma once

#include "evaluation_view.hpp"
#include "graph_editor_view.hpp"
#include "overview_view.hpp"
#include "scenario_view.hpp"
#include "launch_settings.hpp"
#include "studio_icons.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"

#include "ppokit/editor/loaded_model.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/project.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class ProjectWindow final
{
public:
    enum class Section
    {
        Overview,
        Network,
        Training,
        Evaluation,
        Task,
        Environment,
        Curriculum,
        Run,
        Console,
    };
    /** @brief Number of sections. */
    static constexpr std::size_t SectionCount = 9;

    /** @brief A problem in the configuration of a section: what is wrong, and why or what to do. */
    struct SectionIssue final
    {
        Section section;
        ViewProblem problem;
        /** @brief True when the view of the section says the problem itself: the frame does not repeat it there. */
        bool shownByView = false;
    };

    /** @brief What is asked before leaving a project with unsaved changes. */
    struct LeaveQuestion final
    {
        /** @brief "Save the network before leaving?" when only the network changed, else about the project. */
        std::string title;
        /** @brief One line per file with unsaved changes; the network lists its changes in plain words. */
        std::vector<std::string> lines;
    };

    /**
     * @param folder The project folder.
     * @param programs Programs the build registered (schema::ReadProgramRegistry).
     * @throws std::runtime_error when the folder holds no valid project.json.
     */
    ProjectWindow(std::filesystem::path const& folder, std::vector<std::filesystem::path> programs);
    ~ProjectWindow();
    ProjectWindow(ProjectWindow const&) = delete;
    ProjectWindow& operator=(ProjectWindow const&) = delete;

    void Draw();

    schema::Project const& Project() const noexcept { return project_; }
    Section Shown() const noexcept { return section_; }
    void Show(Section section) noexcept { section_ = section; }

    /** @brief Unsaved network, training, scenario or evaluation settings. */
    bool Unsaved() const noexcept;
    /** @brief The question to ask before leaving while Unsaved(): its title and what is not saved. */
    LeaveQuestion UnsavedQuestion() const;
    /** @brief Saves changed project files; false with a status on failure. */
    bool SaveAll();

    /** @brief Whether the user asked to go back to the start screen. */
    bool CloseRequested() const noexcept { return closeRequested_; }
    /** @brief Forgets the request to go back (it was handled, or cancelled). */
    void ClearCloseRequest() noexcept { closeRequested_ = false; }

    /**
     * @brief Starts the project's program for `command` (saving first).
     * @return False, with the reason in Status(), when it cannot start.
     */
    bool Launch(schema::ProjectCommand command);
    /** @brief Whether a command of the project may start now: it exists, nothing runs, no viewer is closing. */
    bool CanLaunch(schema::ProjectCommand command) const;
    /** @brief Asks the program to save and stop after its current update. */
    void RequestStop();
    /** @brief Starts graceful training shutdown. False while a checkpoint is still pending. */
    bool ReadyToClose();
    /** @brief Ends the program at once. */
    void Kill();
    bool Running() noexcept;
    /**
     * @brief Changes the kind of an action of task.json (continuous, on/off, choice) and
     *        reloads the project.
     * @details Refused while a program runs or while other changes are unsaved (reloading would
     *          lose them). The saved models and the environment library no longer fit the task
     *          afterwards (ppokit/editor/task_actions.hpp): the status says what to do next.
     * @return False, with the reason in Status(), when task.json was not changed.
     */
    bool ChangeActionKind(std::string const& group, editor::ActionKind const& kind);
    /**
     * @brief Changes the reward weights of task.json, the only place they are read from.
     * @param weights One weight per reward channel, in the order of task.json.
     * @details Refused while a run owns the configuration: a run takes its weights when it
     *          starts. The saved models stay valid and nothing has to be rebuilt: the next
     *          training, new or resumed, an evaluation and Play take the new weights
     *          (ppokit/editor/task_rewards.hpp).
     * @return False, with the reason in Status(), when task.json was not changed.
     */
    bool ChangeRewardWeights(std::vector<double> const& weights);

    /**
     * @brief Chooses the environment the viewer watches, for a training that steps several
     *        together (the selector next to the viewer button does the same).
     * @details The training is asked at the next poll and shows the environment from its next
     * step. Ignored without such a training, or for an environment it does not have.
     */
    void WatchEnvironment(std::uint32_t environment) noexcept;
    /** @brief Environment chosen for the viewer (0 until another is chosen). */
    std::uint32_t WatchedEnvironment() const noexcept { return watchedEnvironment_; }

    std::string const& Status() const noexcept { return status_; }
    /**
     * @brief Where the next Train starts from ("Latest checkpoint: update 870. Train continues
     *        from it by default."), as the tooltip of Train says it; empty when it does not apply.
     */
    std::string const& TrainStart() const noexcept { return trainStart_; }
    std::vector<std::string> const& ConsoleLines() const noexcept { return console_; }
    /** @brief What the Console page lists: every line, those about evaluations, or the warnings. */
    enum class ConsoleFilter
    {
        All,
        Evaluations,
        Warnings,
    };
    /**
     * @brief The lines the Console page shows for a filter and a search.
     * @param filter The tab chosen.
     * @param search Text of the search field; empty for none. The case is ignored.
     * @return Positions in ConsoleLines(), in order.
     */
    std::vector<std::size_t> ConsoleShown(ConsoleFilter filter, std::string const& search) const;
    /** @brief Chooses the tab of the Console page and fills its search field, as the user would. */
    void FilterConsole(ConsoleFilter filter, std::string const& search);
    /** @brief Model the last evaluation or inference reported loading, if it did. */
    std::optional<editor::LoadedModel> const& LoadedModel() const noexcept { return loadedModel_.Model(); }
    /**
     * @brief The configuration problems of the project, section by section: those found
     *        while opening it, then those its views report now (a network that no longer
     *        validates, a scenario that does not read). Empty when everything is fine.
     */
    std::vector<SectionIssue> Issues() const;
    /** @brief The problems of Issues() about `section`, one per line; empty when it has none. */
    std::string IssueText(Section section) const;
    /** @brief Middle of the menu entry of `section` in the last Draw, for headless input tests. */
    ImVec2 NavigationEntryCenter(Section section) const noexcept;
    /** @brief What the Overview shows now, read from the journal and the checkpoints of the project. */
    OverviewModel Overview() const;
    /** @brief Location of the visible stop button for headless input tests. */
    ImVec2 StopButtonCenter() const noexcept { return stopButtonCenter_; }
    GraphEditorView* Network() noexcept { return network_.get(); }
    /** @brief The view of the scenario and of the curriculum the project declares. */
    ScenarioView& Scenario() noexcept { return scenario_; }
    TrainSettingsView* Training() noexcept { return training_.get(); }
    /** @brief The dashboard of the Run page: its tabs, its journal. */
    TrainingDashboardView& Dashboard() noexcept { return *dashboard_; }
    /**
     * @brief Opens Training on a setting a verdict of Run says to change: the page is shown,
     *        the setting is brought into view and its row marked.
     * @param setting Name of a PPO parameter ("actor_learning_rate"); another name only opens the page.
     */
    void OpenTrainingSetting(std::string const& setting);
    EvaluationView* Evaluation() noexcept { return evaluation_.get(); }

private:
    void Open();
    /**
     * @brief Records a file of `section` that does not open: the view says so in plain words
     *        with the reason, and the Console keeps the error as the reader gave it.
     * @param file Name of the file, as the user knows it ("training.json").
     * @param error What the reader of the file reported.
     */
    void ReportUnreadable(Section section, std::string const& file, std::string const& error);
    /** @brief Reads the project's files again and rebuilds its views, after a file every view depends on changed. */
    void Reload();
    /** @brief Back and the project on the left; what runs and the run actions on the right. */
    void DrawTopBar();
    /** @brief "Idle", "Training · 1 h 12 min", "Paused · 3 min"...: what runs, in two or three words. */
    std::string RunStateText() const;
    /** @brief A dot and the text of RunStateText. */
    void DrawRunState(std::string const& text) const;
    /** @brief Width DrawRunState takes for `text`. */
    float RunStateWidth(std::string const& text) const;
    /** @brief Train (the only filled button), Evaluate, Play and the launch settings. */
    void DrawLaunchActions();
    /** @brief Width of DrawLaunchActions. */
    float LaunchActionsWidth() const;
    /** @brief Pause or Resume, then Stop: the actions of a program that runs. */
    void DrawRunningActions();
    /** @brief Width of DrawRunningActions. */
    float RunningActionsWidth() const;
    /** @brief Pause or Resume of a run the studio controls; nothing without such a run. */
    void DrawPauseButton();
    /** @brief Whether DrawPauseButton has a run to pause now. */
    bool Pausable() const noexcept;
    /** @brief Under the top bar: the last message, a control error, the model the program loaded. */
    void DrawMessages();
    /** @brief "Stop" until a stop was asked, then "Kill". */
    char const* StopLabel() const noexcept;
    void StopOrKill();
    /** @brief Stop the viewer independently, with a short forced-termination deadline. */
    void RequestViewerStop();
    /**
     * @brief Under the header of Run, for a training that steps several environments: the
     *        environment its observers (the viewer) watch.
     */
    void DrawWatchedEnvironment();
    /** @brief The run in one sentence: its update, how long it trained, where its curriculum stands. */
    std::string RunSubtitle() const;
    /** @brief Connecting, steering and disconnecting a ppokit-run started from a terminal. */
    void DrawCommandLineRun();
    /** @brief At the bottom of Run: the last line of the console, and the link that opens it. */
    void DrawLastConsoleLine();
    /**
     * @brief Whether the training in progress has several environments to choose from, and
     *        observers to show the chosen one to.
     */
    bool ChoosesWatchedEnvironment() const noexcept;
    /** @brief Whether the project's network has observers (a Visualiseur): what a viewer shows. */
    bool HasObservers() const;
    /** @brief Asks the training to show the chosen environment, until it has taken the request. */
    void SendWatchedEnvironment();
    void DrawNavigation();
    void DrawNavigationEntry(Section section, char const* label, char const* help);
    /** @brief The section edits a file with unsaved changes. */
    bool SectionUnsaved(Section section) const;
    void DrawSection();
    /** @brief First lines of a view: the problems of its section, each as an amber status line. */
    void DrawSectionIssues();
    void DrawOverview();
    void DrawNetwork();
    void DrawTraining();
    /**
     * @brief The Curriculum page: the curriculum the project declares; without one, what a
     *        curriculum is and where ppokit-run reads it.
     */
    void DrawCurriculum();
    /** @brief The page of a project without a declared curriculum. */
    void DrawNoCurriculum();
    /** @brief Whether Train starts ppokit-run, which runs the curriculum file of project.json and no other. */
    bool TrainsWithRunner() const;
    /**
     * @brief "Use a curriculum" of a project that declares one.
     * @return True when the curriculum is used: its stages are then drawn under the switch.
     */
    bool DrawCurriculumSwitch();
    void DrawEvaluation();
    void DrawTask();
    /** @brief "The agent sees": the groups of the observation, their size and what they hold. */
    void DrawTaskObservation();
    /** @brief "It is rewarded for": the reward channels and their weights, saved in task.json when edited. */
    void DrawTaskRewards();
    /** @brief Behind "Show details": the file, the modules, the scenario parameters, the episode metrics. */
    void DrawTaskDetails();
    /** @brief The actions of the task, each with the selector of its kind. */
    void DrawActionKinds();
    /** @brief The confirmation of a change of kind: what it invalidates, then Change or Cancel. */
    void DrawActionKindConfirmation();
    void DrawRun();
    void DrawConsole();
    /** @brief The tabs All, Evaluations and Warnings with their counts, the search field and "Follow the end". */
    void DrawConsoleFilters();
    /**
     * @brief The lines in a monospaced font: good news in green, warnings in amber.
     * @param shown Positions of the lines to list.
     * @param height Height of the list, in pixels.
     */
    void DrawConsoleLines(std::vector<std::size_t> const& shown, float height);
    /** @brief Opens Curriculum, on the curriculum as it is on disk. */
    void OpenCurriculum();
    /** @brief The BEST figure of the Overview: the BEST of the first suite that keeps one. */
    OverviewFigure BestOfProject() const;
    /** @brief New console lines, and the end of the program. */
    void Poll();
    /** @brief Whether a local or attached active run owns the persisted configuration. */
    bool ConfigurationLocked() const noexcept;
    /** @brief Propagates the current configuration lock to every persistent editor. */
    void ApplyEditingPolicy() noexcept;
    /** @brief Refuses a selected graph artifact incompatible with the current semantic graph. */
    void VerifyLaunchCompatibility(schema::ProjectCommand command,
        std::vector<std::string> const& arguments) const;
    void Report(std::string message, bool error);
    /**
     * @brief Reads again where the next Train starts from: the checkpoint on disk and the
     *        command the launch settings give. Only for a project run by ppokit-run, whose
     *        resume rules the studio knows.
     */
    void RefreshTrainStart();
    /**
     * @brief Opens ppokit-viewer on the first observer of network.json that sends frames
     *        (a "port" setting): the window on the world of the run.
     * @param quietWithoutVisualiseur True: a project without one says nothing (automatic opening).
     */
    void OpenViewer(bool quietWithoutVisualiseur = false);

    schema::Project project_;
    ScenarioView scenario_;
    LaunchSettings launchSettings_;
    std::vector<schema::PolicyReference> references_;
    std::vector<std::filesystem::path> programs_;
    std::optional<schema::TaskSchema> task_;
    std::unique_ptr<GraphEditorView> network_;
    std::unique_ptr<TrainSettingsView> training_;
    /** @brief The suites of eval/, once task.json reads (their metrics come from it). */
    std::unique_ptr<EvaluationView> evaluation_;
    std::unique_ptr<TrainingDashboardView> dashboard_;
    /** @brief The Overview as last read, and when: it is read again after OverviewPeriod. */
    OverviewModel overview_;
    std::optional<std::chrono::steady_clock::time_point> overviewReadAt_;
    /** @brief What the launch settings ask of the training checkpoint, as of the last RefreshTrainStart. */
    editor::TrainStart trainStartMode_ = editor::TrainStart::Default;
    std::unique_ptr<ipc::Supervisor> control_;
    std::chrono::steady_clock::time_point stopAt_{};
    std::optional<std::chrono::steady_clock::time_point> savingAt_;
    bool viewerForRun_ = false;
    /** @brief Environments the training in progress steps together (training.json "environments"). */
    std::size_t runEnvironments_ = 1;
    /** @brief Whether the training in progress has observers: without any, no environment is watched. */
    bool runObserved_ = false;
    /** @brief Environment chosen for the viewer, and the last one the training was asked to show. */
    std::uint32_t watchedEnvironment_ = 0;
    std::uint32_t requestedEnvironment_ = 0;
    std::unique_ptr<ipc::Supervisor> viewerControl_;
    std::optional<std::chrono::steady_clock::time_point> viewerStopAt_;
    bool escalated_ = false;
    ImVec2 stopButtonCenter_{};
    editor::Process process_;
    /** @brief ppokit-viewer, opened from the View button; independent of the run. */
    editor::Process viewer_;
    std::optional<schema::ProjectCommand> running_;
    std::chrono::steady_clock::time_point started_{};
    bool stopRequested_ = false;
    bool followConsole_ = true;
    ConsoleFilter consoleFilter_ = ConsoleFilter::All;
    std::array<char, 96> consoleSearch_{};
    std::vector<std::string> console_;
    /** @brief Model the running evaluation or inference reported loading (shown in the header). */
    editor::LoadedModelTracker loadedModel_;
    /** @brief "Latest checkpoint: update 870. Train resumes from it.", empty when it does not apply. */
    std::string trainStart_;
    /** @brief When trainStart_ was last read from the disk; it is read again after TrainStartPeriod. */
    std::optional<std::chrono::steady_clock::time_point> trainStartReadAt_;
    /** @brief Problems found while opening the project. */
    std::vector<SectionIssue> openIssues_;
    /** @brief Issues() as of the frame being drawn: read once, used by the menu and by the view. */
    std::vector<SectionIssue> frameIssues_;
    /** @brief Middle of each menu entry in the last Draw. */
    std::array<ImVec2, SectionCount> navigationCenters_{};
    std::string status_;
    bool statusIsError_ = false;
    Section section_ = Section::Overview;
    bool closeRequested_ = false;
    /** @brief Whether the Task view shows its details (file, modules, scenario parameters, metrics). */
    bool taskDetailsShown_ = false;
    /** @brief The change of kind waiting for its confirmation: the action group and what it becomes. */
    std::string actionKindGroup_;
    editor::ActionKind actionKindChoice_;
    /** @brief The weight fields of the Task view, one per reward channel: those of task.json between two edits. */
    std::vector<double> rewardWeights_;
};

} // namespace ppokit::studio
