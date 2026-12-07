/**
 * @file PPOKit/studio/project_window.cpp
 * @brief The window of one open project: top bar, menu, section views.
 */
#include "project_window.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/console_lines.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/task_rewards.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <exception>
#include <fstream>
#include <random>
#include <optional>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Width of the menu, in pixels at the studio font size. */
constexpr float NavigationWidth = 190.F;
/** @brief Console lines kept in the window (the program's full history is its journal). */
constexpr std::size_t MaximumConsoleLines = editor::Process::MaximumLines;
/** @brief Least height of the lines of the Console page, in lines of text. */
constexpr float MinimumConsoleLines = 8.F;
/** @brief Width of the search field of the Console page, in font sizes. */
constexpr float ConsoleSearchWidthInEms = 16.F;
/** @brief Read-only runs and viewers never need to wait for an optimizer checkpoint. */
constexpr auto InteractiveStopTimeout = std::chrono::seconds(2);
/** @brief How often the "where Train starts from" line is read again from the disk. */
constexpr auto TrainStartPeriod = std::chrono::seconds(1);
/** @brief How often the Overview reads the journal and the checkpoints again. */
constexpr auto OverviewPeriod = std::chrono::seconds(1);

/** @brief One entry of the menu. */
struct SectionInfo final
{
    ProjectWindow::Section section;
    char const* label;
    char const* help;
    /** @brief Caption of the group this entry opens ("Set up"), null inside a group. */
    char const* group;
};

constexpr SectionInfo Sections[] = {
    {ProjectWindow::Section::Overview, "Overview", "Where the project stands: its last training, BEST and LATEST.", nullptr},
    {ProjectWindow::Section::Environment, "Environment", "Simulation module and scenario settings.", "Set up"},
    {ProjectWindow::Section::Task, "Task", "What the agent sees, what it controls and what it is rewarded for (task.json).",
        nullptr},
    {ProjectWindow::Section::Network, "Network", "Actor and critic block graphs (network.json).", nullptr},
    {ProjectWindow::Section::Training, "Training", "PPO and GAE parameters (training.json).", "Train"},
    {ProjectWindow::Section::Curriculum, "Curriculum",
        "Stages from easy to hard and their progress. Optional: a curriculum run by ppokit-run is switched on or "
        "off here.",
        nullptr},
    {ProjectWindow::Section::Evaluation, "Evaluation",
        "Evaluation suites (eval/): seeds, gates on the metrics, campaigns during training, the BEST policy.", nullptr},
    {ProjectWindow::Section::Run, "Run",
        "Curves of the last training, live while it runs: rewards, PPO statistics, probes, reward weights.", "Follow"},
    {ProjectWindow::Section::Console, "Console", "What the program writes while it trains, evaluates or plays.", nullptr},
};

/** @brief Height of a menu entry, in text lines. */
constexpr float NavigationEntryLines = 1.7F;
/** @brief Room left of the text of a menu entry and right of its dot, in text lines. */
constexpr float NavigationPaddingInLines = 0.7F;
/** @brief Radius of the dot at the right of a menu entry, in text lines. */
constexpr float NavigationDotInLines = 0.18F;
/** @brief Padding inside the menu, in text lines. */
constexpr float NavigationInsetInLines = 0.45F;
/** @brief Padding around the view of a section, in text lines: left and right, then top and bottom. */
constexpr ImVec2 SectionPaddingInLines{1.5F, 1.1F};
/** @brief Diameter of the dot before the state of the run, in font sizes. */
constexpr float RunStateDotInEms = 0.42F;
/** @brief Label of the button of the launch settings (launch_settings.cpp), to reserve its width. */
constexpr char LaunchSettingsLabel[] = "Launch settings...";
/** @brief Width of the selector of an action's kind, in font sizes. */
constexpr float ActionKindSelectorWidthInEms = 9.F;
/** @brief Width of the field of a reward weight, in font sizes. */
constexpr float RewardWeightWidthInEms = 7.F;
/** @brief Width, in font sizes, of the selector of the environment the viewer watches. */
constexpr float WatchedEnvironmentWidthInEms = 6.F;
/** @brief Title, and identifier, of the confirmation of a change of kind. */
constexpr char ActionKindPopup[] = "Change action kind";
/** @brief The kinds an action can take, in the order of the selector. */
constexpr schema::ActionHead ActionKinds[] = {
    schema::ActionHead::Gaussian, schema::ActionHead::Bernoulli, schema::ActionHead::Categorical};

/** @brief The launch buttons of the top bar, in this order. */
struct CommandButton final
{
    schema::ProjectCommand command;
    char const* label;
};

constexpr CommandButton CommandButtons[] = {
    {schema::ProjectCommand::Train, "Train"},
    {schema::ProjectCommand::Evaluate, "Evaluate"},
    {schema::ProjectCommand::Inference, "Play"},
};

char const* Verb(schema::ProjectCommand command) noexcept
{
    switch (command)
    {
    case schema::ProjectCommand::Train:
        return "Training";
    case schema::ProjectCommand::Evaluate:
        return "Evaluating";
    case schema::ProjectCommand::Inference:
        return "Playing";
    }
    return "Running";
}

char const* CommandHelp(schema::ProjectCommand command) noexcept
{
    switch (command)
    {
    case schema::ProjectCommand::Train:
        return "Train the agent: resumes from checkpoints/latest.ppokit when it exists. The Run section shows the "
               "curves live.";
    case schema::ProjectCommand::Evaluate:
        return "Evaluate the trained policy on the seeds of the evaluation suites (eval/), which training never sees.";
    case schema::ProjectCommand::Inference:
        return "Run the trained policy (for FlightControl3D: fly it in the 3D view).";
    }
    return "";
}

std::string Elapsed(std::chrono::steady_clock::time_point start)
{
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return editor::FormatDuration(seconds);
}

/** @brief Width an ordinary button takes for `label`. */
float ButtonWidth(char const* label)
{
    return ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.F;
}

/** @brief The section whose view shows the part of the project a remark is about. */
ProjectWindow::Section SectionOf(schema::ProjectPart part) noexcept
{
    switch (part)
    {
    case schema::ProjectPart::Task:
        return ProjectWindow::Section::Task;
    case schema::ProjectPart::Network:
        return ProjectWindow::Section::Network;
    case schema::ProjectPart::Settings:
        return ProjectWindow::Section::Environment;
    case schema::ProjectPart::Curriculum:
        return ProjectWindow::Section::Curriculum;
    case schema::ProjectPart::Training:
        return ProjectWindow::Section::Training;
    case schema::ProjectPart::Evaluation:
        return ProjectWindow::Section::Evaluation;
    case schema::ProjectPart::Program:
        break;
    }
    // The program belongs to the project as a whole.
    return ProjectWindow::Section::Overview;
}

/** @brief Whether `issues` holds a problem of `section`. */
bool HasIssue(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section) noexcept
{
    return std::any_of(issues.begin(), issues.end(),
        [section](ProjectWindow::SectionIssue const& issue) { return issue.section == section; });
}

/** @brief The problems of `issues` about `section`, one per line. */
std::string IssueTextOf(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section)
{
    std::string text;
    for (ProjectWindow::SectionIssue const& issue : issues)
    {
        if (issue.section == section)
        {
            text += (text.empty() ? "" : "\n") + issue.problem.Text();
        }
    }
    return text;
}

/**
 * @brief A remark of the project check as a problem. A remark reads "<what is wrong>: <what
 *        follows from it>."; the first part is the summary, the second the detail.
 */
ViewProblem ProblemOf(std::string const& remark)
{
    std::size_t const colon = remark.find(": ");
    if (colon == std::string::npos || colon + 2 >= remark.size())
    {
        return {remark, {}};
    }
    std::string detail = remark.substr(colon + 2);
    detail[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(detail[0])));
    return {remark.substr(0, colon) + ".", std::move(detail)};
}

/**
 * @brief The reason a file reader gave, without the internal code of the JSON library
 *        ("[json.exception.parse_error.101] "): what remains says where the file is wrong.
 */
std::string PlainReason(std::string const& error)
{
    constexpr char CodeStart[] = "[json.exception.";
    std::size_t const start = error.find(CodeStart);
    std::size_t const end = start == std::string::npos ? std::string::npos : error.find("] ", start);
    if (end == std::string::npos)
    {
        return error;
    }
    return error.substr(0, start) + error.substr(end + 2);
}

} // namespace

ProjectWindow::ProjectWindow(std::filesystem::path const& folder, std::vector<std::filesystem::path> programs)
    : project_(schema::LoadProject(std::filesystem::absolute(folder))), scenario_(project_, programs), programs_(std::move(programs))
{
    Open();
}

ProjectWindow::~ProjectWindow() = default;

void ProjectWindow::Open()
{
    openIssues_.clear();
    for (schema::ProjectRemark const& remark : schema::CheckProjectParts(project_))
    {
        openIssues_.push_back({SectionOf(remark.part), ProblemOf(remark.message)});
    }
    try { references_ = schema::LoadPolicyReferences(project_.root); }
    catch (std::exception const& error)
    {
        ReportUnreadable(Section::Evaluation, "The policy references of the project", error.what());
    }
    if (std::filesystem::exists(project_.Task()))
    {
        try
        {
            task_ = schema::LoadTaskSchema(project_.Task());
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Task, "task.json", error.what());
        }
    }
    rewardWeights_ = task_ ? schema::RewardWeights(*task_) : std::vector<double>{};
    if (task_ && std::filesystem::exists(project_.Network()))
    {
        try
        {
            network_ = std::make_unique<GraphEditorView>(*task_,
                OpenGraphDocument(project_.Network(), project_.NetworkLayout()),
                GraphFiles{project_.Network(), project_.NetworkLayout()});
            network_->SetComponentFolder(project_.Components());
            if (!project_.networkEditable)
            {
                network_->SetReadOnly("This network is compiled into the program: it is shown here to read. "
                                      "Changing it needs a change of the program.");
            }
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Network, "network.json", error.what());
        }
    }
    // An explicitly declared native learner owns its settings even if an old training.json
    // is still present. Never show an editor whose values are ignored by the runtime.
    bool const ownSettings = !project_.learnerSettings.empty()
        || (!project_.settings.empty() && !std::filesystem::exists(project_.Training()));
    try
    {
        if (!ownSettings)
        {
            bool const separateTeamNetworks = task_ && task_->maximumAgents > 1
                && std::filesystem::path(project_.networkLibrary).stem() == "ppokit_graph_network";
            training_ = std::make_unique<TrainSettingsView>(project_.Training(), separateTeamNetworks);
        }
    }
    catch (std::exception const& error)
    {
        ReportUnreadable(Section::Training, "training.json", error.what());
    }
    if (task_)
    {
        try
        {
            evaluation_ = std::make_unique<EvaluationView>(
                project_.Evaluations(), project_.Checkpoints(), task_->metrics, references_);
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Evaluation, "The evaluation suites (eval/)", error.what());
        }
    }
    dashboard_ = std::make_unique<TrainingDashboardView>(project_.Journal());
}

void ProjectWindow::ReportUnreadable(Section section, std::string const& file, std::string const& error)
{
    openIssues_.push_back({section, {file + " cannot be read.",
        PlainReason(error) + ". Fix the file, then open the project again."}});
    console_.push_back("! " + file + ": " + error);
}

void ProjectWindow::Reload()
{
    // The views hold the task they were built for: none may outlive it.
    network_.reset();
    training_.reset();
    evaluation_.reset();
    task_.reset();
    Open();
}

bool ProjectWindow::Unsaved() const noexcept
{
    return (network_ && network_->Dirty()) || (training_ && training_->Dirty())
        || (evaluation_ && evaluation_->Dirty()) || scenario_.Dirty();
}

bool ProjectWindow::SaveAll()
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before saving project changes.", true);
        return false;
    }
    if (scenario_.Dirty() && !scenario_.Save())
    {
        Report(scenario_.Status(), true);
        return false;
    }
    if (network_ && network_->Dirty() && !network_->Save())
    {
        Report("network.json was not saved: fix the network first (see the Network section).", true);
        return false;
    }
    if (training_ && training_->Dirty() && !training_->Save())
    {
        Report("training.json was not saved: " + training_->Status(), true);
        return false;
    }
    if (evaluation_ && evaluation_->Dirty() && !evaluation_->Save())
    {
        Report("The evaluation suites were not saved: " + evaluation_->Status(), true);
        return false;
    }
    return true;
}

bool ProjectWindow::ConfigurationLocked() const noexcept
{
    if (running_)
    {
        return true;
    }
    if (!control_ || !control_->Connected())
    {
        return false;
    }
    ipc::State const state = control_->LastState();
    return state != ipc::State::Stopped && state != ipc::State::Error;
}

void ProjectWindow::ApplyEditingPolicy() noexcept
{
    bool const allowed = !ConfigurationLocked();
    scenario_.SetEditingAllowed(allowed);
    if (network_) network_->SetEditingAllowed(allowed);
    if (training_) training_->SetEditingAllowed(allowed);
    if (evaluation_) evaluation_->SetEditingAllowed(allowed);
}

void ProjectWindow::VerifyLaunchCompatibility(schema::ProjectCommand command,
    std::vector<std::string> const& arguments) const
{
    if (!task_ || !std::filesystem::is_regular_file(project_.Network())) return;
    auto has = [&arguments](std::string const& flag) {
        return std::find(arguments.begin(), arguments.end(), flag) != arguments.end();
    };
    auto value = [&arguments](std::string const& flag) -> std::string {
        auto const found = std::find(arguments.begin(), arguments.end(), flag);
        return found != arguments.end() && std::next(found) != arguments.end() ? *std::next(found) : std::string();
    };
    std::filesystem::path artifact;
    if (command == schema::ProjectCommand::Train)
    {
        if (!has("--fresh")) artifact = project_.LatestCheckpoint();
    }
    else if (!value("--policy").empty()) artifact = project_.root / value("--policy");
    else
    {
        std::string const role = value("--model");
        if (role == "LATEST") artifact = project_.TrainingPolicy();
        else if (!role.empty() && role != "BEST")
        {
            for (auto const& reference : references_)
                if (reference.role == role) artifact = reference.file;
        }
        else if (role != "BEST" && !has("--best")) artifact = project_.Policy();
    }
    if (artifact.empty() || !std::filesystem::is_regular_file(artifact)) return;
    std::ifstream stream(artifact, std::ios::binary);
    std::string line;
    // A checkpoint in the program's own format is not PPOKit's to check.
    if (!std::getline(stream, line) || !artifacts::IsArtifactHeaderLine(line)) return;
    artifacts::ArtifactHeader const header = artifacts::ReadArtifactHeader(artifact);
    if (header.identity.backend != "graph") return;
    auto const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
    artifacts::RequireCompatible(header.identity,
        schema::ArtifactIdentityOf(*task_, graphs, header.identity.backend), artifact.filename().u8string());
}

void ProjectWindow::RefreshTrainStart()
{
    trainStartReadAt_ = std::chrono::steady_clock::now();
    trainStart_.clear();
    trainStartMode_ = editor::TrainStart::Default;
    std::optional<std::vector<std::string>> const arguments =
        schema::CommandArguments(project_, schema::ProjectCommand::Train);
    bool const runner = TrainsWithRunner();
    if (!arguments || !runner)
    {
        return;
    }
    editor::TrainStart start = editor::TrainStartOf(*arguments);
    try
    {
        start = editor::TrainStartOf(launchSettings_.Arguments(schema::ProjectCommand::Train, *arguments));
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet (an update budget of zero) say so themselves.
    }
    trainStartMode_ = start;
    trainStart_ = editor::DescribeTrainStart(editor::ReadTrainCheckpoint(project_.LatestCheckpoint()), start);
}

void ProjectWindow::Report(std::string message, bool error)
{
    status_ = std::move(message);
    statusIsError_ = error;
}

bool ProjectWindow::Running() noexcept
{
    return process_.Running();
}

bool ProjectWindow::Launch(schema::ProjectCommand command)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (viewerStopAt_)
    {
        Report("The previous viewer is still closing.", true);
        return false;
    }
    std::optional<std::vector<std::string>> const arguments = schema::CommandArguments(project_, command);
    if (!arguments)
    {
        Report(std::string("This project has no ") + schema::CommandName(command) + " command (project.json).", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, command, programs_);
    if (program.empty())
    {
        std::string const executable = schema::CommandExecutable(project_, command);
        Report("Program '" + executable + "' not found: build it (cmake --build ... --target " + executable
                   + "), or put it in the project folder.",
            true);
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    std::string publicCommand;
    try
    {
        auto launchArguments = *arguments;
        if (program.stem() == "ppokit-run") launchArguments = launchSettings_.Arguments(command, std::move(launchArguments));
        if (program.stem() == "ppokit-run") VerifyLaunchCompatibility(command, launchArguments);
        publicCommand = editor::QuoteCommandLine(program, launchArguments);
        std::unique_ptr<ipc::Supervisor> session;
        if (program.stem() == "ppokit-run" || project_.controlProtocol == "udp/1")
        {
            session = std::make_unique<ipc::Supervisor>();
            launchArguments.insert(launchArguments.end(), {"--control", session->Endpoint()});
        }
        process_.Start(program, launchArguments, project_.root);
        control_ = std::move(session);
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    running_ = command;
    // A training starts with its observers on environment 0; the saved settings say how many it steps.
    runEnvironments_ = command == schema::ProjectCommand::Train && training_
        ? training_->Document().Values().Environments() : 1;
    runObserved_ = runEnvironments_ > 1 && HasObservers();
    watchedEnvironment_ = 0;
    requestedEnvironment_ = 0;
    ApplyEditingPolicy();
    started_ = std::chrono::steady_clock::now();
    stopRequested_ = false;
    savingAt_.reset();
    escalated_ = false;
    console_.push_back("> " + publicCommand);
    loadedModel_.StartRun();
    Report(std::string(Verb(command)) + (unsaved ? " (changes saved first)." : "."), false);
    section_ = command == schema::ProjectCommand::Train ? Section::Run : Section::Console;
    if (command == schema::ProjectCommand::Train)
    {
        dashboard_->SetFollow(true);
    }
    // Open the world's view for training and inference when the project has a Visualiseur.
    if ((command == schema::ProjectCommand::Train || command == schema::ProjectCommand::Inference)
        && !viewer_.Running())
    {
        OpenViewer(true);
    }
    return true;
}

bool ProjectWindow::ReadyToClose()
{
    Poll();
    if (!process_.Running())
    {
        RequestViewerStop();
        return !viewer_.Running();
    }
    if (!stopRequested_)
    {
        RequestStop();
    }
    return false;
}

void ProjectWindow::RequestStop()
{
    if (!process_.Running())
    {
        return;
    }
    if (stopRequested_) return;
    if (!control_)
    {
        // A program the studio does not supervise cannot be asked to save: it is ended.
        Kill();
        return;
    }
    control_->Request(ipc::Command::Stop);
    stopRequested_ = true;
    stopAt_ = std::chrono::steady_clock::now();
    savingAt_.reset();
    if (viewerForRun_) RequestViewerStop();
    Report(running_ == schema::ProjectCommand::Train
        ? "Stop requested: waiting for a complete update and checkpoint."
        : "Stop requested: closing inference/evaluation and its viewer.", false);
}

void ProjectWindow::RequestViewerStop()
{
    if (!viewer_.Running() || viewerStopAt_) return;
    if (viewerControl_) viewerControl_->Request(ipc::Command::Stop);
    viewerStopAt_ = std::chrono::steady_clock::now();
}

void ProjectWindow::Kill()
{
    if (viewerForRun_) RequestViewerStop();
    process_.Kill();
    Poll();
}

void ProjectWindow::WatchEnvironment(std::uint32_t environment) noexcept
{
    if (ChoosesWatchedEnvironment() && environment < runEnvironments_)
    {
        watchedEnvironment_ = environment;
    }
}

bool ProjectWindow::ChoosesWatchedEnvironment() const noexcept
{
    return running_ == schema::ProjectCommand::Train && control_ && runEnvironments_ > 1 && runObserved_;
}

bool ProjectWindow::HasObservers() const
{
    if (!task_)
    {
        return false;
    }
    try
    {
        return !schema::LoadBlockGraph(project_.Network(), *task_).observers.empty();
    }
    catch (std::exception const&)
    {
        // A network that does not load starts no training: nothing to watch.
        return false;
    }
}

void ProjectWindow::SendWatchedEnvironment()
{
    if (!ChoosesWatchedEnvironment() || watchedEnvironment_ == requestedEnvironment_ || !control_->Connected())
    {
        return;
    }
    // Refused while another command is pending: asked again at the next poll.
    if (control_->Observe(watchedEnvironment_))
    {
        requestedEnvironment_ = watchedEnvironment_;
    }
}

void ProjectWindow::Poll()
{
    SendWatchedEnvironment();
    if (control_) control_->Tick();
    if (viewerControl_) viewerControl_->Tick();
    if (viewerStopAt_ && std::chrono::steady_clock::now() - *viewerStopAt_ >= InteractiveStopTimeout)
        viewer_.Kill();
    if (!viewer_.Running()) { viewerControl_.reset(); viewerStopAt_.reset(); }
    auto const timeout = running_ == schema::ProjectCommand::Train
        ? std::chrono::seconds(launchSettings_.stopTimeoutSeconds) : InteractiveStopTimeout;
    if (stopRequested_ && control_ && control_->LastState() == ipc::State::Saving && !savingAt_)
    {
        // A save is forward progress, not a hung stop. Give this bounded phase its
        // own deadline so a large durable checkpoint is not killed at the old edge.
        savingAt_ = std::chrono::steady_clock::now();
    }
    auto const stopPhaseStarted = savingAt_.value_or(stopAt_);
    if (stopRequested_ && process_.Running()
        && std::chrono::steady_clock::now() - stopPhaseStarted >= timeout)
    {
        escalated_ = true;
        process_.Kill();
    }
    for (std::string& line : process_.TakeLines())
    {
        loadedModel_.Read(line);
        console_.push_back(std::move(line));
    }
    if (console_.size() > MaximumConsoleLines)
    {
        console_.erase(console_.begin(), console_.begin() + static_cast<std::ptrdiff_t>(console_.size() - MaximumConsoleLines));
    }
    if (running_ && !process_.Running())
    {
        int const code = process_.ExitCode().value_or(-1);
        for (std::string& line : process_.TakeLines())
        {
            loadedModel_.Read(line);
            console_.push_back(std::move(line));
        }
        console_.push_back("< exit code " + std::to_string(code));
        std::string const what = schema::CommandName(*running_);
        Report(code == 0 ? what + " finished." : what + " ended with exit code " + std::to_string(code) + ": see the Console.",
            code != 0);
        if (escalated_) Report(what + " exceeded its stop timeout and was terminated.", true);
        if (viewerForRun_) RequestViewerStop();
        viewerForRun_ = false;
        control_.reset();
        if (evaluation_ && *running_ != schema::ProjectCommand::Inference) evaluation_->RefreshResults();
        running_.reset();
        stopRequested_ = false;
        savingAt_.reset();
        // The run that just ended may have written a checkpoint.
        trainStartReadAt_.reset();
    }
    ApplyEditingPolicy();
}

OverviewFigure ProjectWindow::BestOfProject() const
{
    if (evaluation_)
    {
        // The first suite that keeps a BEST speaks for the project.
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
        {
            try
            {
                if (std::optional<eval::BestRecord> const best = eval::ReadBest(project_.Checkpoints(), suite.name))
                {
                    return BestFigure(best, suite.ranking.empty() ? std::string() : suite.ranking.front().metric);
                }
            }
            catch (std::exception const&)
            {
                // A BEST manifest that does not read is reported by Evaluation, where it is shown.
            }
        }
    }
    return BestFigure(std::nullopt, {});
}

OverviewModel ProjectWindow::Overview() const
{
    OverviewModel model;
    runtime::RunLog const* const log = dashboard_->Log();
    if (log == nullptr || log->updates.empty())
    {
        return model;
    }
    model.trained = true;
    std::error_code error;
    std::filesystem::file_time_type const written = std::filesystem::last_write_time(project_.Journal(), error);
    if (!error)
    {
        // C++17 does not convert the clock of files to the system clock: the age of the file is the same on both.
        auto const age = std::chrono::duration_cast<std::chrono::seconds>(std::filesystem::file_time_type::clock::now() - written);
        std::time_t const now = std::time(nullptr);
        model.when = WhenText(now - static_cast<std::time_t>(age.count()), now);
    }
    model.duration = editor::FormatDuration(log->updates.back().elapsedSeconds);
    model.meanReturn = editor::ReturnSeries(*log);
    model.best = BestOfProject();
    model.latest = LatestFigure(editor::ReadTrainCheckpoint(project_.LatestCheckpoint()), trainStartMode_);
    model.evaluation = EvaluationFigure(*log);
    // A curriculum that is switched off is not part of where the project stands.
    if (!project_.externalCurriculum.empty() && project_.curriculumEnabled)
    {
        model.curriculum = CurriculumLine(scenario_.CurriculumStatus());
    }
    return model;
}

std::vector<ProjectWindow::SectionIssue> ProjectWindow::Issues() const
{
    std::vector<SectionIssue> issues = openIssues_;
    // A view adds its own problem only where opening the project found none: the remark
    // made at opening already says it in plain words.
    if (network_ && !network_->LastValidation().valid && !HasIssue(issues, Section::Network))
    {
        // The view says it itself, under the graph, with a link to the block concerned.
        issues.push_back({Section::Network, {"The network cannot train yet.", network_->ValidationText()}, true});
    }
    ViewProblem environment = scenario_.EnvironmentProblem();
    if (environment.Any() && !HasIssue(issues, Section::Environment))
    {
        issues.push_back({Section::Environment, std::move(environment)});
    }
    ViewProblem curriculum = scenario_.CurriculumProblem();
    if (curriculum.Any() && !HasIssue(issues, Section::Curriculum))
    {
        issues.push_back({Section::Curriculum, std::move(curriculum)});
    }
    return issues;
}

std::string ProjectWindow::IssueText(Section section) const
{
    return IssueTextOf(Issues(), section);
}

ImVec2 ProjectWindow::NavigationEntryCenter(Section section) const noexcept
{
    return navigationCenters_[static_cast<std::size_t>(section)];
}

void ProjectWindow::Draw()
{
    Poll();
    frameIssues_ = Issues();
    DrawTopBar();
    float const line = ImGui::GetTextLineHeight();
    float const height = ImGui::GetContentRegionAvail().y;
    float const inset = line * NavigationInsetInLines;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(inset, inset));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild("navigation", ImVec2(NavigationWidth * ImGui::GetFontSize() / StudioFontSize, height),
        ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    DrawNavigation();
    ImGui::EndChild();
    // One line separates the menu from the view.
    ImGui::GetWindowDrawList()->AddLine(ImVec2(ImGui::GetItemRectMax().x, ImGui::GetItemRectMin().y),
        ImGui::GetItemRectMax(), ImGui::GetColorU32(Hairline));
    ImGui::SameLine(0.F, 0.F);
    ImGuiWindowFlags const flags = ImGuiWindowFlags_NoBackground;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(line * SectionPaddingInLines.x, line * SectionPaddingInLines.y));
    ImGui::BeginChild("section", ImVec2(0.F, height), ImGuiChildFlags_AlwaysUseWindowPadding, flags);
    ImGui::PopStyleVar();
    DrawSection();
    ImGui::EndChild();
}

void ProjectWindow::DrawTopBar()
{
    if (IconButton("back", StudioIcon::Back, "Back to the start screen (unsaved changes must be saved or discarded "
                                             "first)."))
    {
        closeRequested_ = true;
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    TitleText(project_.name.c_str());
    ItemTooltip(project_.root.string().c_str());
    float const nameEnd = ImGui::GetItemRectMax().x;

    std::string const state = RunStateText();
    bool const running = running_.has_value();
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const width = RunStateWidth(state) + spacing + (running ? RunningActionsWidth() : LaunchActionsWidth());
    // The state and the actions end the line of the project; on a narrow window they go under it.
    float const available = ImGui::GetContentRegionAvail().x;
    if (nameEnd + spacing + width <= ImGui::GetCursorScreenPos().x + available)
    {
        ImGui::SameLine(ImGui::GetCursorPosX() + available - width);
    }
    DrawRunState(state);
    ImGui::SameLine();
    if (running)
    {
        DrawRunningActions();
    }
    else
    {
        DrawLaunchActions();
    }
    DrawMessages();
    ImGui::Separator();
}

std::string ProjectWindow::RunStateText() const
{
    if (running_)
    {
        char const* verb = Verb(*running_);
        if (stopRequested_)
        {
            verb = "Stopping";
        }
        else if (control_ && control_->Connected() && control_->LastState() == ipc::State::Paused)
        {
            verb = "Paused";
        }
        return std::string(verb) + " \xC2\xB7 " + Elapsed(started_);
    }
    if (control_)
    {
        // A run started from a terminal and followed here (Run > Connect a command-line run).
        return control_->Connected() ? std::string("Command-line run \xC2\xB7 ") + ipc::Name(control_->LastState())
                                     : std::string("Waiting for the command-line run");
    }
    return "Idle";
}

float ProjectWindow::RunStateWidth(std::string const& text) const
{
    return ImGui::GetFontSize() * RunStateDotInEms + ImGui::GetStyle().ItemInnerSpacing.x
        + ImGui::CalcTextSize(text.c_str()).x;
}

void ProjectWindow::DrawRunState(std::string const& text) const
{
    float const diameter = ImGui::GetFontSize() * RunStateDotInEms;
    float const height = ImGui::GetFrameHeight();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(diameter, height));
    // Green while nothing is wrong, whether a program runs or not; the messages under the bar say the rest.
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + height * 0.5F),
        diameter * 0.5F, ImGui::GetColorU32(HealthColor(editor::Health::Good)));
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", text.c_str());
}

bool ProjectWindow::Pausable() const noexcept
{
    return control_ && control_->Connected() && !stopRequested_;
}

void ProjectWindow::DrawPauseButton()
{
    bool const paused = control_->LastState() == ipc::State::Paused;
    if (ImGui::Button(paused ? "Resume" : "Pause"))
    {
        control_->Request(paused ? ipc::Command::Resume : ipc::Command::Pause);
    }
    ItemTooltip(paused ? "Continue the run where it paused." : "Hold the run after its current step; nothing is lost.");
}

float ProjectWindow::LaunchActionsWidth() const
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float width = ButtonWidth(LaunchSettingsLabel);
    for (CommandButton const& button : CommandButtons)
    {
        bool const primary = button.command == schema::ProjectCommand::Train;
        width += (primary ? IconLabelButtonWidth(button.label) : ButtonWidth(button.label)) + spacing;
    }
    if (Pausable())
    {
        width += ButtonWidth("Resume") + spacing;
    }
    return width;
}

bool ProjectWindow::CanLaunch(schema::ProjectCommand command) const
{
    return schema::CommandArguments(project_, command).has_value() && !ConfigurationLocked() && !viewerStopAt_;
}

void ProjectWindow::DrawLaunchActions()
{
    // The checkpoint changes on disk (a run from a terminal) and the launch settings in their
    // panel: where Train starts from is read again every second while nothing runs.
    if (!trainStartReadAt_ || std::chrono::steady_clock::now() - *trainStartReadAt_ >= TrainStartPeriod)
    {
        RefreshTrainStart();
    }
    if (Pausable())
    {
        // A command-line run followed here can be paused; its own terminal stops it.
        DrawPauseButton();
        ImGui::SameLine();
    }
    for (CommandButton const& button : CommandButtons)
    {
        bool const offered = schema::CommandArguments(project_, button.command).has_value();
        bool const enabled = CanLaunch(button.command);
        bool const primary = button.command == schema::ProjectCommand::Train;
        std::string help = offered ? CommandHelp(button.command) : "project.json has no such command.";
        if (primary && offered && !trainStart_.empty())
        {
            help += "\n\n" + trainStart_;
        }
        bool pressed = false;
        if (primary)
        {
            // The only filled button of the window.
            pressed = IconLabelButton(button.label, StudioIcon::Train, help.c_str(), enabled, true);
        }
        else
        {
            ImGui::BeginDisabled(!enabled);
            pressed = ImGui::Button(button.label);
            ImGui::EndDisabled();
            ItemTooltip(help.c_str());
        }
        if (pressed)
        {
            Launch(button.command);
        }
        ImGui::SameLine();
    }
    launchSettings_.Draw(project_, references_, TrainsWithRunner());
}

float ProjectWindow::RunningActionsWidth() const
{
    float width = ButtonWidth(StopLabel());
    if (Pausable())
    {
        width += ButtonWidth("Resume") + ImGui::GetStyle().ItemSpacing.x;
    }
    return width;
}

void ProjectWindow::DrawRunningActions()
{
    if (Pausable())
    {
        DrawPauseButton();
        ImGui::SameLine();
    }
    char const* stopHelp = "Stop the run and its automatically opened viewer.";
    if (stopRequested_) stopHelp = "End the program at once (the last complete checkpoint stays).";
    else if (running_ == schema::ProjectCommand::Train)
        stopHelp = "Ask training to save a checkpoint and stop after the current update.";
    bool const pressed = ImGui::Button(StopLabel());
    ItemTooltip(stopHelp);
    stopButtonCenter_ = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    stopButtonCenter_.x = (stopButtonCenter_.x + maximum.x) * 0.5F;
    stopButtonCenter_.y = (stopButtonCenter_.y + maximum.y) * 0.5F;
    if (pressed) StopOrKill();
}

void ProjectWindow::DrawMessages()
{
    if (!status_.empty())
    {
        if (statusIsError_)
        {
            StatusLine(editor::Health::Watch, status_.c_str());
        }
        else
        {
            MutedWrapped(status_.c_str());
        }
    }
    if (control_)
    {
        if (!control_->LastError().empty())
        {
            StatusLine(editor::Health::Watch, control_->LastError().c_str());
        }
        auto const command = control_->LastCommandResult();
        if (command && command->state == ipc::CommandState::Indeterminate)
        {
            StatusLine(editor::Health::Watch, "The run did not confirm the last command.", command->message.c_str());
        }
    }
    if (std::optional<editor::LoadedModel> const& model = loadedModel_.Model())
    {
        // What the program itself reported: the model really loaded, not the one selected.
        std::string const loaded = "Model loaded: " + editor::DescribeLoadedModel(*model);
        MutedWrapped(loaded.c_str());
        std::string const details = "Role " + model->role + "\nFile " + model->file + "\nCheckpoint update " + model->update
            + "\nSHA-256 " + model->sha256 + "\n\nReported by the program after it verified the file.";
        ItemTooltip(details.c_str());
    }
}

void ProjectWindow::DrawWatchedEnvironment()
{
    if (!ChoosesWatchedEnvironment())
    {
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "The viewer shows");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * WatchedEnvironmentWidthInEms);
    std::string const current = "Env " + std::to_string(watchedEnvironment_);
    if (ImGui::BeginCombo("##watched-environment", current.c_str()))
    {
        for (std::uint32_t environment = 0; environment < runEnvironments_; ++environment)
        {
            std::string const label = "Env " + std::to_string(environment);
            if (ImGui::Selectable(label.c_str(), environment == watchedEnvironment_))
            {
                WatchEnvironment(environment);
            }
        }
        ImGui::EndCombo();
    }
    std::string const help = "Environment the viewer shows. This training steps " + std::to_string(runEnvironments_)
        + " environments together and the viewer watches one of them; choose another at any time, the view "
          "starts over on it at the next step. Watching changes nothing in the training.";
    ItemTooltip(help.c_str());
}

namespace {

/** @brief The registered ppokit-viewer, or empty. */
std::filesystem::path FindViewer(std::vector<std::filesystem::path> const& programs)
{
    for (std::filesystem::path const& program : programs)
    {
        if (program.stem() == "ppokit-viewer")
        {
            return program;
        }
    }
    return {};
}

/** @brief The "port" an observer's configuration sends to, if it has one. */
std::optional<int> ObserverPort(schema::ObserverSpec const& observer)
{
    nlohmann::json const config = nlohmann::json::parse(observer.config, nullptr, false);
    if (!config.is_object() || !config.contains("port") || !config.at("port").is_number())
    {
        return std::nullopt;
    }
    return config.at("port").get<int>();
}

} // namespace

void ProjectWindow::OpenViewer(bool const quietWithoutVisualiseur)
{
    if (!task_)
    {
        if (!quietWithoutVisualiseur)
        {
            Report("The project's task.json must be valid to find its Visualiseur.", true);
        }
        return;
    }
    try
    {
        schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
        for (schema::ObserverSpec const& observer : graphs.observers)
        {
            std::optional<int> const port = ObserverPort(observer);
            if (!port)
            {
                continue;
            }
            std::filesystem::path const viewer = FindViewer(programs_);
            if (viewer.empty())
            {
                Report("ppokit-viewer not found: build it (cmake --build ... --target ppokit-viewer).", true);
                return;
            }
            auto session = std::make_unique<ipc::Supervisor>();
            viewer_.Start(viewer, {"--view", observer.component.library->Path().string(), "--port", std::to_string(*port),
                "--control", session->Endpoint()}, project_.root);
            viewerControl_ = std::move(session);
            viewerStopAt_.reset();
            viewerForRun_ = quietWithoutVisualiseur;
            Report("Viewer opened on '" + observer.name + "' (UDP port " + std::to_string(*port) + ").", false);
            return;
        }
        if (!quietWithoutVisualiseur)
        {
            Report("No Visualiseur in the Observers canvas sends frames (an observer with a \"port\" setting).", true);
        }
    }
    catch (std::exception const& error)
    {
        if (!quietWithoutVisualiseur)
        {
            Report(error.what(), true);
        }
    }
}

char const* ProjectWindow::StopLabel() const noexcept
{
    bool const unmanaged = running_ && !control_;
    return stopRequested_ || unmanaged ? "Kill" : "Stop";
}

void ProjectWindow::StopOrKill()
{
    if (stopRequested_)
    {
        Kill();
        return;
    }
    RequestStop();
}

void ProjectWindow::DrawNavigation()
{
    for (SectionInfo const& info : Sections)
    {
        if (info.group != nullptr)
        {
            // The groups follow the order of the work: set up, train, then follow the run.
            ImGui::Spacing();
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetTextLineHeight() * NavigationPaddingInLines);
            ImGui::TextColored(FaintText, "%s", info.group);
        }
        DrawNavigationEntry(info.section, info.label, info.help);
    }
}

/**
 * @brief One entry: its name, a tinted background when selected, and at most one dot: amber
 *        for a problem (its message is the tooltip), green on Run while a training runs, a
 *        grey ring when its file has unsaved changes.
 */
void ProjectWindow::DrawNavigationEntry(Section section, char const* label, char const* help)
{
    float const line = ImGui::GetTextLineHeight();
    float const height = line * NavigationEntryLines;
    float const width = ImGui::GetContentRegionAvail().x;
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    if (ImGui::InvisibleButton(label, ImVec2(width, height)))
    {
        if (section == Section::Curriculum) scenario_.Reload();
        section_ = section;
    }
    bool const selected = section_ == section;
    bool const hovered = ImGui::IsItemHovered();
    ImVec2 const bottomRight(topLeft.x + width, topLeft.y + height);
    navigationCenters_[static_cast<std::size_t>(section)] = ImVec2(topLeft.x + width * 0.5F, topLeft.y + height * 0.5F);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    if (selected || hovered)
    {
        drawList.AddRectFilled(topLeft, bottomRight, ImGui::GetColorU32(RaisedSurface), ImGui::GetStyle().FrameRounding);
    }
    drawList.AddText(ImVec2(topLeft.x + line * NavigationPaddingInLines, topLeft.y + (height - line) * 0.5F),
        selected ? ImGui::GetColorU32(ImGuiCol_Text) : ImGui::GetColorU32(MutedText), label);

    ImVec2 const dot(bottomRight.x - line * NavigationPaddingInLines, topLeft.y + height * 0.5F);
    float const radius = line * NavigationDotInLines;
    std::string const issues = IssueTextOf(frameIssues_, section);
    if (!issues.empty())
    {
        drawList.AddCircleFilled(dot, radius, ImGui::GetColorU32(HealthColor(editor::Health::Watch)));
        // The message must be readable at once: no hover delay.
        ItemTooltip(issues.c_str(), ImGuiHoveredFlags_None);
        return;
    }
    if (section == Section::Run && running_ == schema::ProjectCommand::Train)
    {
        drawList.AddCircleFilled(dot, radius, ImGui::GetColorU32(HealthColor(editor::Health::Good)));
        ItemTooltip("A training is running: its curves are live here.");
        return;
    }
    if (SectionUnsaved(section))
    {
        drawList.AddCircle(dot, radius, ImGui::GetColorU32(MutedText));
        std::string const unsaved = std::string(help) + "\n\nUnsaved changes.";
        ItemTooltip(unsaved.c_str());
        return;
    }
    ItemTooltip(help);
}

ProjectWindow::LeaveQuestion ProjectWindow::UnsavedQuestion() const
{
    LeaveQuestion question;
    bool const network = network_ && network_->Dirty();
    if (network)
    {
        std::size_t const count = std::max<std::size_t>(1, network_->UnsavedChanges().size());
        std::string line = std::to_string(count) + (count == 1 ? " change to " : " changes to ")
            + project_.Network().filename().string() + (count == 1 ? " is not saved" : " are not saved");
        std::string const changes = network_->UnsavedChangesText();
        question.lines.push_back(line + (changes.empty() ? "." : ": " + changes + "."));
    }
    std::size_t const networkLines = question.lines.size();
    if (scenario_.Dirty())
    {
        question.lines.push_back("The scenario settings have unsaved changes.");
    }
    if (training_ && training_->Dirty())
    {
        question.lines.push_back("training.json has unsaved changes.");
    }
    if (evaluation_ && evaluation_->Dirty())
    {
        question.lines.push_back("The evaluation suites (eval/) have unsaved changes.");
    }
    bool const onlyNetwork = network && question.lines.size() == networkLines;
    question.title = onlyNetwork ? "Save the network before leaving?" : "Save the project before leaving?";
    return question;
}

bool ProjectWindow::SectionUnsaved(Section section) const
{
    if (section == Section::Environment)
        return scenario_.Dirty();
    if (section == Section::Curriculum)
        return scenario_.Dirty();
    if (section == Section::Network)
    {
        return network_ && network_->Dirty();
    }
    if (section == Section::Training)
    {
        return training_ && training_->Dirty();
    }
    if (section == Section::Evaluation)
    {
        return evaluation_ && evaluation_->Dirty();
    }
    return false;
}

void ProjectWindow::DrawSectionIssues()
{
    bool any = false;
    for (SectionIssue const& issue : frameIssues_)
    {
        if (issue.section == section_ && !issue.shownByView)
        {
            StatusLine(editor::Health::Watch, issue.problem.summary.c_str(), issue.problem.detail.c_str());
            any = true;
        }
    }
    if (any)
    {
        ImGui::Spacing();
    }
}

void ProjectWindow::DrawSection()
{
    ApplyEditingPolicy();
    DrawSectionIssues();
    switch (section_)
    {
    case Section::Overview:
        DrawOverview();
        break;
    case Section::Environment:
        scenario_.DrawEnvironment();
        break;
    case Section::Network:
        DrawNetwork();
        break;
    case Section::Training:
        DrawTraining();
        break;
    case Section::Curriculum:
        DrawCurriculum();
        break;
    case Section::Evaluation:
        DrawEvaluation();
        break;
    case Section::Task:
        DrawTask();
        break;
    case Section::Run:
        DrawRun();
        break;
    case Section::Console:
        DrawConsole();
        break;
    }
}

void ProjectWindow::DrawOverview()
{
    // The figures come from files a run may be writing: they are read again every second.
    auto const now = std::chrono::steady_clock::now();
    if (!overviewReadAt_ || now - *overviewReadAt_ >= OverviewPeriod)
    {
        overviewReadAt_ = now;
        dashboard_->Refresh();
        scenario_.ReloadCurriculumStatus();
        overview_ = Overview();
    }
    if (studio::DrawOverview(overview_))
    {
        section_ = Section::Run;
    }
}

void ProjectWindow::OpenCurriculum()
{
    if (project_.HasDeclaredCurriculum()) scenario_.Reload();
    section_ = Section::Curriculum;
}

void ProjectWindow::DrawNetwork()
{
    ViewHeader("Network", "The blocks that turn what the agent sees into actions.");
    if (network_)
    {
        network_->Draw();
        return;
    }
    // Without a network the first line of the view already says why (DrawSectionIssues).
    if (!task_)
    {
        MutedWrapped("The network needs a valid task.json first.");
    }
}

void ProjectWindow::DrawEvaluation()
{
    if (evaluation_)
    {
        if (evaluation_->Draw(dashboard_->Log(), CanLaunch(schema::ProjectCommand::Evaluate)))
        {
            Launch(schema::ProjectCommand::Evaluate);
        }
        return;
    }
    if (BeginViewColumn("evaluation"))
    {
        ViewHeader("Evaluation",
            "Checks the agent on scenarios it never trained on, and decides which policy is kept as BEST.");
        MutedWrapped("The suites need a valid task.json first: their metrics come from it.");
    }
    EndViewColumn();
}

bool ProjectWindow::TrainsWithRunner() const
{
    return std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Train)).stem() == "ppokit-run";
}

void ProjectWindow::DrawCurriculum()
{
    if (BeginViewColumn("curriculum"))
    {
        if (project_.HasDeclaredCurriculum())
        {
            scenario_.DrawCurriculumHeader();
            if (DrawCurriculumSwitch()) scenario_.DrawCurriculum();
        }
        else
        {
            ViewHeader("Curriculum", "Optional. Train on easy scenarios first and move on once the agent succeeds.");
            DrawNoCurriculum();
        }
    }
    EndViewColumn();
}

void ProjectWindow::DrawNoCurriculum()
{
    if (!TrainsWithRunner())
    {
        // Only ppokit-run runs a curriculum file: a program of its own trains as it sees fit.
        MutedWrapped("This project declares no curriculum, and its Train command runs a program of its own: "
            "a curriculum file is run by ppokit-run only.");
        if (!project_.learnerSettings.empty() && ImGui::Button("Open native training settings"))
            section_ = Section::Training;
        return;
    }
    MutedWrapped("This project has no curriculum: every episode uses the environment as configured.");
    MutedWrapped("ppokit-run runs the curriculum a project declares in project.json: \"externalCurriculum\": "
        "\"curriculum.json\", a file of stages with what each one sets and when training moves on. A project "
        "created with ppokit-new or with the Studio has both; \"curriculumEnabled\" switches it on and off.");
}

bool ProjectWindow::DrawCurriculumSwitch()
{
    bool enabled = project_.curriculumEnabled;
    bool const running = Running();
    ImGui::BeginDisabled(running);
    if (ImGui::Checkbox("Use a curriculum", &enabled))
    {
        try
        {
            schema::SetCurriculumEnabled(project_, enabled);
            Report(enabled ? "Curriculum switched on: Train follows its stages."
                           : "Curriculum switched off: Train runs standard training. The stages are kept.",
                false);
        }
        catch (std::exception const& error)
        {
            Report(std::string("The curriculum switch was not saved: ") + error.what(), true);
        }
    }
    ImGui::EndDisabled();
    ItemTooltip("On: Train follows the stages below, from easy to hard.\n"
                "Off: Train runs standard training on the environment as configured. The stages and the "
                "progress already made stay saved: switching the curriculum on again continues at the same "
                "stage.\n"
                "Evaluation, BEST, checkpoints, resume and inference work the same either way.");
    if (running)
    {
        MutedWrapped("Stop the running process to change this.");
    }
    ImGui::Spacing();
    if (!project_.curriculumEnabled)
    {
        MutedWrapped("Train runs standard training on the environment as configured. The stages and the progress "
            "already made are kept: check the box to continue at the same stage.");
    }
    return project_.curriculumEnabled;
}

void ProjectWindow::DrawTraining()
{
    if (training_)
    {
        training_->Draw();
        return;
    }
    // A program that keeps its own training configuration: the page shows it, read only.
    if (BeginViewColumn("training"))
    {
        bool const learner = !project_.learnerSettings.empty();
        std::optional<std::size_t> const action = ViewHeader("Training",
            "How the program learns. This project keeps its training configuration itself: it is shown read only.",
            {{"Read again", "Read the configuration files again.", learner || !project_.settings.empty()}});
        if (action)
        {
            scenario_.Reload();
        }
        if (!learner && !project_.settings.empty())
        {
            MutedWrapped("This program owns its training configuration. The scenario source is shown below.");
            if (ImGui::TextLink("Open environment settings")) section_ = Section::Environment;
            if (project_.HasDeclaredCurriculum())
            {
                ImGui::SameLine();
                if (ImGui::TextLink("Open curriculum")) section_ = Section::Curriculum;
            }
        }
        if (learner || !project_.settings.empty())
        {
            scenario_.DrawLearnerSettings();
        }
        // Else training.json does not read: the first line of the view says why (DrawSectionIssues).
    }
    EndViewColumn();
}

void ProjectWindow::DrawTask()
{
    if (BeginViewColumn("task"))
    {
        ViewHeader("Task", "What the agent sees, what it controls and what it is rewarded for. Set by the environment: "
                           "read only, except the kind of an action and the reward weights.");
        // Without a task the first line of the view says why (DrawSectionIssues).
        if (task_)
        {
            DrawTaskObservation();
            DrawActionKinds();
        }
        // A change of kind reloads the project: the task may have to be read again.
        if (task_)
        {
            DrawTaskRewards();
            ImGui::Spacing();
            if (ImGui::TextLink(taskDetailsShown_ ? "Hide details###task-details" : "Show details###task-details"))
            {
                taskDetailsShown_ = !taskDetailsShown_;
            }
            ItemTooltip("The file, the modules, the scenario parameters and the episode metrics of the task.");
            if (taskDetailsShown_)
            {
                DrawTaskDetails();
            }
        }
    }
    EndViewColumn();
}

void ProjectWindow::DrawTaskObservation()
{
    std::size_t const groups = task_->observation.groups.size();
    std::string const count = std::to_string(task_->observation.size) + " values in " + std::to_string(groups)
        + (groups == 1 ? " group" : " groups");
    SectionHeader("The agent sees", count.c_str());
    if (!ImGui::BeginTable("observation", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit))
    {
        return;
    }
    ImGui::TableSetupColumn("Group", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Values", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableSetupColumn("Contents", ImGuiTableColumnFlags_WidthStretch);
    for (schema::ObservationGroup const& group : task_->observation.groups)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        MonoText(group.name.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ImGui::TableNextColumn();
        std::string const size = group.isSet ? "up to " + std::to_string(group.capacity) + " x " + std::to_string(group.features)
                                             : std::to_string(group.features);
        MonoText(size.c_str(), FaintText);
        if (group.isSet)
        {
            ItemTooltip("A set of entities (tracks, team mates): some places may be empty.");
        }
        ImGui::TableNextColumn();
        std::string names;
        for (std::string const& name : group.featureNames)
        {
            names += (names.empty() ? "" : ", ") + name;
        }
        MutedWrapped(names.c_str());
    }
    ImGui::EndTable();
}

void ProjectWindow::DrawTaskRewards()
{
    std::size_t const channels = task_->rewards.size();
    std::string const count = std::to_string(channels) + (channels == 1 ? " channel" : " channels");
    SectionHeader("It is rewarded for", count.c_str());
    bool const locked = ConfigurationLocked();
    // A field that was edited and left: its weight is saved once the table is drawn.
    bool edited = false;
    if (ImGui::BeginTable("rewards", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit))
    {
        ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Channel", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Weight", ImGuiTableColumnFlags_WidthFixed);
        for (std::size_t index = 0; index < channels; ++index)
        {
            schema::RewardChannel const& channel = task_->rewards[index];
            ImGui::PushID(static_cast<int>(index));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(channel.label.empty() ? channel.name.c_str() : channel.label.c_str());
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            MonoText(channel.name.c_str(), FaintText);
            ImGui::TableNextColumn();
            ImGui::BeginDisabled(locked);
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * RewardWeightWidthInEms);
            ImGui::InputDouble("##weight", &rewardWeights_[index], 0.0, 0.0, "%g");
            edited = edited || ImGui::IsItemDeactivatedAfterEdit();
            ImGui::EndDisabled();
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (edited)
    {
        // Saved or refused, the fields show the weights of task.json again.
        ChangeRewardWeights(rewardWeights_);
    }
    MutedWrapped(locked ? "Stop the running process to change a weight: a run takes its weights when it starts."
                        : "A weight is saved in task.json when its field is left. task.json is the only place "
                          "the weights are read from: the next training, new or resumed, an evaluation and Play "
                          "take them.");
}

void ProjectWindow::DrawTaskDetails()
{
    SectionHeader("Contract", task_->name.c_str());
    MutedWrapped(project_.Task().string().c_str());
    if (ImGui::TextLink("Copy the path"))
    {
        ImGui::SetClipboardText(project_.Task().string().c_str());
    }
    ImGui::TextWrapped("Validated schema  %s  |  %zu observations  |  %zu actions", task_->name.c_str(),
        task_->observation.size, task_->actionSize);
    ImGui::TextWrapped("Environment module  %s   Network module  %s", project_.environmentLibrary.c_str(),
        project_.networkLibrary.c_str());
    if (!task_->contract.empty())
    {
        ImGui::TextWrapped("Contract  %s", task_->contract.c_str());
    }
    if (!task_->scenario.empty())
    {
        SectionHeader("Scenario parameters", "what the environment lets a curriculum stage set");
        for (schema::ScenarioParameter const& parameter : task_->scenario)
        {
            MonoText(parameter.name.c_str(), MutedText);
        }
        if (ImGui::TextLink("Open the curriculum"))
        {
            OpenCurriculum();
        }
    }
    if (!task_->metrics.empty())
    {
        SectionHeader("Episode metrics", "reported at the end of each episode");
        for (schema::EpisodeMetric const& metric : task_->metrics)
        {
            bool const flag = metric.kind == schema::MetricKind::Flag;
            ImGui::Text("%s  %s%s%s", metric.name.c_str(), metric.label.c_str(), metric.unit.empty() ? "" : ", ",
                metric.unit.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled(flag ? "(flag: %s.rate)" : "(number: %s.mean)", metric.name.c_str());
        }
        MutedWrapped("The evaluation suites (Evaluation) set gates on them and rank the BEST policy with them.");
    }
}

void ProjectWindow::DrawActionKinds()
{
    bool const running = Running();
    bool confirm = false;
    std::string const count = std::to_string(task_->actionSize) + (task_->actionSize == 1 ? " output" : " outputs");
    SectionHeader("The agent controls", count.c_str());
    if (ImGui::BeginTable("actions", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit))
    {
        ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("Components", ImGuiTableColumnFlags_WidthStretch);
        for (schema::ActionGroup const& group : task_->actions)
        {
            ImGui::PushID(group.name.c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            MonoText(group.name.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
            ImGui::TableNextColumn();
            ImGui::BeginDisabled(running);
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * ActionKindSelectorWidthInEms);
            if (ImGui::BeginCombo("##kind", editor::ActionKindLabel(group.head)))
            {
                for (schema::ActionHead const head : ActionKinds)
                {
                    // A choice can be selected again to change its number of categories.
                    bool const selectable = head != group.head || head == schema::ActionHead::Categorical;
                    if (ImGui::Selectable(editor::ActionKindLabel(head), head == group.head) && selectable)
                    {
                        actionKindGroup_ = group.name;
                        actionKindChoice_ = editor::ActionKindOf(group);
                        actionKindChoice_.head = head;
                        confirm = true;
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            ItemTooltip("The kind of an action: continuous (a value in its bounds, Gaussian head), on/off (Bernoulli "
                        "head) or one choice among several (categorical head).");
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            // Bounds exist for continuous actions only; the description says what each kind needs.
            MutedWrapped(editor::DescribeActionGroup(group).c_str());
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    StatusLine(editor::Health::Watch, "Changing a kind changes the network output.",
        "It rewrites task.json: checkpoints trained before can no longer be loaded, and the environment library "
        "must be rebuilt to read the action as its new kind.");
    if (running)
    {
        MutedWrapped("Stop the running process to change the kind of an action.");
    }
    // The popup is opened here, outside the identifiers of the rows, where it is drawn.
    if (confirm)
    {
        ImGui::OpenPopup(ActionKindPopup);
    }
    DrawActionKindConfirmation();
}

void ProjectWindow::DrawActionKindConfirmation()
{
    if (!ImGui::BeginPopupModal(ActionKindPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        return;
    }
    ImGui::Text("Action '%s' becomes %s.", actionKindGroup_.c_str(), editor::ActionKindLabel(actionKindChoice_.head));
    if (actionKindChoice_.head == schema::ActionHead::Categorical)
    {
        int categories = static_cast<int>(actionKindChoice_.categories);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * ActionKindSelectorWidthInEms);
        ImGui::InputInt("Choices per component", &categories);
        // The task parser asks for at least two; fewer is an on/off action.
        actionKindChoice_.categories = static_cast<std::size_t>(std::max(categories, 2));
    }
    ImGui::SeparatorText("What this changes");
    std::vector<std::filesystem::path> const models = editor::ModelsBoundToTask(project_);
    if (models.empty())
    {
        ImGui::BulletText("No saved model is affected.");
    }
    else
    {
        ImGui::BulletText("The saved models no longer fit the task and cannot be loaded any more:");
        ImGui::Indent();
        for (std::filesystem::path const& model : models)
        {
            ImGui::TextUnformatted(model.lexically_relative(project_.root).generic_string().c_str());
        }
        ImGui::Unindent();
    }
    ImGui::BulletText("The environment library '%s' was built with the current task.json:", project_.environmentLibrary.c_str());
    ImGui::Indent();
    ImGui::TextUnformatted("rebuild it so that it reads this action as its new kind.");
    ImGui::TextUnformatted("Until then Train, Evaluate and Play refuse to start.");
    ImGui::Unindent();
    ImGui::BulletText("The actor needs a %s_head node for this action: see Network.",
        schema::ActionHeadName(actionKindChoice_.head));
    ImGui::Separator();
    if (ImGui::Button("Change"))
    {
        ChangeActionKind(actionKindGroup_, actionKindChoice_);
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel"))
    {
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

bool ProjectWindow::ChangeRewardWeights(std::vector<double> const& weights)
{
    if (!task_)
    {
        Report("task.json cannot be read: fix it before changing a reward weight.", true);
        return false;
    }
    bool saved = false;
    if (ConfigurationLocked())
    {
        Report("Stop the running process before changing a reward weight: a run takes its weights when it starts.",
            true);
    }
    else
    {
        try
        {
            editor::SaveRewardWeights(project_, weights);
            // The page shows what the file now holds, read again.
            task_->rewards = schema::LoadTaskSchema(project_.Task()).rewards;
            saved = true;
            Report("task.json saved: the next training, new or resumed, an evaluation and Play take these reward "
                   "weights.",
                false);
        }
        catch (std::exception const& error)
        {
            Report(std::string("task.json was not changed: ") + error.what(), true);
        }
    }
    // Saved or refused, the fields of the Task page show the weights of task.json again. Last:
    // `weights` may be these fields.
    rewardWeights_ = schema::RewardWeights(*task_);
    return saved;
}

bool ProjectWindow::ChangeActionKind(std::string const& group, editor::ActionKind const& kind)
{
    if (Running())
    {
        Report("Stop the running process before changing the task contract.", true);
        return false;
    }
    if (Unsaved())
    {
        Report("Save the project's changes before changing the kind of an action: the project is reloaded.", true);
        return false;
    }
    try
    {
        editor::SaveActionKind(project_, group, kind);
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    Reload();
    Report("task.json saved: '" + group + "' is now " + editor::ActionKindLabel(kind.head)
            + ". Rebuild the environment library and give the actor its " + schema::ActionHeadName(kind.head)
            + "_head node before training.",
        false);
    return true;
}

std::string ProjectWindow::RunSubtitle() const
{
    std::string subtitle = dashboard_->Subtitle();
    if (subtitle.empty())
    {
        return subtitle;
    }
    if (project_.RunsCommonCurriculum())
    {
        if (auto const progress = editor::ReadCurriculumProgress(scenario_.CurriculumStatus()))
        {
            subtitle += " \xC2\xB7 " + progress->summary;
        }
    }
    return subtitle + ".";
}

void ProjectWindow::DrawRun()
{
    if (BeginViewColumn("run"))
    {
        std::string const subtitle = RunSubtitle();
        bool const viewerOpen = viewer_.Running();
        std::optional<std::size_t> const action = ViewHeader("Run",
            subtitle.empty() ? "The curves and the health of the training, live." : subtitle.c_str(),
            {{viewerOpen ? "Close viewer" : "Open viewer",
                viewerOpen ? "Close the viewer process." : "Open ppokit-viewer on the run's world.",
                !viewerStopAt_.has_value()}});
        if (action)
        {
            if (viewerOpen) RequestViewerStop();
            else OpenViewer();
        }
        DrawWatchedEnvironment();
        DrawCommandLineRun();
        dashboard_->Draw();
        if (std::optional<std::string> const setting = dashboard_->TakeSettingRequest())
        {
            OpenTrainingSetting(*setting);
        }
        DrawLastConsoleLine();
    }
    EndViewColumn();
}

void ProjectWindow::DrawCommandLineRun()
{
    if (running_ || !TrainsWithRunner())
    {
        return;
    }
    if (!control_)
    {
        if (ImGui::TextLink("Connect a command-line run"))
        {
            try { control_ = std::make_unique<ipc::Supervisor>(); }
            catch (std::exception const& error) { Report(error.what(), true); }
        }
        ItemTooltip("Follow and steer a ppokit-run started from a terminal: it gives a private argument to add "
                    "to its command line.");
        return;
    }
    if (ImGui::Button("Copy --control argument"))
        ImGui::SetClipboardText(("--control " + control_->Endpoint()).c_str());
    ItemTooltip("Append this private argument when starting ppokit-run from a terminal.");
    ImGui::SameLine();
    if (ImGui::Button("Disconnect")) control_.reset();
    if (control_ && control_->Connected())
    {
        ImGui::SameLine();
        if (ImGui::Button("Stop attached run")) control_->Request(ipc::Command::Stop);
    }
}

void ProjectWindow::OpenTrainingSetting(std::string const& setting)
{
    section_ = Section::Training;
    if (!training_)
    {
        return; // Settings the Studio does not edit: the Training page says where they are.
    }
    for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
    {
        core::PpoParameter const parameter = static_cast<core::PpoParameter>(index);
        if (setting == core::SpecOf(parameter).name)
        {
            training_->Focus(parameter);
        }
    }
}

void ProjectWindow::DrawLastConsoleLine()
{
    if (console_.empty())
    {
        return;
    }
    ImGui::Spacing();
    ImGui::Separator();
    float const link = ImGui::CalcTextSize("Open console").x + ImGui::GetStyle().ItemSpacing.x;
    float const available = ImGui::GetContentRegionAvail().x - link;
    // A long line is cut, with room for the count of what is left out: the console has it whole.
    PushMonoFont();
    std::size_t const capacity = static_cast<std::size_t>(std::max(available / ImGui::CalcTextSize("0").x, 32.F));
    PopMonoFont();
    std::string const shown = editor::ShortenText(console_.back(), capacity - 24);
    MonoText(shown.c_str(), FaintText);
    ImGui::SameLine(ImGui::GetCursorPosX() + available + ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::TextLink("Open console"))
    {
        section_ = Section::Console;
    }
}

std::vector<std::size_t> ProjectWindow::ConsoleShown(ConsoleFilter filter, std::string const& search) const
{
    std::vector<std::size_t> shown;
    for (std::size_t line = 0; line < console_.size(); ++line)
    {
        editor::ConsoleLine const sorted = editor::ClassifyConsoleLine(console_[line]);
        bool const kept = filter == ConsoleFilter::All || (filter == ConsoleFilter::Evaluations && sorted.evaluation)
            || (filter == ConsoleFilter::Warnings && sorted.warning);
        if (kept && editor::ConsoleLineContains(console_[line], search))
        {
            shown.push_back(line);
        }
    }
    return shown;
}

void ProjectWindow::FilterConsole(ConsoleFilter filter, std::string const& search)
{
    consoleFilter_ = filter;
    std::snprintf(consoleSearch_.data(), consoleSearch_.size(), "%s", search.c_str());
}

void ProjectWindow::DrawConsole()
{
    // The lines take what is left of the height of the page, under the header of the column.
    float const bottom = ImGui::GetCursorScreenPos().y + ImGui::GetContentRegionAvail().y;
    if (BeginViewColumn("console"))
    {
        std::string const search = consoleSearch_.data();
        std::vector<std::size_t> const shown = ConsoleShown(consoleFilter_, search);
        std::optional<std::size_t> const action = ViewHeader("Console",
            "Everything the program writes while it trains, evaluates or plays.",
            {{"Copy", "Copy the lines shown to the clipboard.", !shown.empty()},
                {"Clear", "Empty the console.", !console_.empty()}});
        if (action == std::optional<std::size_t>(0))
        {
            std::string text;
            for (std::size_t const line : shown)
            {
                text += console_[line] + "\n";
            }
            ImGui::SetClipboardText(text.c_str());
        }
        else if (action == std::optional<std::size_t>(1))
        {
            console_.clear();
        }
        DrawConsoleFilters();
        float const height = std::max(bottom - ImGui::GetCursorScreenPos().y - ImGui::GetStyle().WindowPadding.y,
            ImGui::GetTextLineHeightWithSpacing() * MinimumConsoleLines);
        DrawConsoleLines(action == std::optional<std::size_t>(1) ? std::vector<std::size_t>() : shown, height);
    }
    EndViewColumn();
}

void ProjectWindow::DrawConsoleFilters()
{
    struct Choice final
    {
        ConsoleFilter filter;
        char const* label;
        char const* help;
    };
    static constexpr Choice Choices[] = {
        {ConsoleFilter::All, "All", "Every line."},
        {ConsoleFilter::Evaluations, "Evaluations", "The lines about evaluation campaigns and the BEST policy."},
        {ConsoleFilter::Warnings, "Warnings", "Warnings, errors, refusals, and a program that ended on a failure."},
    };
    std::string const search = consoleSearch_.data();
    bool first = true;
    for (Choice const& choice : Choices)
    {
        // The count follows the search, so that a tab says what it will show.
        std::string const label = std::string(choice.label) + " \xC2\xB7 "
            + std::to_string(ConsoleShown(choice.filter, search).size()) + "###console-" + choice.label;
        if (!first)
        {
            ImGui::SameLine(0.F, 0.F);
        }
        first = false;
        if (ToggleChip(label.c_str(), consoleFilter_ == choice.filter, choice.help))
        {
            consoleFilter_ = choice.filter;
        }
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ConsoleSearchWidthInEms);
    ImGui::InputTextWithHint("##console-search", "Find in the console\xE2\x80\xA6", consoleSearch_.data(), consoleSearch_.size());
    ImGui::SameLine();
    ImGui::Checkbox("Follow the end", &followConsole_);
    ItemTooltip("Keep the last line in view while the program writes.");
    ImGui::Spacing();
}

void ProjectWindow::DrawConsoleLines(std::vector<std::size_t> const& shown, float height)
{
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild("console-lines", ImVec2(0.F, height),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_HorizontalScrollbar);
    ImGui::PopStyleColor();
    if (shown.empty())
    {
        MutedWrapped(console_.empty() ? "Nothing yet: the program writes here once it is started."
                                      : "No line matches this filter and this search.");
    }
    PushMonoFont();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(shown.size()));
    while (clipper.Step())
    {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row)
        {
            std::string const& text = console_[shown[static_cast<std::size_t>(row)]];
            editor::ConsoleLine const sorted = editor::ClassifyConsoleLine(text);
            // Green for good news, amber for what to look at, muted for the studio's own lines.
            ImVec4 color = ImGui::GetStyleColorVec4(ImGuiCol_Text);
            if (sorted.good) color = HealthColor(editor::Health::Good);
            else if (sorted.warning) color = HealthColor(editor::Health::Watch);
            else if (sorted.command) color = MutedText;
            ImGui::PushStyleColor(ImGuiCol_Text, color);
            ImGui::TextUnformatted(text.c_str());
            ImGui::PopStyleColor();
        }
    }
    PopMonoFont();
    if (followConsole_ && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.F)
    {
        ImGui::SetScrollHereY(1.F);
    }
    ImGui::EndChild();
}

} // namespace ppokit::studio
