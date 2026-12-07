/**
 * @file PPOKit/studio/tests/project_window_tests.cpp
 * @brief The studio on a copy of the reach project, headless: every section draws, the
 *        Overview says where the project stands (and nothing before a first training), the
 *        menu opens the sections, Train / Evaluate / Play start the real program
 *        and its console arrives, Stop ends training cleanly, changes are saved before a
 *        launch, a missing program is explained, a project run by its own program keeps its
 *        settings, a new project is created and opened.
 */
#include "studio_app.hpp"
#include "launch_settings.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/schema/project.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

/** @brief A JSON file, its keys in the order of the file. */
nlohmann::ordered_json ReadOrderedJson(std::filesystem::path const& path)
{
    std::ifstream stream(path);
    return nlohmann::ordered_json::parse(stream);
}

void WriteOrderedJson(std::filesystem::path const& path, nlohmann::ordered_json const& json)
{
    std::ofstream(path) << json.dump(2) << '\n';
}

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

template<typename View>
void Frame(View& view, std::string* renderedText = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    if (renderedText) ImGui::LogToBuffer(2);
    view.Draw();
    if (renderedText)
    {
        *renderedText = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

/** @brief A left click at `point`: press in one frame, release in the next. */
template<typename View>
void Click(View& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
}

bool ConsoleHas(studio::ProjectWindow const& window, std::string const& part)
{
    for (std::string const& line : window.ConsoleLines())
    {
        if (line.find(part) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

/** @brief Joins the process console for an actionable integration-test failure. */
std::string ConsoleText(studio::ProjectWindow const& window)
{
    std::string text;
    for (std::string const& line : window.ConsoleLines())
    {
        if (!text.empty()) text += '\n';
        text += line;
    }
    return text;
}

/** @brief Returns the common runner used by Studio integration tests. */
std::filesystem::path RunnerProgram()
{
    char const* const overrideProgram = std::getenv("PPOKIT_STUDIO_TEST_RUNNER");
    return overrideProgram != nullptr && overrideProgram[0] != '\0'
        ? std::filesystem::path(overrideProgram)
        : std::filesystem::path(PPOKIT_RUN_PROGRAM);
}

/** @brief Draws frames until the program ends (at most 60 s). */
void WaitForProgram(studio::ProjectWindow& window)
{
    for (int frame = 0; frame < 6000 && window.Running(); ++frame)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    Frame(window);
}

/** @brief A copy of the reach project whose commands are short (3 updates, 2 episodes). */
std::filesystem::path CopyReach(std::filesystem::path const& into)
{
    std::filesystem::path const source = PPOKIT_REACH_PROJECT;
    std::filesystem::create_directories(into / "eval");
    for (char const* file : {"task.json", "network.json", "training.json", "curriculum.json", "eval/smoke.json"})
    {
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    }
    schema::Project project;
    project.root = into;
    project.name = "reach";
    project.controlProtocol = "udp/1";
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "3"}};
    project.program.evaluate = schema::ProjectCommandLine{{}, {"eval", "--project", "{project}"}};
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}", "--episodes", "2"}};
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.externalCurriculum = "curriculum.json";
    schema::SaveProject(project);
    return into;
}

/** @brief The settings that the user chooses reach the actual program arguments. */
void LaunchChoices()
{
    using Command = schema::ProjectCommand;
    studio::LaunchSettings choices;
    std::vector<std::string> const train{"train", "--fresh", "--updates", "60", "--save-every", "3"};
    Check(choices.Arguments(Command::Train, train) == train, "project defaults preserve the declared command");
    choices.start = studio::LaunchSettings::Start::Resume;
    choices.budget = studio::LaunchSettings::Budget::Absolute;
    choices.updates = 75;
    Check(choices.Arguments(Command::Train, train) ==
        std::vector<std::string>{"train", "--save-every", "3", "--resume", "--until-update", "75"},
        "explicit resume and absolute budget replace only inherited fields");
    choices.inference.role = "EVAL";
    Check(choices.Arguments(Command::Inference, {"play", "--best", "--realtime", "--suite", "validation"}) ==
        std::vector<std::string>{"play", "--realtime", "--suite", "validation", "--model", "EVAL"},
        "an explicit policy retains the pacing and suite");
    Check(choices.Arguments(Command::Evaluate, {"eval", "--best"}) == std::vector<std::string>{"eval", "--best"},
        "overriding inference preserves the independent evaluation choice");
    choices.evaluation.role = "CUSTOM";
    bool rejected = false;
    try { (void)choices.Arguments(Command::Evaluate, {"eval"}); }
    catch (std::runtime_error const&) { rejected = true; }
    Check(rejected, "an empty custom file cannot launch a different policy by accident");

    // Collection threads: automatic leaves the command as it is, a number replaces the declared one.
    studio::LaunchSettings threads;
    std::vector<std::string> const declared{"train", "--threads", "8", "--save-every", "3"};
    Check(threads.Arguments(Command::Train, declared) == declared && threads.collectionThreads == 0,
        "automatic threads keep the project's command");
    threads.collectionThreads = 2;
    Check(threads.Arguments(Command::Train, declared)
            == std::vector<std::string>{"train", "--save-every", "3", "--threads", "2"},
        "an explicit number of threads replaces the declared one");
    Check(threads.Arguments(Command::Inference, {"play"}) == std::vector<std::string>{"play"},
        "the threads of a training do not reach evaluation or inference");
}

/** @brief Headless host exposing the launch button's position for interaction tests. */
struct LaunchSettingsHost
{
    studio::LaunchSettings settings;
    schema::Project project;
    ImVec2 buttonCenter{};
    /** @brief False for a project with its own program: only the stop timeout is offered. */
    bool runnerOptions = true;

    void Draw()
    {
        ImVec2 const topLeft = ImGui::GetCursorScreenPos();
        buttonCenter = ImVec2(topLeft.x + ImGui::CalcTextSize("Launch settings...").x * 0.5F
                + ImGui::GetStyle().FramePadding.x,
            topLeft.y + ImGui::GetFrameHeight() * 0.5F);
        settings.Draw(project, {}, runnerOptions);
    }
};

/** @brief The launch panel fits a small window, closes, and retains its selections. */
void LaunchSettingsPanel(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.settings.start = studio::LaunchSettings::Start::Resume;
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = io.DisplaySize;
    io.DisplaySize = ImVec2(640.F, 480.F);
    Frame(host);
    Click(host, host.buttonCenter);
    Frame(host);
    ImGuiWindow const* popup = nullptr;
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
    {
        if (window->Active && !window->Hidden && (window->Flags & ImGuiWindowFlags_Popup) != 0)
            popup = window;
    }
    Check(popup != nullptr, "launch settings open as a popup");
    if (popup)
    {
        Check(popup->Size.x <= io.DisplaySize.x * 0.9F + 1.F
                && popup->Size.y <= io.DisplaySize.y * 0.8F + 1.F,
            "launch settings fit the small viewport");
        Check(popup->ScrollMax.y > 0.F, "long launch settings remain accessible by scrolling");
    }
    std::string panel;
    Frame(host, &panel);
    Check(panel.find("Training start") != std::string::npos && panel.find("Graceful stop timeout") != std::string::npos,
        "a project run by ppokit-run chooses its start, its policies and its stop timeout here");
    Check(panel.find("Collection threads") != std::string::npos && panel.find("Automatic") != std::string::npos
            && panel.find("same result with any number") != std::string::npos,
        "the threads of the collection are chosen here, with what they change");
    host.settings.collectionThreads = 3;
    Frame(host, &panel);
    Check(panel.find("Threads") != std::string::npos && host.settings.collectionThreads == 3,
        "an explicit number of threads shows its field and is kept");
    host.settings.collectionThreads = 0;
    host.runnerOptions = false;
    Frame(host, &panel);
    Check(panel.find("Training start") == std::string::npos && panel.find("Graceful stop timeout") != std::string::npos,
        "a project with its own program still has its stop timeout here");
    host.runnerOptions = true;
    Frame(host);
    Click(host, ImVec2(630.F, 470.F));
    Frame(host);
    Check(ImGui::GetCurrentContext()->OpenPopupStack.empty(), "clicking outside closes the launch panel");
    Check(host.settings.start == studio::LaunchSettings::Start::Resume,
        "closing the launch panel retains its choices");
    io.DisplaySize = previousSize;
}

/** @brief A real ppokit-run receives Stop even while its Studio session is negotiating. */
void SupervisedProject(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts its UDP-supervised generic runner");
    Frame(window);
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(!window.Running() && ConsoleHas(window, "Stopped on request") && ConsoleHas(window, "< exit code 0"),
        "UDP stop is confirmed by a successful process exit: " + ConsoleText(window));
    Check(!ConsoleHas(window, "--control"), "the private session endpoint stays out of the console");

    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "1"}};
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}", "--episodes", "1000000",
        "--realtime", "--step-seconds", "0.1"}};
    schema::SaveProject(project);
    studio::ProjectWindow inference(folder, {RunnerProgram()});
    Check(inference.Launch(schema::ProjectCommand::Train), "prepare a local actor for inference");
    WaitForProgram(inference);
    Check(inference.Launch(schema::ProjectCommand::Inference), "launch supervised inference");
    auto const previousSize = ImGui::GetIO().DisplaySize;
    ImGui::GetIO().DisplaySize = ImVec2(640.F, 720.F);
    Frame(inference);
    Frame(inference);
    auto const button = inference.StopButtonCenter();
    Check(button.x >= 0.F && button.x < 640.F && button.y >= 0.F && button.y < 720.F,
        "Stop remains inside a compact window");
    Check(inference.Running(), "long inference is still running before the click");
    auto const trainingBefore = ReadOrderedJson(project.Training());
    auto const evaluationBefore = ReadOrderedJson(project.Evaluations() / "smoke.json");
    inference.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    inference.Evaluation()->Document().Suite(0).episodesPerSeed += 1;
    Check(inference.Unsaved() && !inference.SaveAll() && !inference.Training()->Save()
            && !inference.Network()->Save() && !inference.Evaluation()->Save()
            && ReadOrderedJson(project.Training()) == trainingBefore
            && ReadOrderedJson(project.Evaluations() / "smoke.json") == evaluationBefore,
        "active inference protects every saved configuration even from direct save calls");
    Click(inference, button);
    WaitForProgram(inference);
    Check(!inference.Running() && inference.Status() == "Inference finished.",
        "the real inference Stop button reaches successful OS process exit: " + inference.Status() + '\n'
            + ConsoleText(inference));
    Check(inference.SaveAll() && !inference.Unsaved(), "configuration saving is available after process exit");
    ImGui::GetIO().DisplaySize = previousSize;
}

/**
 * @brief A training of several environments shows, next to the viewer button, the selector of
 *        the environment the viewer watches; choosing one reaches the running ppokit-run.
 */
void WatchedEnvironment(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    std::string before;
    Frame(window, &before);
    Check(before.find("Env 0") == std::string::npos, "nothing to choose while no training runs");
    window.Training()->Document().Set(core::PpoParameter::Environments, 4.0);
    // Without observers nothing watches an environment: there is nothing to choose.
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts a training without observers");
    std::string unobserved;
    Frame(window, &unobserved);
    Check(unobserved.find("Env 0") == std::string::npos, "four environments without observers: no selector");
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    auto network = ReadOrderedJson(folder / "network.json");
    network["components"] = nlohmann::ordered_json::array({PPOKIT_TEST_COMPONENTS});
    network["observers"] = {{"nodes",
                                {{"target", {{"type", "input"}, {"from", "observation.target"}}},
                                    {"watch", {{"type", "component:bounded@1"}, {"config", {{"limit", 1.0e6}}}}}}},
        {"edges", nlohmann::ordered_json::array({nlohmann::ordered_json::array({"target", "watch"})})}};
    WriteOrderedJson(folder / "network.json", network);
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts a training of four environments");
    std::string running;
    Frame(window, &running);
    Check(running.find("Env 0") != std::string::npos && window.WatchedEnvironment() == 0,
        "a training of several environments offers the watched environment, the first by default");
    window.WatchEnvironment(9);
    Check(window.WatchedEnvironment() == 0, "an environment the training does not have is ignored");
    window.WatchEnvironment(2);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!ConsoleHas(window, "The observers now watch environment 2.") && window.Running()
        && std::chrono::steady_clock::now() < deadline)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::string chosen;
    Frame(window, &chosen);
    Check(ConsoleHas(window, "Collecting from 4 environments")
            && ConsoleHas(window, "The observers now watch environment 2.")
            && chosen.find("Env 2") != std::string::npos,
        "the chosen environment reaches the running training: " + ConsoleText(window));
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(!window.Running() && ConsoleHas(window, "< exit code 0"), "the training of four environments stops cleanly");

    // A training of one environment has nothing to choose.
    window.Training()->Document().Set(core::PpoParameter::Environments, 1.0);
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts a training of one environment");
    std::string single;
    Frame(window, &single);
    Check(single.find("Env 0") == std::string::npos, "one environment: no selector");
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
}

void Sections(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    Check(window.Issues().empty(), "a complete project has nothing to look at");
    for (Section const section : {Section::Overview, Section::Network, Section::Training, Section::Evaluation,
             Section::Task, Section::Run, Section::Console})
    {
        window.Show(section);
        Frame(window);
        Frame(window);
    }
    Check(window.Network() != nullptr && window.Training() != nullptr, "network and training settings are open");
    Frame(window);
    Check(window.TrainStart().find("No checkpoint yet: Train starts a new training.") != std::string::npos,
        "before any training, the tooltip of Train says that it starts a new one: " + window.TrainStart());
    Check(window.Evaluation() != nullptr && window.Evaluation()->Document().Suites().size() == 1
            && !window.Evaluation()->Dirty(),
        "the evaluation suites of eval/ are open, unchanged");
}

/**
 * @brief Position in `text` of the first line that is exactly `line`, or the end of the text
 *        when there is none. ImGui ends the lines of its log as the platform does ("\r\n" on
 *        Windows): the carriage return is not part of the line.
 */
std::size_t PositionOfLine(std::string const& text, std::string const& line)
{
    std::size_t start = 0;
    while (start <= text.size())
    {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos)
        {
            end = text.size();
        }
        std::size_t length = end - start;
        if (length > 0 && text[end - 1] == '\r')
        {
            --length;
        }
        if (text.compare(start, length, line) == 0)
        {
            return start;
        }
        start = end + 1;
    }
    return text.size();
}

/**
 * @brief The frame of every view: the top bar says what runs and offers Train, Evaluate and
 *        Play; the menu lists the sections in three groups and opens the one clicked.
 */
void TopBarAndMenu(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    window.Show(Section::Console);
    std::string text;
    Frame(window, &text);
    Check(text.find("Idle") != std::string::npos, "with nothing running the top bar says Idle: " + text);
    Check(text.find("[ Evaluate ]") != std::string::npos && text.find("[ Play ]") != std::string::npos
            && text.find("Inference") == std::string::npos,
        "the top bar offers Evaluate and Play");
    Check(text.find("To look at") == std::string::npos, "a complete project shows no list of problems");
    std::size_t const setUp = PositionOfLine(text, "Set up");
    std::size_t const train = PositionOfLine(text, "Train");
    std::size_t const follow = PositionOfLine(text, "Follow");
    Check(setUp < train && train < follow && follow < text.size(), "the menu has three groups: Set up, Train, Follow");
    for (Section const section : {Section::Overview, Section::Environment, Section::Task, Section::Network, Section::Training,
             Section::Curriculum, Section::Evaluation, Section::Run, Section::Console})
    {
        Click(window, window.NavigationEntryCenter(section));
        Check(window.Shown() == section, "a click on a menu entry opens its section");
    }
}

/** @brief The text of the frame drawn with the pointer on the menu entry of `section`: its tooltip included. */
std::string HoverMenuEntry(studio::ProjectWindow& window, studio::ProjectWindow::Section section)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const center = window.NavigationEntryCenter(section);
    io.AddMousePosEvent(center.x, center.y);
    // A tooltip that just opened is sized in its second frame.
    Frame(window);
    Frame(window);
    std::string text;
    Frame(window, &text);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(window);
    Frame(window);
    return text;
}

/** @brief How many times `part` occurs in `text`. */
std::size_t Occurrences(std::string const& text, std::string const& part)
{
    std::size_t count = 0;
    for (std::size_t found = text.find(part); found != std::string::npos; found = text.find(part, found + part.size()))
    {
        ++count;
    }
    return count;
}

/**
 * @brief A section whose configuration has a problem: an amber dot in the menu whose tooltip
 *        is the message, the same message as the first line of its view, and nothing left
 *        once the problem is fixed.
 */
void SectionIssues(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const training = folder / "training.json";
    nlohmann::ordered_json const valid = ReadOrderedJson(training);
    std::ofstream(training) << "{ this is not JSON";
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        std::string const message = window.IssueText(Section::Training);
        Check(message.find("training.json cannot be read.") != std::string::npos
                && message.find("Fix the file, then open the project again.") != std::string::npos
                && message.find("json.exception") == std::string::npos,
            "a training.json that does not read is a problem of Training, said in plain words: " + message);
        Check(ConsoleHas(window, "! training.json") && ConsoleHas(window, "json.exception"),
            "the Console keeps the error as the reader gave it");
        Check(window.IssueText(Section::Network).empty() && window.IssueText(Section::Task).empty(),
            "the other sections have no problem");
        window.Show(Section::Console);
        Frame(window);
        std::string const hovered = HoverMenuEntry(window, Section::Training);
        Check(Occurrences(hovered, message) == 1,
            "hovering the entry shows the whole message in a tooltip: " + hovered);
        std::string const elsewhere = HoverMenuEntry(window, Section::Task);
        Check(Occurrences(elsewhere, message) == 0, "the entry of a section without problem shows no such message");
        window.Show(Section::Training);
        std::string view;
        Frame(window, &view);
        studio::ViewProblem const problem = window.Issues().front().problem;
        Check(Occurrences(view, problem.summary) == 1 && Occurrences(view, problem.detail) == 1
                && view.find(problem.summary) < PositionOfLine(view, "Training"),
            "the same message is the first line of the view: " + view);
    }
    WriteOrderedJson(training, valid);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Issues().empty(), "once the file is fixed the project has no problem left");
    }

    // A problem only the view finds: a network that opens but does not validate.
    std::filesystem::path const network = folder / "network.json";
    nlohmann::ordered_json const wired = ReadOrderedJson(network);
    nlohmann::ordered_json unwired = wired;
    unwired["actor"]["edges"].erase(unwired["actor"]["edges"].size() - 1);
    WriteOrderedJson(network, unwired);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        std::string const message = window.IssueText(Section::Network);
        Check(window.Network() != nullptr && message.find("The network cannot train yet.") != std::string::npos,
            "a network that opens but does not validate is a problem of Network: " + message);
        window.Show(Section::Network);
        std::string view;
        Frame(window, &view);
        studio::ViewProblem const problem = window.Issues().front().problem;
        Check(Occurrences(view, problem.detail) == 1 && view.find(problem.summary) == std::string::npos,
            "the view of Network says it once, under the graph: " + view);
        window.Show(Section::Console);
        Frame(window);
        Check(HoverMenuEntry(window, Section::Network).find(message) != std::string::npos,
            "the tooltip of the Network entry shows that message");
    }
    WriteOrderedJson(network, wired);
    studio::ProjectWindow fixed(folder, {RunnerProgram()});
    Check(fixed.IssueText(Section::Network).empty(), "once the network is wired again the problem is gone");
}

/**
 * @brief A problem the view finds while the network is edited: the dot of the menu appears
 *        when a block the network needs is removed, and goes once it is back.
 */
void NetworkIssueFollowsTheEdits(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Network);
    Frame(window);
    Frame(window);
    Check(window.IssueText(Section::Network).empty(), "the network of the project validates");
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);
    std::string const broken = window.IssueText(Section::Network);
    Check(broken.find("The network cannot train yet. Block ") == 0 && window.Unsaved(),
        "removing a block the network needs is a problem of Network, said in plain words: " + broken);
    window.Show(Section::Console);
    Frame(window);
    Check(HoverMenuEntry(window, Section::Network).find(broken) != std::string::npos,
        "the tooltip of the Network entry shows that message");
    window.Show(Section::Network);
    Frame(window);
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    Frame(window);
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(window);
    Check(window.IssueText(Section::Network).empty() && !window.Unsaved(), "once the block is back the problem is gone");
    window.Show(Section::Console);
    Frame(window);
    Check(HoverMenuEntry(window, Section::Network).find("cannot train") == std::string::npos,
        "and so is the message of the menu entry");
}

/** @brief The whole text of a file. */
std::string ReadText(std::filesystem::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/** @brief One frame of the whole application in a full-screen window; returns its text, popups included. */
std::string AppFrame(studio::StudioApp& app)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    app.Draw();
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/**
 * @brief Middle of a button of the question asked before leaving: its buttons are the last row
 *        of the popup, in the order Cancel, Discard, Save.
 * @param before Labels of the buttons on its left.
 */
ImVec2 LeaveButton(char const* label, std::initializer_list<char const*> before)
{
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    {
        if (window->Active && std::string(window->Name).find("###unsaved-changes") != std::string::npos)
        {
            ImGuiStyle const& style = ImGui::GetStyle();
            float x = window->Pos.x + style.WindowPadding.x;
            for (char const* other : before)
            {
                x += ImGui::CalcTextSize(other).x + style.FramePadding.x * 2.F + style.ItemSpacing.x;
            }
            x += ImGui::CalcTextSize(label).x * 0.5F + style.FramePadding.x;
            return ImVec2(x, window->Pos.y + window->Size.y - style.WindowPadding.y - ImGui::GetFrameHeight() * 0.5F);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/** @brief A left click at `point` of the application. */
void AppClick(studio::StudioApp& app, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    AppFrame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    AppFrame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    AppFrame(app);
    io.AddMousePosEvent(-1.F, -1.F);
    AppFrame(app);
}

/**
 * @brief Leaving with an unsaved network: the question names the network, lists its changes
 *        in plain words and offers Cancel, Discard and Save.
 */
void LeavingAsksAboutTheNetwork(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::string const saved = ReadText(folder / "network.json");
    studio::StudioApp app(into / "recent.json", {RunnerProgram()});
    Check(app.OpenProject(folder) && app.Project() != nullptr, "the application opens the project");
    AppFrame(app);
    AppFrame(app);
    Check(app.RequestQuit(), "with nothing unsaved the application may quit at once");

    studio::StudioApp edited(into / "recent.json", {RunnerProgram()});
    edited.OpenProject(folder);
    AppFrame(edited);
    AppFrame(edited);
    std::string const added = edited.Project()->Network()->DropBlock("GRU (memory)", ImVec2(300.F, 300.F));
    edited.Project()->Network()->SelectNode(added);
    edited.Project()->Network()->RemoveSelection();
    Check(!edited.Project()->Unsaved(), "a block added then removed leaves nothing to save");
    edited.Project()->Network()->DropBlock("GRU (memory)", ImVec2(300.F, 300.F));
    edited.Project()->Network()->DropBlock("MLP", ImVec2(300.F, 420.F));
    studio::ProjectWindow::LeaveQuestion const question = edited.Project()->UnsavedQuestion();
    Check(question.title == "Save the network before leaving?" && question.lines.size() == 1,
        "only the network changed: the question is about the network");
    Check(question.lines.front() == "2 changes to network.json are not saved: added GRU (memory), added MLP.",
        "the changes are listed in plain words: " + question.lines.front());

    Check(!edited.RequestQuit(), "with an unsaved network the application asks before quitting");
    AppFrame(edited);
    std::string const asked = AppFrame(edited);
    Check(asked.find(question.lines.front()) != std::string::npos && asked.find("[ Cancel ]") != std::string::npos
            && asked.find("[ Discard ]") != std::string::npos && asked.find("[ Save ]") != std::string::npos,
        "the question shows the changes and offers Cancel, Discard and Save: " + asked);
    AppClick(edited, LeaveButton("Cancel", {}));
    Check(!edited.QuitConfirmed() && edited.Project() != nullptr && edited.Project()->Unsaved()
            && ReadText(folder / "network.json") == saved,
        "Cancel stays in the project and writes nothing");

    Check(!edited.RequestQuit(), "the question is asked again");
    AppFrame(edited);
    AppFrame(edited);
    AppClick(edited, LeaveButton("Save", {"Cancel", "Discard"}));
    Check(edited.QuitConfirmed() && ReadText(folder / "network.json").find("mlp_") != std::string::npos,
        "Save writes the network, then the application quits");

    studio::StudioApp discarded(into / "recent.json", {RunnerProgram()});
    discarded.OpenProject(folder);
    AppFrame(discarded);
    AppFrame(discarded);
    std::string const kept = ReadText(folder / "network.json");
    discarded.Project()->Network()->DropBlock("Dense", ImVec2(300.F, 300.F));
    Check(!discarded.RequestQuit(), "a new change asks again");
    AppFrame(discarded);
    AppFrame(discarded);
    AppClick(discarded, LeaveButton("Discard", {"Cancel"}));
    Check(discarded.QuitConfirmed() && ReadText(folder / "network.json") == kept, "Discard quits without writing the change");
}

/** @brief What the frame shows after the menu: the view of the section. */
std::string ViewText(std::string const& frame)
{
    // "Follow" is the caption of the last group of the menu, alone on its line.
    std::size_t const caption = PositionOfLine(frame, "Follow");
    if (caption == frame.size())
    {
        return frame;
    }
    std::size_t const lineEnd = frame.find('\n', caption);
    return lineEnd == std::string::npos ? std::string() : frame.substr(lineEnd + 1);
}

/** @brief A project that was never trained: the Overview shows nothing, on a wide or a narrow window. */
void OverviewOfANewProject(studio::ProjectWindow& window)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = io.DisplaySize;
    window.Show(studio::ProjectWindow::Section::Overview);
    for (ImVec2 const size : {previousSize, ImVec2(640.F, 720.F)})
    {
        io.DisplaySize = size;
        Frame(window);
        std::string text;
        Frame(window, &text);
        Check(!window.Overview().trained, "a project without journal was never trained");
        Check(ViewText(text).find_first_not_of(" \r\n") == std::string::npos,
            "the Overview of a project never trained shows nothing: [" + ViewText(text) + "]");
    }
    io.DisplaySize = previousSize;
}

/** @brief The Overview drawn alone, as the project window hosts it; remembers a click on "Open run". */
struct OverviewHost final
{
    studio::OverviewModel model;
    bool openRun = false;
    /** @brief Middle of the "Open run" link: it ends the first line of the reading column. */
    ImVec2 link{};

    void Draw()
    {
        ImVec2 const start = ImGui::GetCursorScreenPos();
        float const column = std::min(ImGui::GetContentRegionAvail().x,
            studio::ViewColumnWidth * ImGui::GetFontSize() / studio::StudioFontSize);
        link = ImVec2(start.x + column - ImGui::CalcTextSize("Open run").x * 0.5F, start.y + ImGui::GetTextLineHeight() * 0.5F);
        openRun = studio::DrawOverview(model) || openRun;
    }
};

/** @brief The figures of the Overview say what they mean, and the block draws them. */
void OverviewFigures()
{
    using Json = nlohmann::ordered_json;
    // When: today, yesterday, then the date.
    std::time_t const now = std::time(nullptr);
    Check(studio::WhenText(now, now).find("today ") == 0, "a journal written today says so");
    Check(studio::WhenText(now - 24 * 60 * 60, now).find("yesterday ") == 0, "a journal written yesterday says so");
    std::string const older = studio::WhenText(now - 5 * 24 * 60 * 60, now);
    Check(older.size() == 16 && older[4] == '-' && older[13] == ':', "an older journal gives its date and time: " + older);

    // BEST: the metric that ranks it, else the success rate.
    Check(studio::BestFigure(std::nullopt, "stopped.rate").value == "\xE2\x80\x94", "without BEST the figure is a dash");
    eval::BestRecord best;
    best.update = 4200;
    best.report.successRate = 0.95;
    best.report.aggregates = {{"stopped.rate", 0.875}};
    studio::OverviewFigure const ranked = studio::BestFigure(best, "stopped.rate");
    Check(ranked.value == "0.875" && ranked.note == "stopped.rate \xC2\xB7 update 4200", "the BEST shows the metric that ranks it: " + ranked.note);
    studio::OverviewFigure const builtIn = studio::BestFigure(best, "success_rate");
    Check(builtIn.value == "0.95" && builtIn.note.find("success_rate") == 0, "a built-in ranking metric is read from the report");
    studio::OverviewFigure const unranked = studio::BestFigure(best, "");
    Check(unranked.value == "0.95" && unranked.note == "success rate \xC2\xB7 update 4200", "without ranking the BEST shows its success rate");

    // LATEST: the checkpoint and what Train does with it.
    editor::TrainCheckpoint checkpoint;
    checkpoint.update = 4210;
    studio::OverviewFigure const resumes = studio::LatestFigure(checkpoint, editor::TrainStart::Default);
    Check(resumes.value == "4210" && resumes.note == "Train resumes here", "LATEST says where Train resumes");
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Fresh).note.find("starts over") != std::string::npos,
        "a start from scratch chosen in the launch settings is said");
    Check(studio::LatestFigure(std::nullopt, editor::TrainStart::Default).value == "\xE2\x80\x94", "without checkpoint the figure is a dash");

    // Last evaluation.
    runtime::RunLog log;
    Check(studio::EvaluationFigure(log).value == "\xE2\x80\x94", "a run without evaluation shows a dash");
    runtime::EvaluationRecord campaign;
    campaign.update = 4200;
    campaign.suite = "validation";
    campaign.passed = true;
    log.evaluations.push_back(campaign);
    campaign.update = 4300;
    campaign.passed = false;
    log.evaluations.push_back(campaign);
    studio::OverviewFigure const evaluation = studio::EvaluationFigure(log);
    Check(evaluation.value == "failed" && evaluation.note == "validation \xC2\xB7 update 4300", "the last evaluation gives its result, suite and update");

    // Curriculum line: only from a status ppokit-run published.
    Check(!studio::CurriculumLine(Json()) && !studio::CurriculumLine(Json{{"schema", "other/1"}}),
        "without a published status there is no curriculum line");
    Json status = {{"schema", "ppokit.curriculum-status/1"}, {"stage", "downwind"}, {"index", 2U}, {"count", 6U},
        {"window", {{"episodes", 50U}, {"successes", 39U}}}, {"criterion", {{"threshold", 0.92}}}};
    std::optional<studio::OverviewCurriculum> const line = studio::CurriculumLine(status);
    Check(line && line->stage == "stage 3 / 6 \xC2\xB7 downwind" && line->progress && std::fabs(*line->progress - 0.78F) < 1e-4F
            && line->figures == "78 % / 92 %",
        "the curriculum line gives the stage, the progress and the threshold");
    status["window"]["episodes"] = 0U;
    std::optional<studio::OverviewCurriculum> const empty = studio::CurriculumLine(status);
    Check(empty && !empty->progress && empty->figures.empty(), "before any counted episode the line only names the stage");
    status["completed"] = true;
    std::optional<studio::OverviewCurriculum> const completed = studio::CurriculumLine(status);
    Check(completed && completed->stage == "stage 3 / 6 \xC2\xB7 downwind \xC2\xB7 completed" && !completed->progress,
        "a curriculum that passed its last stage says so");

    // The block: everything with a curriculum, no curriculum line without one, nothing when never trained.
    OverviewHost host;
    host.model.trained = true;
    host.model.when = "today 06:10";
    host.model.duration = "2 h 04 min";
    host.model.meanReturn.updates = {1., 2., 3.};
    host.model.meanReturn.values = {0.1, 0.4, 0.6};
    host.model.best = ranked;
    host.model.latest = resumes;
    host.model.evaluation = evaluation;
    host.model.curriculum = line;
    std::string text;
    Frame(host, &text);
    for (char const* part : {"Last training", "today 06:10", "2 h 04 min", "Open run", "Mean episode reward", "BEST", "0.875",
             "LATEST", "4210", "Train resumes here", "Last evaluation", "failed", "Curriculum", "stage 3 / 6", "78 % / 92 %"})
    {
        Check(text.find(part) != std::string::npos, std::string("the Overview shows: ") + part);
    }
    Check(text.find("gamma") == std::string::npos && text.find("Actor") == std::string::npos,
        "the Overview shows neither PPO parameters nor the former diagram");
    Click(host, host.link);
    Check(host.openRun, "a click on Open run is reported");
    host.model.curriculum.reset();
    Frame(host, &text);
    Check(text.find("Curriculum") == std::string::npos && text.find("stage") == std::string::npos && text.find("BEST") != std::string::npos,
        "a project without curriculum has no curriculum line");
    host.model.trained = false;
    Frame(host, &text);
    Check(text.find_first_not_of(" \r\n") == std::string::npos, "never trained: nothing is drawn: [" + text + "]");
}

/** @brief The menu entry of the curriculum opens its page on the stages of the project. */
void CurriculumFromTheMenu(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    window.Show(Section::Overview);
    Frame(window);
    Click(window, window.NavigationEntryCenter(Section::Curriculum));
    Check(window.Shown() == Section::Curriculum, "the Curriculum entry opens the curriculum");
    std::string rendered;
    Frame(window, &rendered);
    Check(rendered.find("near") != std::string::npos && rendered.find("far") != std::string::npos,
        "the curriculum page renders the real stages");
}

/**
 * @brief After a training the Overview says where the project stands, and the curriculum
 *        line is there only while the project has a curriculum switched on.
 */
void OverviewAfterTraining(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
        WaitForProgram(window);
        window.Show(Section::Overview);
        Frame(window);
        std::string text;
        Frame(window, &text);
        studio::OverviewModel const model = window.Overview();
        Check(model.trained && model.meanReturn.values.size() == 3 && model.when.find("today ") == 0,
            "after three updates the Overview has the curve of the training: " + model.when);
        Check(model.latest.value == "3" && model.latest.note == "Train resumes here", "LATEST is the checkpoint of update 3");
        Check(model.curriculum && model.curriculum->stage.find("stage 1 / 2") == 0,
            "the project's curriculum gives its stage: " + (model.curriculum ? model.curriculum->stage : std::string("none")));
        std::string const view = ViewText(text);
        Check(view.find("Last training") != std::string::npos && view.find("LATEST") != std::string::npos
                && view.find("Curriculum") != std::string::npos,
            "the Overview draws the last training and the curriculum line: " + view);

        // Run: the run in one sentence, the viewer, the health line, four tabs, the last console line.
        window.Show(Section::Run);
        Frame(window);
        Frame(window, &text);
        std::string const run = ViewText(text);
        Check(run.find("Update 3 \xC2\xB7 trained") != std::string::npos
                && run.find("curriculum stage 1 of 2 (near)") != std::string::npos && run.find("[ Open viewer ]") != std::string::npos,
            "the header of Run sums the run up and offers the viewer: " + run);
        Check(run.find("Rewards") != std::string::npos && run.find("Learning") != std::string::npos
                && run.find("Probes") != std::string::npos && run.find("Settings") != std::string::npos
                && run.find("Reward weights") == std::string::npos && run.find("PPO \\") == std::string::npos,
            "Run has four tabs: Rewards, Learning, Probes, Settings: " + run);
        Check(run.find("Return per episode") != std::string::npos && run.find("Where the return comes from") != std::string::npos,
            "Rewards opens on the return and where it comes from");
        Check(!window.ConsoleLines().empty() && run.find(window.ConsoleLines().back()) != std::string::npos
                && run.find("Open console") != std::string::npos,
            "the last line of the console closes the page, with the link that opens it: " + run);
        window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Learning);
        Frame(window);
        Frame(window, &text);
        Check(ViewText(text).find("Is the policy changing at a safe pace?") != std::string::npos,
            "Learning asks its questions on the journal of the project: " + ViewText(text));
        window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Rewards);
        window.OpenTrainingSetting("critic_learning_rate");
        Check(window.Shown() == Section::Training && window.Training() != nullptr && window.Training()->AdvancedShown()
                && window.Training()->Focused() == std::optional<core::PpoParameter>(core::PpoParameter::CriticLearningRate),
            "a verdict link opens Training on its setting, advanced settings open");
        Frame(window);
        window.Training()->SetAdvancedShown(false);

        // Console: every line, those about evaluations, the warnings; a search; Clear.
        using Filter = studio::ProjectWindow::ConsoleFilter;
        Check(window.Launch(schema::ProjectCommand::Evaluate), "Evaluate starts the program: " + window.Status());
        WaitForProgram(window);
        std::vector<std::string> const lines = window.ConsoleLines();
        std::vector<std::size_t> const evaluations = window.ConsoleShown(Filter::Evaluations, "");
        Check(window.ConsoleShown(Filter::All, "").size() == lines.size() && !evaluations.empty()
                && evaluations.size() < lines.size(),
            "the console has the lines of the training and of the evaluation; some are about evaluations");
        bool about = true;
        for (std::size_t const line : evaluations)
        {
            about = about && (lines[line].find("evaluation") != std::string::npos || lines[line].find("BEST") != std::string::npos);
        }
        Check(about, "the Evaluations tab keeps the lines about campaigns and the BEST");
        std::vector<std::size_t> const exits = window.ConsoleShown(Filter::All, "EXIT CODE");
        Check(exits.size() == 2 && lines[exits.front()].find("< exit code") == 0,
            "the search keeps the lines that hold the text, whatever the case");
        window.Show(Section::Console);
        Frame(window);
        Frame(window, &text);
        std::string const console = ViewText(text);
        Check(console.find("Everything the program writes while it trains, evaluates or plays.") != std::string::npos
                && console.find("[ Copy ]") != std::string::npos && console.find("[ Clear ]") != std::string::npos
                && console.find("[x] Follow the end") != std::string::npos
                && console.find("All \xC2\xB7 " + std::to_string(lines.size())) != std::string::npos
                && console.find("Evaluations \xC2\xB7 " + std::to_string(evaluations.size())) != std::string::npos
                && console.find("Warnings \xC2\xB7 " + std::to_string(window.ConsoleShown(Filter::Warnings, "").size()))
                    != std::string::npos,
            "the Console page has its actions and its three tabs with their counts: " + console);
        Check(console.find(lines[evaluations.front()]) != std::string::npos && console.find(lines.front()) != std::string::npos,
            "All lists every line");
        window.FilterConsole(Filter::Evaluations, "");
        Frame(window, &text);
        Check(ViewText(text).find(lines[evaluations.front()]) != std::string::npos
                && ViewText(text).find(lines.front()) == std::string::npos,
            "Evaluations leaves the other lines out: " + ViewText(text));
        window.FilterConsole(Filter::All, "no such text anywhere");
        Frame(window, &text);
        Check(ViewText(text).find("No line matches this filter and this search.") != std::string::npos,
            "a search without match says so");
        window.FilterConsole(Filter::All, "");
        Frame(window);
        Click(window, studio::ViewActionCenter(1));
        Frame(window, &text);
        Check(window.ConsoleLines().empty() && ViewText(text).find("Nothing yet") != std::string::npos,
            "Clear empties the console");
    }
    {
        schema::Project project = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(project, false);
    }
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    std::string text;
    Frame(window, &text);
    Check(window.Overview().trained && !window.Overview().curriculum && ViewText(text).find("Curriculum") == std::string::npos,
        "with its curriculum switched off the Overview has no curriculum line");
}

/** @brief The text of the curriculum page of a project, read again from its files. */
std::string CurriculumPage(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    std::string rendered;
    Frame(window, &rendered);
    return rendered;
}

/**
 * @brief The Task page changes the kind of an action: task.json is rewritten, the project is
 *        reloaded with the new kind, and the confirmation names the saved models it invalidates.
 */
void ActionKindEditing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::filesystem::create_directories(folder / "checkpoints");
    std::ofstream(folder / "checkpoints" / "latest.ppokit") << "a model saved for the continuous action";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Task);
    std::string page;
    Frame(window, &page);
    Check(page.find("The agent sees") != std::string::npos && page.find("The agent controls") != std::string::npos
            && page.find("It is rewarded for") != std::string::npos && page.find("(read-only)") == std::string::npos
            && page.find("continuous") != std::string::npos && page.find("Changing a kind changes the network output.") != std::string::npos
            && page.find("Validated schema") == std::string::npos,
        "the Task page offers the kind of each action, 'move' being continuous");

    Check(!window.ChangeActionKind("flaps", ppokit::editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Status().find("no action group 'flaps'") != std::string::npos,
        "an unknown action is refused with the reason, and task.json is kept");
    std::string const before = ReadOrderedJson(folder / "task.json").dump();
    Check(ReadOrderedJson(folder / "task.json").at("actions").at("move").at("head") == "gaussian",
        "the refused change left the action continuous");

    Check(window.ChangeActionKind("move", ppokit::editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Status().find("'move' is now on/off") != std::string::npos
            && window.Status().find("Rebuild the environment library") != std::string::npos,
        "a change of kind is saved and says what to do next: " + window.Status());
    auto const saved = ReadOrderedJson(folder / "task.json");
    Check(saved.at("actions").at("move").at("head") == "bernoulli" && !saved.at("actions").at("move").contains("bounds")
            && saved.dump() != before,
        "task.json holds the on/off action, without the bounds of the continuous one");
    Frame(window, &page);
    Check(page.find("on/off") != std::string::npos, "the reloaded Task page shows the new kind");
    auto const models = ppokit::editor::ModelsBoundToTask(window.Project());
    Check(models.size() == 1 && models.front().filename() == "latest.ppokit",
        "the confirmation can name the saved model the change invalidates");

    // The actor still has its Gaussian head: the training program refuses to run and says why.
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
    WaitForProgram(window);
    bool refused = false;
    for (std::string const& line : window.ConsoleLines())
    {
        refused = refused || line.find("the task has no Gaussian action") != std::string::npos;
    }
    Check(refused && !std::filesystem::exists(folder / "checkpoints" / "policy.ppokit"),
        "training with the head of the former kind is refused by ppokit-run, which names the node to change");
}

/**
 * @brief The Task page changes a reward weight: task.json, the only source of the weights, is
 *        rewritten at once and the next training takes it; a running program refuses the change.
 */
void RewardWeightEditing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Task);
    std::string page;
    Frame(window, &page);
    Check(page.find("It is rewarded for") != std::string::npos
            && page.find("A weight is saved in task.json when its field is left.") != std::string::npos,
        "the Task page offers the weight of each reward channel and says where it is saved: " + page);

    std::string const before = ReadText(folder / "task.json");
    Check(!window.ChangeRewardWeights({0.25, 1.0})
            && window.Status().find("3 reward weights expected, 2 given") != std::string::npos
            && ReadText(folder / "task.json") == before,
        "a wrong number of weights is refused with the reason, and task.json is kept: " + window.Status());

    Check(window.ChangeRewardWeights({0.25, 1.0, 1.0}) && window.Status().find("task.json saved") != std::string::npos,
        "a changed weight is saved: " + window.Status());
    auto const saved = ReadOrderedJson(folder / "task.json");
    Check(saved.at("rewards").at("Progress").at("weight") == 0.25 && saved.at("rewards").at("Time").at("weight") == 1.0
            && saved.at("rewards").at("Goal").at("weight") == 1.0,
        "task.json holds the new weight of the edited channel, and the others as they were");
    Frame(window, &page);
    Check(page.find("0.25") != std::string::npos, "the Task page shows the weight task.json now holds: " + page);

    // A training reads task.json when it starts, and no weight changes while it runs.
    auto project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    schema::SaveProject(project);
    studio::ProjectWindow training(folder, {RunnerProgram()});
    Check(training.Launch(schema::ProjectCommand::Train),
        "Train starts with the edited task.json: " + training.Status());
    Check(!training.ChangeRewardWeights({0.5, 1.0, 1.0})
            && training.Status().find("Stop the running process") != std::string::npos
            && ReadOrderedJson(folder / "task.json") == saved,
        "a weight cannot be changed while a program runs: " + training.Status());
    training.Show(studio::ProjectWindow::Section::Task);
    Frame(training, &page);
    Check(page.find("Stop the running process to change a weight") != std::string::npos,
        "the Task page says why the weights are locked: " + page);
    Click(training, training.StopButtonCenter());
    WaitForProgram(training);
    Check(ConsoleHas(training, "Reward weights (task.json):") && ConsoleHas(training, "Progress 0.25"),
        "the training says the weights it took from task.json: " + ConsoleText(training));
}

/** @brief The curriculum ppokit-run executes is a table of stages, and its progress is in sentences. */
void CommonCurriculumPage(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
    schema::SaveProject(project);

    std::string page = CurriculumPage(folder);
    Check(page.find("[ 1  near ] \xE2\x86\x92 [ 2  far ]") != std::string::npos && page.find("Stage 1 \xC2\xB7 near") != std::string::npos
            && page.find(" \xC2\xB7 now") == std::string::npos,
        "the stages ppokit-run goes through are a row of buttons; before a training none is marked: " + page);
    Check(page.find("Moves on when 80 % of 50 episodes succeed.") != std::string::npos
            && page.find("This stage sets") != std::string::npos && page.find("| Start distance | [0.2, 0.5] |") != std::string::npos
            && page.find("[0.5, 1.5]") == std::string::npos && page.find("| Source |") == std::string::npos,
        "the selected stage says its promotion rule as a sentence and shows only what it sets: " + page);
    Check(page.find("For every stage") != std::string::npos && page.find("| Schema | ppokit.curriculum/1 |") != std::string::npos
            && page.find("| Id | reach-distance |") != std::string::npos, "the values of the whole curriculum are rows of a form");
    Check(page.find("No progress has been published yet") != std::string::npos
            && page.find("Show the progress file") == std::string::npos,
        "before a training, the page says nothing has progressed");
    Check(page.find("Optional. Train on easy scenarios first") != std::string::npos
            && page.find("[x] Use a curriculum") != std::string::npos && page.find("[ Save ]") == std::string::npos
            && page.find("The stages are read-only here") != std::string::npos,
        "the page has its header and its switch; a curriculum the Studio cannot edit offers no Save: " + page);

    // Curriculum switched off: the header, the switch and the explanation; the stages are kept but not shown.
    {
        auto switched = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(switched, false);
    }
    page = CurriculumPage(folder);
    Check(page.find("[ ] Use a curriculum") != std::string::npos
            && page.find("Train runs standard training on the environment as configured.") != std::string::npos
            && page.find("1  near") == std::string::npos && page.find("Moves on") == std::string::npos,
        "a curriculum switched off shows only the explanation: " + page);
    {
        auto switched = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(switched, true);
    }

    std::filesystem::create_directories(folder / "checkpoints");
    WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", nlohmann::ordered_json::parse(R"({
        "schema": "ppokit.curriculum-status/1", "plan": "reach-distance", "stage": "far", "active_stage": "far",
        "index": 1, "count": 2, "completed": false, "window": {"episodes": 31, "successes": 22},
        "updates": {"stage_start": 40, "last": 52},
        "criterion": {"source": "episode", "threshold": 0.8, "window": 50, "updates": 0, "suite": "", "metric": "success",
            "auto_advance": true, "max_seconds": 0.0},
        "last_evaluation": "", "reason": "Maintained: 22/31 successes; validation requires 80% over 50 episodes."})"));
    page = CurriculumPage(folder);
    Check(page.find("Stage 2 of 2: far") != std::string::npos
            && page.find("Moves on when 80 % of 50 episodes succeed.") != std::string::npos
            && page.find("Current window: 22 successes in 31 episodes.") != std::string::npos
            && page.find("Last decision: Maintained: 22/31 successes") != std::string::npos,
        "the progress is said in sentences: the stage, its rule, its window and the last decision: " + page);
    Check(page.find("Show the progress file") != std::string::npos, "the progress file itself can still be opened");
    Check(page.find("[ 1  near ] \xE2\x86\x92 [ 2  far \xC2\xB7 now ]") != std::string::npos
            && page.find("Stage 2 \xC2\xB7 far training is at this stage") != std::string::npos
            && page.find("| Start distance | [0.5, 1.5] |") != std::string::npos && page.find("[0.2, 0.5]") == std::string::npos,
        "the stage training is at is marked in the row and shown first: " + page);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        window.Scenario().SelectCurriculumStage(0);
        std::string chosen;
        Frame(window, &chosen);
        Check(chosen.find("Stage 1 \xC2\xB7 near") != std::string::npos && chosen.find("| Start distance | [0.2, 0.5] |") != std::string::npos
                && chosen.find("training is at this stage") == std::string::npos,
            "another stage can be looked at: " + chosen);
        Check(!window.Unsaved(), "looking at a stage changes nothing");
    }

    WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json",
        nlohmann::ordered_json::parse(R"({"schema": "another/1", "stage": 3})"));
    page = CurriculumPage(folder);
    Check(page.find("not a curriculum status") != std::string::npos && page.find(" of 2: ") == std::string::npos
            && page.find(" \xC2\xB7 now") == std::string::npos
            && page.find("[ 1  near ]") != std::string::npos,
        "an unknown progress file is said to be unknown, never read as a stage; the stages stay shown: " + page);

    // A file that reads but that ppokit-run would refuse: the page and the menu say so, with its message.
    auto refused = ReadOrderedJson(folder / "curriculum.json");
    refused["stages"][0]["promotion"]["window"] = 0;
    WriteOrderedJson(folder / "curriculum.json", refused);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        std::string text;
        Frame(window, &text);
        Check(text.find("ppokit-run would refuse this curriculum.") != std::string::npos
                && text.find("invalid episode criterion of stage 'near'") != std::string::npos
                && text.find("[ 1  near ]") == std::string::npos,
            "a curriculum ppokit-run would refuse is reported with its message: " + text);
        Check(window.IssueText(studio::ProjectWindow::Section::Curriculum).find("ppokit-run would refuse this curriculum.") == 0,
            "and the Curriculum entry of the menu carries the problem");
    }
}

/**
 * @brief ppokit-run runs the curriculum file project.json declares and no other: without one
 *        the page says so, and a training.json that holds stages is refused as ppokit-run
 *        refuses it, with where they go.
 */
void NoCurriculumUnderTheRunner(std::filesystem::path const& folder)
{
    CopyReach(folder);
    {
        auto project = schema::LoadProject(folder);
        project.externalCurriculum.clear();
        schema::SaveProject(project);
    }
    std::string page = CurriculumPage(folder);
    Check(page.find("This project has no curriculum") != std::string::npos
            && page.find("\"externalCurriculum\": \"curriculum.json\"") != std::string::npos
            && page.find("Use a curriculum") == std::string::npos && page.find("Add stage") == std::string::npos
            && page.find("does not run") == std::string::npos,
        "a ppokit-run project without a declared curriculum says where one is declared, and offers no stage editor: " + page);

    auto training = ReadOrderedJson(folder / "training.json");
    training["curriculum"] = nlohmann::ordered_json::parse(R"({"window": 4, "promote_at": 0.5,
        "stages": [{"name": "near", "sample": {"start_distance": 0.2}}, {"name": "far", "sample": {"start_distance": 1.5}}]})");
    WriteOrderedJson(folder / "training.json", training);
    {
        studio::ProjectWindow window(folder, {});
        std::string const problem = window.IssueText(studio::ProjectWindow::Section::Training);
        Check(problem.find("curriculum: a curriculum is not declared in this file") != std::string::npos
                && problem.find("\"externalCurriculum\": \"curriculum.json\"") != std::string::npos,
            "a training.json that holds stages is reported in Training, with where they go: " + problem);
        Check(window.Training() == nullptr, "and the file ppokit-run would refuse is not offered for editing");
    }
    Check(ReadOrderedJson(folder / "training.json") == training, "and they are left as they are in the file");
}

void Launches(studio::ProjectWindow& window)
{
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    Check(window.Unsaved(), "a changed parameter is unsaved");
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
    Check(window.Status().find("changes saved first") != std::string::npos && !window.Unsaved(),
        "changes are saved before training");
    Check(window.Shown() == studio::ProjectWindow::Section::Run, "training shows its curves");
    Check(!window.Launch(schema::ProjectCommand::Evaluate), "a second program waits for the first");
    WaitForProgram(window);
    Check(ConsoleHas(window, "update 3/3") && window.Status() == "Train finished.",
        "the console shows the training, and its end: " + window.Status());
    Check(std::filesystem::exists(window.Project().Journal()), "the journal is in the project's checkpoints");
    Frame(window);
    Check(window.TrainStart().find("Latest checkpoint: update 3. Train continues from it by default.") != std::string::npos,
        "after a training, the tooltip of Train says which checkpoint it continues from: " + window.TrainStart());

    Check(window.Launch(schema::ProjectCommand::Inference), "Inference starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "episode 1:") && ConsoleHas(window, "episode 2:"),
        "inference prints its episodes in the console");
    // The header names the model the program really loaded: its role, file and verified digest.
    Check(window.LoadedModel() && !window.LoadedModel()->role.empty() && window.LoadedModel()->sha256.size() == 64
            && std::filesystem::is_regular_file(window.LoadedModel()->file),
        "inference reports the model it loaded");

    Check(window.Launch(schema::ProjectCommand::Evaluate), "Evaluate starts: " + window.Status());
    Check(!window.LoadedModel(), "a new program forgets the model of the previous one");
    WaitForProgram(window);
    Check(ConsoleHas(window, "reach_smoke"), "the evaluation report is in the console");
    Check(window.LoadedModel() && window.LoadedModel()->sha256.size() == 64,
        "the evaluation reports the model it loaded");
}

void StopTraining(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    schema::Project project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, programs);
    Check(window.Launch(schema::ProjectCommand::Train), "a long training starts");
    for (int frame = 0; frame < 6000 && !ConsoleHas(window, "update "); ++frame)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    Frame(window);
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(ConsoleHas(window, "Stopped on request") && window.Status() == "Train finished.",
        "Stop ends training after an update, with a checkpoint: " + window.Status());
}

void MissingProgram(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(folder, {});
    schema::Project const& project = window.Project();
    Check(project.program.executable == "ppokit-run", "the copy names the common runtime");
    if (schema::FindProgram(project, schema::ProjectCommand::Train, {}).empty())
    {
        Check(!window.Launch(schema::ProjectCommand::Train)
                && window.Status().find("not found: build it") != std::string::npos,
            "a program that is not built is explained: " + window.Status());
    }
}

void StartScreen(std::filesystem::path const& root, std::vector<std::filesystem::path> const& programs)
{
    studio::StudioApp app(root / "recent.txt", programs);
    Frame(app);
    Check(!app.OpenProject(root / "not-a-project") && app.Project() == nullptr, "a folder without project.json is refused");
    Frame(app);
    Check(app.CreateProject("lander", root, false) && app.Project() != nullptr, "a new project is created and opened");
    Check(!schema::LoadProject(root / "lander").RunsCommonCurriculum()
            && std::filesystem::exists(root / "lander" / "curriculum.json"),
        "a new project trains without curriculum unless asked, and keeps one to switch on");
    Check(std::filesystem::exists(root / "lander" / "project.json") && std::filesystem::exists(root / "lander" / "components"),
        "the new project has its files and folders");
    Frame(app);
    Frame(app);
    Check(app.Start().Recent().size() == 1, "the opened project is remembered");
    Check(app.RequestQuit() && app.QuitConfirmed(), "quitting with nothing unsaved needs no question");
}

/**
 * @brief A project run by its own program (here the PC-7 project made so: its own executable,
 *        no training.json, a compiled network): the network opens read-only, the training
 *        settings stay in the program's settings file (no training.json is written), and
 *        nothing is saved.
 */
void ProgramSettingsProject(std::filesystem::path const& into)
{
    std::filesystem::copy(PPOKIT_FLIGHT_PC7_PROJECT, into,
        std::filesystem::copy_options::recursive | std::filesystem::copy_options::skip_existing);
    std::filesystem::remove_all(into / "checkpoints");
    std::filesystem::remove(into / "training.json");
    nlohmann::ordered_json project = ReadOrderedJson(into / "project.json");
    project.erase("libraries");
    project["program"] = {{"executable", "flight_own_program"}, {"train", {"--project", "{project}"}},
        {"evaluate", {"--project", "{project}", "--evaluate"}}, {"inference", {"--project", "{project}"}}};
    project["networkEditable"] = false;
    // A curriculum file is run by ppokit-run only: a program of its own declares none.
    project.erase("externalCurriculum");
    project.erase("externalCurriculumProgress");
    WriteOrderedJson(into / "project.json", project);
    nlohmann::ordered_json network = ReadOrderedJson(into / "network.json");
    network.erase("components");
    network.erase("observers");
    WriteOrderedJson(into / "network.json", network);

    studio::ProjectWindow window(into, {});
    Check(window.Issues().empty(), "the own-program project is complete");
    using Section = studio::ProjectWindow::Section;
    for (Section const section :
        {Section::Overview, Section::Network, Section::Training, Section::Evaluation, Section::Task, Section::Run})
    {
        window.Show(section);
        Frame(window);
        Frame(window);
    }
    window.Show(Section::Overview);
    Frame(window);
    Click(window, window.NavigationEntryCenter(Section::Curriculum));
    std::string curriculum;
    Frame(window, &curriculum);
    Check(curriculum.find("its Train command runs a program of its own") != std::string::npos
            && curriculum.find("Use a curriculum") == std::string::npos,
        "the Curriculum page of an own-program project says that only ppokit-run runs a curriculum file: " + curriculum);
    window.Show(Section::Environment);
    window.Scenario().SetWholeFileShown(true);
    std::string environment;
    Frame(window, &environment);
    Check(environment.find("| Name | Gear up share | Heading offset degrees | Kind | Other settings |") != std::string::npos
            && environment.find("| runway-heading-offset | 0 | [0, 10] | approach | Bearing degrees [0, 0]") != std::string::npos,
        "the stages of the start scale are a table: the fields they all have in columns, the others on the same row: "
            + environment);
    Check(window.Network() != nullptr && window.Network()->ReadOnly(), "a compiled network opens read-only");
    Check(window.Training() == nullptr, "a project with its own settings file has no PPOKit training view");
    Check(!window.Unsaved(), "reading the own-program project changes nothing");
    Check(!window.Launch(schema::ProjectCommand::Train)
            && window.Status().find("'flight_own_program' not found") != std::string::npos,
        "without its program, the launch names it: " + window.Status());
    Check(!std::filesystem::exists(into / "training.json"), "launching writes no training.json");
}

/** @brief All shipped projects must open non-empty Task, Environment and Curriculum pages.
 * This test only reads manifests and settings; it never trains or runs the models.
 */
/** @brief Every regular file under a folder, by relative path, with its bytes. */
std::map<std::string, std::string> FilesOf(std::filesystem::path const& folder)
{
    std::map<std::string, std::string> files;
    for (auto const& entry : std::filesystem::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            std::ifstream stream(entry.path(), std::ios::binary);
            std::ostringstream bytes;
            bytes << stream.rdbuf();
            files[std::filesystem::relative(entry.path(), folder).generic_string()] = bytes.str();
        }
    }
    return files;
}

/**
 * @brief Opening a project, looking at every page and closing it writes nothing: no file of
 *        the project changes, none appears, none disappears.
 */
void OpeningChangesNoFile(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const root = PPOKIT_REPOSITORY_ROOT;
    auto const programs = schema::ReadProgramRegistry(PPOKIT_STUDIO_REGISTRY);
    std::vector<std::filesystem::path> folders = {CopyReach(into)};
    for (char const* relative : {"Examples/FlightControl3D/projects/PC7", "Examples/BlueDefense/projects/BluePatrol"})
    {
        folders.push_back(root / relative);
    }
    for (std::filesystem::path const& folder : folders)
    {
        std::map<std::string, std::string> const before = FilesOf(folder);
        {
            studio::ProjectWindow window(folder, programs);
            for (Section const section : {Section::Overview, Section::Environment, Section::Task, Section::Network,
                     Section::Training, Section::Curriculum, Section::Evaluation, Section::Run, Section::Console})
            {
                window.Show(section);
                Frame(window);
                Frame(window);
            }
            window.Scenario().SetWholeFileShown(true);
            window.Show(Section::Environment);
            Frame(window);
            Check(!window.Unsaved(), folder.filename().string() + ": looking at every page leaves nothing to save");
        }
        Check(FilesOf(folder) == before,
            folder.filename().string() + ": opening, looking at every page and closing changes no file of the project");
    }
}

void ShippedProjectNavigation()
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const root = PPOKIT_REPOSITORY_ROOT;
    auto const programs = schema::ReadProgramRegistry(PPOKIT_STUDIO_REGISTRY);
    for (char const* relative : {"Examples/FlightControl3D/projects/T6", "Examples/FlightControl3D/projects/PC7",
             "Examples/Airspace/projects/RLMission", "Examples/Airspace/projects/RLSNA",
             "Examples/BlueDefense/projects/BluePatrol"})
    {
        studio::ProjectWindow window(root / relative, programs);
        auto const& project = window.Project();
        std::string rendered;
        window.Show(Section::Task);
        Frame(window, &rendered);
        Check(rendered.find("The agent sees") != std::string::npos
            && rendered.find("It is rewarded for") != std::string::npos, project.name + ": the task is visible");
        window.Show(Section::Environment);
        Frame(window, &rendered);
        Check(rendered.find("What the simulation does in each episode.") != std::string::npos,
            project.name + ": the Environment view says what it is for");
        window.Scenario().SetWholeFileShown(true);
        Frame(window, &rendered);
        Check(rendered.find("Environment module") != std::string::npos
            && project.SettingsFile() && rendered.find(project.SettingsFile()->filename().string()) != std::string::npos,
            project.name + ": real environment settings source is visible");
        window.Show(Section::Curriculum);
        Frame(window, &rendered);
        if (!project.externalCurriculum.empty())
            Check(rendered.find("Use a curriculum") != std::string::npos && rendered.find("[ 1  ") != std::string::npos
                && rendered.find("Moves on when") != std::string::npos
                && rendered.find(std::filesystem::path(project.externalCurriculum).filename().string()) != std::string::npos
                && rendered.find("Studio, CLI and CI execute this schedule") != std::string::npos,
                project.name + ": common external curriculum source is visible and executable");
        else
            Check(rendered.find("This project declares no curriculum") != std::string::npos
                || rendered.find("This project has no curriculum") != std::string::npos,
                project.name + ": curriculum availability is explicit: " + rendered);
        Check(!window.Unsaved(), project.name + ": inspection does not change settings");
    }
}

/** @brief Explicit native settings take precedence over obsolete generic files. */
void NativeSettingsSource(std::filesystem::path const& into)
{
    CopyReach(into);
    auto project = schema::LoadProject(into);
    project.learnerSettings = "native.json";
    project.settings = "scenario.json";
    WriteOrderedJson(into / "native.json", {{"formatVersion", 1}, {"sourceMarker", "native-settings-source"}});
    WriteOrderedJson(into / "scenario.json", {{"formatVersion", 1}});
    schema::SaveProject(project);
    auto const previousTraining = ReadOrderedJson(project.Training());
    studio::ProjectWindow window(into, {});
    Check(window.Training() == nullptr, "explicit native learner settings take precedence over training.json");
    window.Show(studio::ProjectWindow::Section::Training);
    std::string rendered;
    Frame(window, &rendered);
    Check(rendered.find("native-settings-source") != std::string::npos, "native settings are actually rendered");
    Check(!window.Unsaved() && ReadOrderedJson(project.Training()) == previousTraining,
        "inspection never rewrites the obsolete generic file");

    WriteOrderedJson(into / "native.json", nlohmann::ordered_json::array());
    studio::ProjectWindow malformed(into, {});
    malformed.Show(studio::ProjectWindow::Section::Training);
    Frame(malformed, &rendered);
    Check(rendered.find("Expected a JSON object") != std::string::npos
            && rendered.find("native.json") != std::string::npos,
        "invalid settings show a source-specific diagnostic instead of an empty page");
}

#if defined(PPOKIT_FLIGHT_ENVIRONMENT)
/** @brief Exercise the actual Flight provider on a scratch project: accepted and rejected draft saves. */
void FlightScenarioEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    std::filesystem::path const source = PPOKIT_FLIGHT_PC7_PROJECT;
    for (char const* file : {"project.json", "task.json", "scenario.json", "curriculum.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto const project = schema::LoadProject(into);
    studio::ScenarioView scenario(project, {PPOKIT_FLIGHT_ENVIRONMENT});
    // A setting of the start scale: the share of rolling starts, in [0, 1).
    std::string const share = "/training/startScale/rolloutStartShare";
    Check(scenario.Editable(), "native flight environment exposes a validated editor");
    auto const before = ReadOrderedJson(into / "scenario.json");
    Check(!scenario.SetScalar("/aircraft", "t6texan2"), "scenario editor cannot modify model contract");
    Check(scenario.SetScalar(share, 1.0) && scenario.Dirty(), "a setting of the start scale becomes an unsaved draft");
    Check(!scenario.Save() && scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == before,
        "provider rejects an invalid start scale without modifying scenario.json: " + scenario.Status());
    scenario.Reload();
    Check(scenario.Dirty(), "refresh does not discard a pending draft");
    Check(scenario.SetScalar(share, 0.2) && scenario.Save(),
        "the real provider validates and saves a corrected start scale: " + scenario.Status());
    auto expected = before;
    expected["training"]["startScale"]["rolloutStartShare"] = 0.2;
    Check(!scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == expected,
        "only the edited scalar changes on disk");
    auto const oldSeconds = before["mission"]["maxSeconds"];
    nlohmann::ordered_json seconds = oldSeconds.is_number_float() ? nlohmann::ordered_json(901.0)
        : nlohmann::ordered_json(std::uint64_t{901});
    Check(scenario.SetScalar("/mission/maxSeconds", seconds) && scenario.Save(),
        "a real environment setting can also be edited and saved");
    expected["mission"]["maxSeconds"] = seconds;
    Check(ReadOrderedJson(into / "scenario.json") == expected, "environment save preserves the remaining settings");
    // An external edit must survive a conflicting Studio draft.
    Check(scenario.SetScalar(share, 0.25), "create conflicting draft");
    auto external = expected;
    external["training"]["startScale"]["rolloutStartShare"] = 0.3;
    WriteOrderedJson(into / "scenario.json", external);
    Check(!scenario.Save() && scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == external,
        "save refuses to overwrite externally modified settings");
    scenario.Revert();
    Check(!scenario.Dirty() && scenario.SetScalar(share, 0.3) && !scenario.Dirty(),
        "discard reloads the actual on-disk value");
    scenario.SetEditingAllowed(false);
    Check(!scenario.SetScalar(share, 0.25), "scenario editing is disabled during a run");
}
#endif

#if defined(PPOKIT_BLUE_ENVIRONMENT)
/** @brief A Blue training starts its configured viewer without a manual View click. */
void BlueTrainingOpensViewer(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    auto const source = std::filesystem::path(PPOKIT_REPOSITORY_ROOT) / "Examples/BlueDefense/projects/BluePatrol";
    for (char const* file : {"project.json", "task.json", "network.json", "training.json",
             "scenario.json", "blue_patrol_training.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto network = ReadOrderedJson(into / "network.json");
    network["components"] = {PPOKIT_BLUE_VISUALISER};
    WriteOrderedJson(into / "network.json", network);
    auto project = schema::LoadProject(into);
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"help"}};
    schema::SaveProject(project);

    // A disposable executable with the viewer's name exercises process launch without a window.
    auto const fakeViewer = into / (std::string("ppokit-viewer")
        + RunnerProgram().extension().string());
    std::filesystem::copy_file(RunnerProgram(), fakeViewer, std::filesystem::copy_options::overwrite_existing);
    studio::ProjectWindow window(into, {RunnerProgram(), fakeViewer});
    Check(window.Launch(schema::ProjectCommand::Train), "Blue training starts");
    Check(window.Status().find("Viewer opened on 'watch'") != std::string::npos,
        "training automatically launches the configured Blue viewer: " + window.Status());
    window.Kill();
    WaitForProgram(window);
}

/** @brief Locate a reward by its schema name so the test follows the actual channel order. */
std::size_t RewardChannelIndex(schema::TaskSchema const& task, std::string const& name)
{
    for (std::size_t index = 0; index < task.rewards.size(); ++index)
        if (task.rewards[index].name == name) return index;
    throw std::runtime_error("Missing Blue reward channel: " + name);
}

/** @brief Validate Blue scenario edits through the real environment on a disposable project. */
void BlueScenarioEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    std::filesystem::path const source = std::filesystem::path(PPOKIT_REPOSITORY_ROOT)
        / "Examples/BlueDefense/projects/BluePatrol";
    for (char const* file : {"project.json", "task.json", "scenario.json", "blue_patrol_training.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto original = ReadOrderedJson(into / "scenario.json");
    original["agentProfiles"] = std::filesystem::absolute(source / original["agentProfiles"].get<std::string>())
        .lexically_normal().generic_string();
    WriteOrderedJson(into / "scenario.json", original);
    auto const project = schema::LoadProject(into);
    studio::ScenarioView view(project, {PPOKIT_BLUE_ENVIRONMENT});
    Check(view.Editable(), "Blue environment exposes a validated scenario editor");

    // The Environment page: the editable settings by group, the search, "changed" with Reset, the unsaved count.
    struct EnvironmentPage final
    {
        studio::ScenarioView* view;
        void Draw() { view->DrawEnvironment(); }
    };
    EnvironmentPage page{&view};
    std::string const teamTitle = ppokit::editor::FieldCaption("blueTeam");
    std::string const countLabel = ppokit::editor::FieldCaption("activeCount");
    std::string text;
    Frame(page, &text);
    Check(text.find("What the simulation does in each episode.") != std::string::npos && text.find(teamTitle) != std::string::npos
            && text.find(countLabel) != std::string::npos,
        "the Environment page lists the settings the environment lets edit, by group: " + text);
    Check(text.find("unsaved") == std::string::npos && text.find("Reset") == std::string::npos
            && text.find("The whole file") == std::string::npos && text.find("Show the whole file") != std::string::npos,
        "nothing is changed, and the whole file stays behind its link");
    std::uint64_t const count = original["blueDefense"]["blueTeam"]["activeCount"].get<std::uint64_t>();
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", count + 1) && view.UnsavedScenarioChanges() == 1,
        "one value changed is one unsaved change");
    Frame(page, &text);
    Check(text.find("1 unsaved change") != std::string::npos && text.find("changed") != std::string::npos
            && text.find("Reset") != std::string::npos,
        "the header counts the change and its row offers Reset: " + text);
    view.SetFind("REDTEAM");
    Frame(page, &text);
    Check(text.find(ppokit::editor::FieldCaption("redTeam")) != std::string::npos && text.find(teamTitle) == std::string::npos,
        "the search keeps the settings whose name or place matches, whatever the case");
    view.SetFind("no such setting");
    Frame(page, &text);
    Check(text.find("No editable setting matches this search.") != std::string::npos, "a search without match says so");
    view.SetFind("");
    view.SetWholeFileShown(true);
    Frame(page, &text);
    Check(text.find("The whole file") != std::string::npos && text.find("Environment module") != std::string::npos
            && text.find("scenario.json") != std::string::npos,
        "the whole file is shown on demand, with its path and its module");
    view.SetWholeFileShown(false);
    view.Revert();
    Check(!view.Dirty() && view.UnsavedScenarioChanges() == 0, "Revert drops the change");

    Check(!view.SetScalar("/formatVersion", std::uint64_t{1}), "scenario contract is read-only");
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{0}), "invalid team draft is editable");
    Check(!view.Save() && ReadOrderedJson(into / "scenario.json") == original,
        "invalid team is rejected without modifying the source");
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{1})
            && view.SetScalar("/blueDefense/redTeam/activeCount", std::uint64_t{0}) && view.Save(),
        "a valid 1v0 scenario is saved: " + view.Status());
    Frame(page, &text);
    Check(text.find("Scenario validated by the environment and saved.") != std::string::npos,
        "the page shows what the environment answered to Save");
    auto expected = original;
    expected["blueDefense"]["blueTeam"]["activeCount"] = 1U;
    expected["blueDefense"]["redTeam"]["activeCount"] = 0U;
    Check(ReadOrderedJson(into / "scenario.json") == expected, "save preserves all unrelated fields");
    // The weights of the Blue task.json are master's mapped weights, and the real ABI applies
    // the full vector ppokit-run gives it from task.json.
    auto const library = ppokit::environment::EnvironmentLibrary::Open(PPOKIT_BLUE_ENVIRONMENT);
    ppokit::environment::Environment environment(library, into, 42U);
    auto const task = schema::LoadTaskSchema(into / "task.json");
    Check(library->Info().rewardChannels == task.rewards.size(), "Blue task and environment channel counts match");
    std::vector<double> weights(library->Info().rewardChannels);
    environment.Weights(weights.data());
    std::vector<double> const masterWeights{
        1., 4., 2., 1., 1.5, 2., 2., 2., 1.5, 1.5, 1., 1., 0.01, 5., 24.};
    bool matchesMaster = weights.size() == masterWeights.size();
    for (std::size_t index = 0; matchesMaster && index < weights.size(); ++index)
        matchesMaster = std::abs(weights[index] - masterWeights[index]) < 1.e-6;
    Check(matchesMaster, "Blue environment exposes master's 15 mapped reward weights in task order");
    Check(schema::RewardWeights(task) == masterWeights, "the Blue task.json holds the same 15 weights");
    auto const ownLoss = RewardChannelIndex(task, "OwnLoss");
    auto const patrol = RewardChannelIndex(task, "PatrolTracking");
    if (ownLoss >= weights.size() || patrol >= weights.size())
        throw std::runtime_error("Blue task reward channel is outside the environment's channel range");
    Check(weights[ownLoss] == 24., "Blue environment starts with master's own-loss weight");
    weights[patrol] = 2.;
    environment.SetWeights(weights.data());
    std::vector<double> applied(weights.size());
    environment.Weights(applied.data());
    Check(applied == weights, "the environment applies the weights it is given, own loss included");
    view.SetEditingAllowed(false);
    Check(!view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{2}),
        "Blue scenario cannot be edited during a run");
}
#endif

/** @brief Edit the CI gate schedule on a copy, including bounds and conflict handling. */
void ExternalCurriculumEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    auto const source = std::filesystem::path(PPOKIT_REPOSITORY_ROOT) / "tools/ci/adaptive_curriculum/gates.json";
    std::filesystem::copy_file(source, into / "gates.json", std::filesystem::copy_options::overwrite_existing);
    schema::Project project;
    project.root = into;
    project.externalCurriculum = "gates.json";
    studio::ScenarioView view(project);
    auto const original = ReadOrderedJson(into / "gates.json");
    Check(!view.SetExternalScalar("/gates/0/blue", std::uint64_t{2}), "fixed gate dimensions are read-only");
    Check(!view.SetExternalScalar("/gates/0/thresholdPercent", std::uint64_t{101}), "threshold is bounded");
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{0}), "duration must be positive");
    Check(!view.SetExternalScalar("/rehearsalEveryBlocks", std::uint64_t{1}), "rehearsal period is bounded");
    Check(view.SetExternalScalar("/gates/0/thresholdPercent", std::uint64_t{80})
            && view.SetExternalScalar("/gates/0/autoAdvance", false) && view.Dirty(),
        "gate parameters are editable");
    view.Reload();
    Check(view.Dirty() && view.Save(), "refresh retains and save writes a curriculum draft");
    auto expected = original;
    expected["gates"][0]["thresholdPercent"] = 80U;
    expected["gates"][0]["autoAdvance"] = false;
    Check(ReadOrderedJson(into / "gates.json") == expected, "save preserves the gate sequence");
    Check(view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "prepare conflicting draft");
    expected["gates"][0]["maxSeconds"] = 200U;
    WriteOrderedJson(into / "gates.json", expected);
    Check(!view.Save() && ReadOrderedJson(into / "gates.json") == expected, "external changes are not overwritten");
    view.SetEditingAllowed(false);
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "editing is disabled during a run");
}

int Run()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1500.F, 920.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_project_window_tests";
    std::error_code removed;
    std::filesystem::remove_all(root, removed);
    std::filesystem::path const folder = CopyReach(root / "reach");
    std::vector<std::filesystem::path> const programs{RunnerProgram()};
    {
        studio::ProjectWindow window(folder, programs);
        Sections(window);
        TopBarAndMenu(window);
        OverviewOfANewProject(window);
        CurriculumFromTheMenu(window);
        Launches(window);
    }
    LaunchChoices();
    LaunchSettingsPanel(folder);
    SupervisedProject(root / "supervised");
    WatchedEnvironment(root / "watched_environment");
    StopTraining(folder, programs);
    MissingProgram(folder);
    ProgramSettingsProject(root / "own_program");
    ShippedProjectNavigation();
    OpeningChangesNoFile(root / "untouched");
    NativeSettingsSource(root / "native_settings");
    ExternalCurriculumEditing(root / "external_curriculum_editor");
    CommonCurriculumPage(root / "common_curriculum_page");
    NoCurriculumUnderTheRunner(root / "no_curriculum");
    ActionKindEditing(root / "action_kind");
    RewardWeightEditing(root / "reward_weights");
    SectionIssues(root / "section_issues");
    OverviewFigures();
    OverviewAfterTraining(root / "overview");
    NetworkIssueFollowsTheEdits(root / "network_issue");
    LeavingAsksAboutTheNetwork(root / "leaving");
#if defined(PPOKIT_FLIGHT_ENVIRONMENT)
    FlightScenarioEditing(root / "flight_editor");
#endif
#if defined(PPOKIT_BLUE_ENVIRONMENT)
    BlueScenarioEditing(root / "blue_editor");
    BlueTrainingOpensViewer(root / "blue_viewer");
#endif
    StartScreen(root, programs);

    std::filesystem::remove_all(root, removed);
    ImNodes::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    try
    {
        if (Run() != 0)
        {
            std::cerr << failures << " project window check(s) failed\n";
            return 1;
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "studio project window checks passed\n";
    return 0;
}
