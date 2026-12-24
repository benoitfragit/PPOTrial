// SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AllRightsReserved
/**
 * @file Examples/Cloudbreak/tests/visualiser_tests.cpp
 * @brief The Cloudbreak Visualiseur end to end: a training sends world frames to the view,
 *        an evaluation's replay plays back through it, and the mouse changes the camera.
 * @details A copy of the project whose observer sends to this test's port trains for one
 * update while the test receives its frames; ppokit-run eval --replay then records an
 * episode, which the view shows frame by frame on a recording canvas.
 *
 * Why it matters: the view reads the world ports by position only, so a shifted layout would
 * show a wrong picture without any error.
 */
#include "check.hpp"
#include "test_project.hpp"

#include "ppokit/view/replay.hpp"
#include "ppokit/view/view_library.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

namespace fs = std::filesystem;
using ppo::examples::cloudbreak::tests::RepositoryProject;
using ppo::shared::testing::Check;

/** @brief A text the view drew, and where. */
struct DrawnText final
{
    std::string text;
    float x = 0.F;
    float y = 0.F;
};

/** @brief What the view drew: its texts, its 3D camera, and how many 3D lines. */
struct Recording final
{
    std::vector<DrawnText> texts;
    std::array<float, 3> cameraPosition{};
    std::array<float, 3> cameraTarget{};
    std::size_t lines = 0;
    bool inside3d = false;
    bool balanced = true;

    /** @brief The first text that contains `part`, or null. */
    DrawnText const* Find(std::string const& part) const
    {
        for (DrawnText const& drawn : texts)
        {
            if (drawn.text.find(part) != std::string::npos)
            {
                return &drawn;
            }
        }
        return nullptr;
    }
};

Recording& Of(void* context)
{
    return *static_cast<Recording*>(context);
}

/** @brief A drawing table that records; every function a view may call is present. */
PpokitDraw RecordingDraw(Recording& recording)
{
    PpokitDraw draw{};
    draw.context = &recording;
    draw.width = 1280.F;
    draw.height = 720.F;
    draw.clear = [](void*, PpokitColor) {};
    draw.line2d = [](void*, float, float, float, float, float, PpokitColor) {};
    draw.circle2d = [](void*, float, float, float, int, PpokitColor) {};
    draw.rectangle2d = [](void*, float, float, float, float, int, PpokitColor) {};
    draw.text2d = [](void* context, char const* text, float x, float y, float, PpokitColor) {
        Of(context).texts.push_back({text, x, y});
    };
    draw.begin3d = [](void* context, float const* position, float const* target, float const*, float) {
        Recording& recording = Of(context);
        recording.balanced = recording.balanced && !recording.inside3d;
        recording.inside3d = true;
        std::copy_n(position, 3, recording.cameraPosition.begin());
        std::copy_n(target, 3, recording.cameraTarget.begin());
    };
    draw.end3d = [](void* context) {
        Recording& recording = Of(context);
        recording.balanced = recording.balanced && recording.inside3d;
        recording.inside3d = false;
    };
    draw.line3d = [](void* context, float const*, float const*, PpokitColor) {
        Recording& recording = Of(context);
        recording.balanced = recording.balanced && recording.inside3d;
        ++recording.lines;
    };
    draw.sphere3d = [](void*, float const*, float, PpokitColor) {};
    draw.box3d = [](void*, float const*, float const*, PpokitColor) {};
    draw.grid3d = [](void*, int, float) {};
    draw.loadModel = [](void*, char const*) { return std::int32_t{-1}; };
    draw.drawModel = [](void*, std::int32_t, float const*, PpokitColor) {};
    draw.triangle2d = [](void*, float, float, float, float, float, float, PpokitColor) {};
    draw.triangle3d = [](void*, float const*, float const*, float const*, PpokitColor) {};
    draw.measureText = [](void*, char const*, float) { return 0.F; };
    return draw;
}

Recording Render(ppokit::view::ViewerSession& session)
{
    Recording recording;
    session.Render(RecordingDraw(recording));
    return recording;
}

/** @brief Runs ppokit-run with `arguments` (its output discarded); returns its exit code. */
int RunPpokit(std::string const& arguments)
{
#if defined(_WIN32)
    std::string const command = "\"\"" CLOUDBREAK_PPOKIT_RUN "\" " + arguments + " > NUL 2>&1\"";
    return std::system(command.c_str());
#else
    std::string const command = "\"" CLOUDBREAK_PPOKIT_RUN "\" " + arguments + " > /dev/null 2>&1";
    int const status = std::system(command.c_str());
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

/** @brief Runs ppokit-run while the session receives, so that the socket's buffer never fills. */
int RunWhileReceiving(std::string const& arguments, ppokit::view::ViewerSession& session)
{
    std::atomic<int> code{-1};
    std::atomic<bool> done{false};
    std::thread run([&] {
        code = RunPpokit(arguments);
        done = true;
    });
    while (!done.load())
    {
        session.Poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    run.join();
    session.Poll();
    return code.load();
}

/**
 * @brief A copy of the project that uses the build's libraries, sends its world frames to
 *        `port`, trains on small rollouts and evaluates one episode.
 */
void CopyProject(fs::path const& folder, int port)
{
    using Json = nlohmann::ordered_json;
    fs::copy(RepositoryProject(), folder, fs::copy_options::recursive);
    fs::remove_all(folder / "checkpoints");
    ppo::examples::cloudbreak::tests::PointPilotAtRepository(folder);
    auto const edit = [&](char const* file, auto const& change) {
        Json document;
        {
            std::ifstream input(folder / file);
            document = Json::parse(input);
        }
        change(document);
        std::ofstream(folder / file) << document.dump(2) << '\n';
    };
    edit("project.json", [](Json& project) {
        project["libraries"] = {{"environment", CLOUDBREAK_ENVIRONMENT_LIBRARY}, {"network", CLOUDBREAK_NETWORK_LIBRARY}};
    });
    edit("network.json", [&](Json& network) {
        network["components"] = Json::array({CLOUDBREAK_VISUALISER_LIBRARY});
        network["observers"]["nodes"]["watch"]["config"] = {{"port", port}, {"rate", 240}};
    });
    edit("training.json", [](Json& training) {
        training["ppo"]["rollout_steps"] = 256;
        training["ppo"]["minibatch"] = 256;
        training["ppo"]["epochs"] = 1;
        training["ppo"]["environments"] = 1;
    });
    // Short episodes: the test needs frames, not a whole 400 s patrol (Debug is several times slower).
    edit("curriculum.json", [](Json& curriculum) {
        curriculum["stages"][0]["payload"]["max_seconds"] = 30;
    });
    edit("eval/validation.json", [](Json& suite) {
        suite["seeds"]["count"] = 1;
        suite.erase("during_training");
    });
}

/** @brief One mouse state of the viewer's window. */
PpokitViewInput Mouse(float x, float y, bool left, bool right)
{
    PpokitViewInput input{};
    input.mouseX = x;
    input.mouseY = y;
    input.buttons = (left ? 1U : 0U) | (right ? 2U : 0U);
    return input;
}

/** @brief Presses and releases the right button: the view goes to its next camera. */
void RightClick(ppokit::view::ViewerSession& session)
{
    session.Input(Mouse(0.F, 0.F, false, true));
    session.Input(Mouse(0.F, 0.F, false, false));
}

void LeftClick(ppokit::view::ViewerSession& session, float x, float y)
{
    session.Input(Mouse(x, y, true, false));
    session.Input(Mouse(x, y, false, false));
}

float Distance(std::array<float, 3> const& a, std::array<float, 3> const& b)
{
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

void TrainingAndReplay()
{
    auto const library = ppokit::view::ViewLibrary::Open(CLOUDBREAK_VISUALISER_LIBRARY);
    ppokit::view::ViewerSession session(library, "", 0);
    Check(std::string(session.ViewName()) == "cloudbreak", "the Cloudbreak view is the DLL's view");
    Recording const waiting = Render(session);
    Check(waiting.Find("waiting") != nullptr && waiting.lines == 0, "the view says it waits for a frame");

    auto const stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path const project = fs::temp_directory_path() / ("cloudbreak-visualiser-" + std::to_string(stamp));
    CopyProject(project, session.Port());
    std::string const at = " --project \"" + project.string() + "\"";

    // Training: the observer block of network.json sends the world frames.
    Check(RunWhileReceiving("train --fresh --updates 1" + at, session) == 0, "the copy trains for one update");
    Recording const live = Render(session);
    Check(session.Received() > 0, "training sends world frames to the view");
    Check(live.balanced && live.lines > 0 && live.Find("Cloudbreak  patrol") != nullptr && live.Find("B1") != nullptr,
        "the view draws the arena, the Blue of the first stage and the episode's state");
    Check(live.Find("camera: overview") != nullptr, "the view starts on the overview camera");

    // Replay: eval --replay records the world groups; the same view shows them.
    int const evaluated = RunPpokit("eval --replay" + at);
    fs::path const file = project / "checkpoints" / "evaluation_validation.ppkr";
    Check((evaluated == 0 || evaluated == 3) && fs::exists(file), "eval --replay records the episode");
    std::vector<ppokit::view::ReplayFrame> const frames = ppokit::view::ReadReplay(file);
    Check(frames.size() > 1, "the replay holds the episode's steps");
    ppokit::view::ViewerSession replay(library, "", 0);
    std::vector<unsigned char> bytes;
    frames.front().Unpack(bytes);
    replay.Show(bytes.data(), bytes.size());
    Recording const first = Render(replay);
    Check(first.balanced && first.lines > 0 && first.Find(" 0 / ") != nullptr && first.Find("running") != nullptr,
        "the first frame of the replay is the start of the episode");
    frames.back().Unpack(bytes);
    replay.Show(bytes.data(), bytes.size());
    Recording const last = Render(replay);
    Check(last.Find("running") == nullptr && last.Find("B1") != nullptr,
        "the last frame of the replay shows how the episode ended");

    // Cameras: the overview looks at the arena's centre from afar; a left click on an aircraft
    // follows it; the right button goes to the next camera.
    DrawnText const* const label = last.Find("B1");
    Check(Distance(last.cameraTarget, {0.F, 0.F, 0.F}) < 1.F, "the overview looks at the centre of the arena");
    if (label != nullptr)
    {
        LeftClick(replay, 5.F, 5.F);
        Check(Render(replay).Find("camera: overview") != nullptr, "a click away from every aircraft changes nothing");
        // The label is drawn 8 pixels right of and above the aircraft.
        LeftClick(replay, label->x - 8.F, label->y + 8.F);
        Recording const chase = Render(replay);
        Check(chase.Find("camera: chase") != nullptr && Distance(chase.cameraPosition, chase.cameraTarget) < 2000.F
                && Distance(chase.cameraPosition, last.cameraPosition) > 1000.F,
            "a click on an aircraft follows it from close behind");
        Check(chase.lines >= last.lines, "the chase camera adds the lidar of the Blue it follows");
    }
    RightClick(replay);
    Check(Render(replay).Find("camera: free") != nullptr, "the right button goes to the free camera");
    RightClick(replay);
    Check(Render(replay).Find("camera: overview") != nullptr, "and then back to the overview");

    std::error_code ignored;
    fs::remove_all(project, ignored);
}

} // namespace

int main()
{
    return ppo::shared::testing::Run("Cloudbreak visualiser", [] { TrainingAndReplay(); });
}
