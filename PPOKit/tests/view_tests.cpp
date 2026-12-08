/**
 * @file PPOKit/tests/view_tests.cpp
 * @brief A Visualiseur end to end, without a window: its observer sends frames in UDP, the
 *        viewer session receives them and its view draws them through a recording PpokitDraw.
 *        Also the frame format itself, and damaged frames.
 */
#include "ppokit/component/library.hpp"
#include "ppokit/view/frames.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/view_library.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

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

/** @brief What a view drew in one frame. */
struct Recording final
{
    std::vector<std::pair<float, float>> circles;
    std::vector<std::string> texts;
};

void RecordClear(void*, PpokitColor) {}
void RecordLine(void*, float, float, float, float, float, PpokitColor) {}
void RecordCircle(void* context, float x, float y, float, int, PpokitColor)
{
    static_cast<Recording*>(context)->circles.emplace_back(x, y);
}
void RecordRectangle(void*, float, float, float, float, int, PpokitColor) {}
void RecordText(void* context, char const* text, float, float, float, PpokitColor)
{
    static_cast<Recording*>(context)->texts.emplace_back(text);
}

PpokitDraw RecordingDraw(Recording& recording)
{
    PpokitDraw draw{};
    draw.context = &recording;
    draw.width = 640.F;
    draw.height = 480.F;
    draw.clear = &RecordClear;
    draw.line2d = &RecordLine;
    draw.circle2d = &RecordCircle;
    draw.rectangle2d = &RecordRectangle;
    draw.text2d = &RecordText;
    return draw;
}

void Frames()
{
    view::FrameWriter writer({{"pose", 3}, {"rewards", 2}}, 4);
    float const pose[6] = {1.F, 2.F, 3.F, 4.F, 5.F, 6.F};
    float const rewards[4] = {0.5F, -1.F, 0.25F, 2.F};
    float const* const values[2] = {pose, rewards};
    std::size_t const size = writer.Write(9, 2, values);
    std::optional<view::Frame> const frame = view::ReadFrame(writer.Data(), size);
    Check(frame && frame->sequence == 9 && frame->agents == 2 && frame->ports.size() == 2, "a frame reads back");
    Check(frame && frame->Value("pose", 1, 2) == 6.F && frame->Value("rewards", 0, 1) == -1.F,
        "values are found by port, agent and index");
    Check(frame && frame->Value("wind", 0, 0, -7.F) == -7.F, "an absent port gives the fallback");
    Check(!view::ReadFrame(writer.Data(), size - 1), "a truncated frame is refused");
    std::vector<unsigned char> damaged(writer.Data(), writer.Data() + size);
    damaged[0] = 'X';
    Check(!view::ReadFrame(damaged.data(), damaged.size()), "a datagram that is not a frame is refused");
    Check(writer.Write(1, 5, values) == 0, "more agents than planned are not written");
}

/** @brief Runs of zeros are counted, short ones kept; what does not describe the bytes is refused. */
void ZeroRunPacking()
{
    std::vector<unsigned char> packed;
    std::vector<unsigned char> restored;
    auto const roundTrips = [&](std::vector<unsigned char> const& bytes) {
        view::PackZeroRuns(bytes.data(), bytes.size(), packed);
        return view::UnpackZeroRuns(packed.data(), packed.size(), bytes.size(), restored) && restored == bytes;
    };
    std::vector<unsigned char> sparse(4000, 0);
    sparse[0] = 7;
    sparse[1] = 0;
    sparse[2] = 9;
    sparse[1999] = 1;
    sparse[3999] = 2;
    Check(roundTrips(sparse) && packed.size() < 64, "a row of zeros with a few values packs to a few bytes");
    Check(roundTrips({}) && packed.empty(), "no byte packs to nothing");
    Check(roundTrips(std::vector<unsigned char>(100, 0)), "zeros alone round-trip");
    Check(roundTrips({1, 2, 3, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0}), "short runs and a zero at the end round-trip");
    std::vector<unsigned char> dense(300);
    for (std::size_t index = 0; index < dense.size(); ++index)
    {
        dense[index] = static_cast<unsigned char>(index % 251 + 1);
    }
    Check(roundTrips(dense) && packed.size() == dense.size() + 8, "bytes without zeros cost two counts more");
    view::PackZeroRuns(sparse.data(), sparse.size(), packed);
    Check(!view::UnpackZeroRuns(packed.data(), packed.size(), sparse.size() - 1, restored)
            && !view::UnpackZeroRuns(packed.data(), packed.size(), sparse.size() + 1, restored)
            && !view::UnpackZeroRuns(packed.data(), packed.size() - 1, sparse.size(), restored),
        "a packed form of another size, or cut, is refused");
}

/** @brief A replay file round-trips: frames regrouped by port, episodes and steps kept; damage is refused. */
void ReplayFile()
{
    namespace fs = std::filesystem;
    fs::path const file = fs::temp_directory_path() / "ppokit_view_tests.ppkr";
    // Rows of 5 values: a "pose" group of 3 then a "wind" group of 2.
    {
        view::ReplayWriter writer(file, {{"pose", 3, 0}, {"wind", 2, 3}}, 5, 2);
        float const first[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        float const second[5] = {11, 12, 13, 14, 15};
        Check(writer.Write(0, 0, 2, first) && writer.Write(1, 7, 1, second), "steps are recorded");
        Check(!writer.Write(1, 8, 3, first), "a step with more agents than planned is not recorded");
        Check(writer.Frames() == 2, "two frames were written");
    }
    std::vector<view::ReplayFrame> const frames = view::ReadReplay(file);
    Check(frames.size() == 2 && frames[0].episode == 0 && frames[1].episode == 1 && frames[1].step == 7,
        "the replay reads back with its episodes and steps");
    std::vector<unsigned char> bytes;
    frames[0].Unpack(bytes);
    auto const frame = view::ReadFrame(bytes.data(), bytes.size());
    Check(frame && frame->agents == 2 && frame->Value("pose", 1, 0) == 6.F && frame->Value("wind", 0, 1) == 5.F
            && frame->Value("wind", 1, 0) == 9.F,
        "each agent's row is split into its groups");
    // A file cut in a frame, and a file that is not a replay.
    fs::resize_file(file, fs::file_size(file) - 3);
    bool refused = false;
    try
    {
        (void)view::ReadReplay(file);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("replay cut in frame 1") != std::string::npos;
    }
    Check(refused, "a replay cut in a frame is refused, naming the frame");
    {
        std::ofstream other(file, std::ios::binary | std::ios::trunc);
        other << "not a replay at all";
    }
    refused = false;
    try
    {
        (void)view::ReadReplay(file);
    }
    catch (std::runtime_error const&)
    {
        refused = true;
    }
    Check(refused, "a file that is not a replay is refused");
    // A frame whose packed bytes do not describe its size.
    {
        view::ReplayWriter writer(file, {{"pose", 3, 0}}, 3, 1);
        float const row[3] = {1, 0, 2};
        (void)writer.Write(0, 0, 1, row);
    }
    {
        // The frame's size is the third number after the 8 bytes of the file's header.
        std::fstream damaged(file, std::ios::binary | std::ios::in | std::ios::out);
        damaged.seekp(8 + 2 * sizeof(std::uint32_t));
        std::uint32_t const wrong = 5;
        damaged.write(reinterpret_cast<char const*>(&wrong), sizeof(wrong));
    }
    refused = false;
    try
    {
        (void)view::ReadReplay(file);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("damaged replay (frame 0)") != std::string::npos;
    }
    Check(refused, "a frame that does not unpack to its size is refused");
    fs::remove(file);
}

/** @brief Playback: time advances frames, pause holds, steps move one frame, speed scales, the end holds. */
void ReplayPlayback()
{
    view::ReplayPlayer player(100, 10.0);
    Check(player.Index() == 0 && !player.Paused() && player.Speed() == 1.0, "a replay starts on its first frame");
    player.Advance(0.25);
    Check(player.Index() == 2, "at 10 frames per second, 0.25 s shows the third frame");
    player.ScaleSpeed(2.0);
    player.Advance(1.0);
    Check(player.Index() == 22 && player.Speed() == 2.0, "double speed shows twice the frames");
    player.TogglePause();
    player.Advance(5.0);
    Check(player.Index() == 22 && player.Paused(), "a paused replay does not advance");
    player.Step(1);
    player.Step(1);
    player.Step(-1);
    Check(player.Index() == 23, "steps move frame by frame, both ways");
    player.Step(-1000);
    Check(player.Index() == 0, "a step never leaves the replay");
    player.TogglePause();
    player.Advance(1000.0);
    Check(player.Index() == 99 && player.AtEnd(), "playback holds the last frame");
    for (int index = 0; index < 20; ++index) player.ScaleSpeed(2.0);
    Check(player.Speed() == 16.0, "the speed is bounded");
    player.Restart();
    Check(player.Index() == 0 && !player.Paused(), "a restart plays from the first frame");
    bool refused = false;
    try
    {
        view::ReplayPlayer const empty(0, 10.0);
    }
    catch (std::invalid_argument const&)
    {
        refused = true;
    }
    Check(refused, "an empty replay cannot be played");
}

void EndToEnd()
{
    auto const library = view::ViewLibrary::Open(PPOKIT_TEST_VIEW);
    view::ViewerSession session(library, "", 0);
    Check(std::string(session.ViewName()) == "dots" && session.SecondsSinceLast() < 0.0,
        "the first view is shown, waiting for data");
    Recording waiting;
    session.Render(RecordingDraw(waiting));
    Check(waiting.texts.size() == 1 && waiting.texts[0] == "waiting", "the view says it waits");

    // The observer half of the same DLL, as ppokit-run calls it after a step of two agents.
    auto const components = component::Library::Open(PPOKIT_TEST_VIEW, {});
    component::ComponentRef const dots = components->Find("dots", 1);
    Check(dots.manifest->capabilities.observer, "the Visualiseur's observer is an observer");
    std::string const config = component::ValidateConfig(*dots.manifest,
        "{\"port\": " + std::to_string(session.Port()) + ", \"rate\": 100000}");
    component::Instance observer(dots, config, "{\"N\":2}", 1);
    float points[8] = {0.1F, 0.2F, 0.3F, 0.4F, 1.F, 2.F, 3.F, 4.F};
    std::uint32_t const shape[2] = {2, 2};
    PpokitBuffer input{points, PPOKIT_DTYPE_F32, 2, shape};
    observer.Forward(2, &input, nullptr, nullptr);

    for (int attempt = 0; attempt < 200 && session.Received() == 0; ++attempt)
    {
        session.Poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    Check(session.Received() == 1 && session.SecondsSinceLast() >= 0.0, "the frame arrives in UDP");
    Recording drawn;
    session.Render(RecordingDraw(drawn));
    Check(drawn.circles.size() == 4 && drawn.circles[3].first == 300.F && drawn.circles[3].second == 400.F,
        "the view draws every point of both agents");
    Check(!drawn.texts.empty() && drawn.texts.back() == "frame 0", "the view shows the frame number");
    PpokitViewInput zoom{};
    zoom.wheel = 1.F;
    session.Input(zoom);
    Recording zoomed;
    session.Render(RecordingDraw(zoomed));
    Check(zoomed.circles.size() == 4 && zoomed.circles[0].first == 20.F, "input reaches the view");

    // A recorded frame is shown like a received one (a replay): one agent, one point.
    view::FrameWriter recorded({{"points", 2}}, 1);
    float const replayed[2] = {0.5F, 0.6F};
    float const* const replayedValues[1] = {replayed};
    std::size_t const recordedSize = recorded.Write(41, 1, replayedValues);
    session.Show(recorded.Data(), recordedSize);
    Recording shown;
    session.Render(RecordingDraw(shown));
    Check(session.Received() == 2 && !shown.texts.empty() && shown.texts.back() == "frame 41",
        "a recorded frame handed to the session is shown by the view");

    std::string message;
    try
    {
        view::ViewerSession unknown(library, "radar", 0);
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    Check(message.find("has no view 'radar' (views: dots)") != std::string::npos, "an unknown view is named");
}

} // namespace

int main()
{
    try
    {
        Frames();
        ZeroRunPacking();
        ReplayFile();
        ReplayPlayback();
        EndToEnd();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " view check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit view tests passed\n";
    return EXIT_SUCCESS;
}
