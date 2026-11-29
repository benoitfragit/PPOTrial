/**
 * @file PPOKit/tests/train_start_tests.cpp
 * @brief The studio's "where Train starts from" line: the checkpoint on disk and the launch
 *        command, never a guess.
 */
#include "ppokit/editor/train_start.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

using ppokit::editor::DescribeTrainStart;
using ppokit::editor::ReadTrainCheckpoint;
using ppokit::editor::TrainCheckpoint;
using ppokit::editor::TrainStart;
using ppokit::editor::TrainStartOf;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void ReadsTheCommand()
{
    Check(TrainStartOf({"train", "--project", "."}) == TrainStart::Default, "no option: the default start");
    Check(TrainStartOf({"train", "--resume", "--updates", "10"}) == TrainStart::Resume, "--resume");
    Check(TrainStartOf({"train", "--fresh"}) == TrainStart::Fresh, "--fresh");
    Check(TrainStartOf({"train", "--resume", "--fresh"}) == TrainStart::Fresh, "--fresh wins, as in ppokit-run");
    Check(TrainStartOf({"train", "--project", "--fresh-air"}) == TrainStart::Default, "only the exact option counts");
}

void SaysWhereTrainStarts()
{
    Check(DescribeTrainStart(std::nullopt, TrainStart::Default) == "No checkpoint yet: Train starts a new training."
            && DescribeTrainStart(std::nullopt, TrainStart::Fresh) == "No checkpoint yet: Train starts a new training.",
        "without a checkpoint Train starts a new training");
    Check(DescribeTrainStart(std::nullopt, TrainStart::Resume)
            == "No checkpoint yet: Train cannot resume (see Launch settings).",
        "a required resume without a checkpoint is announced before the launch");
    TrainCheckpoint const checkpoint{870};
    Check(DescribeTrainStart(checkpoint, TrainStart::Default)
            == "Latest checkpoint: update 870. Train continues from it by default.", "the default continues");
    Check(DescribeTrainStart(checkpoint, TrainStart::Resume) == "Latest checkpoint: update 870. Train resumes from it.",
        "a required resume");
    Check(DescribeTrainStart(checkpoint, TrainStart::Fresh)
            == "Latest checkpoint: update 870. Train starts from scratch and archives that run.", "a fresh start");
    Check(DescribeTrainStart(TrainCheckpoint{}, TrainStart::Default)
            == "A checkpoint exists (its update cannot be read). Train continues from it by default.",
        "an unreadable checkpoint is said to exist, its update is not invented");
}

void ReadsTheCheckpointOnDisk()
{
    namespace fs = std::filesystem;
    fs::path const folder = fs::temp_directory_path() / "ppokit_train_start_tests";
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    fs::create_directories(folder);
    Check(!ReadTrainCheckpoint(folder / "latest.ppokit"), "no file: no checkpoint");
    Check(!ReadTrainCheckpoint(folder), "a folder is not a checkpoint");
    std::ofstream(folder / "latest.ppokit") << "not a PPOKit artifact\n";
    auto const foreign = ReadTrainCheckpoint(folder / "latest.ppokit");
    Check(foreign && !foreign->update, "a file of another format exists, without an update");
    fs::remove_all(folder, ignored);
}

} // namespace

int main()
{
    ReadsTheCommand();
    SaysWhereTrainStarts();
    ReadsTheCheckpointOnDisk();
    if (failures != 0)
    {
        std::cerr << failures << " train start check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit train start tests passed\n";
    return EXIT_SUCCESS;
}
