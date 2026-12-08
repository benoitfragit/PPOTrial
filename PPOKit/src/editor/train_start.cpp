/**
 * @file PPOKit/src/editor/train_start.cpp
 * @brief Where the next Train starts from (documented in the header).
 */
#include "ppokit/editor/train_start.hpp"

#include "ppokit/artifacts/artifact.hpp"

#include <algorithm>
#include <exception>

namespace ppokit::editor {
namespace {

bool Has(std::vector<std::string> const& arguments, char const* option)
{
    return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
}

/** @brief "Latest checkpoint: update 870." or, for an unreadable file, that one exists. */
std::string CheckpointSentence(TrainCheckpoint const& checkpoint)
{
    if (!checkpoint.update)
    {
        return "A checkpoint exists (its update cannot be read).";
    }
    return "Latest checkpoint: update " + std::to_string(*checkpoint.update) + ".";
}

} // namespace

TrainStart TrainStartOf(std::vector<std::string> const& arguments)
{
    if (Has(arguments, "--fresh"))
    {
        return TrainStart::Fresh;
    }
    return Has(arguments, "--resume") ? TrainStart::Resume : TrainStart::Default;
}

std::optional<TrainCheckpoint> ReadTrainCheckpoint(std::filesystem::path const& file)
{
    std::error_code error;
    if (!std::filesystem::is_regular_file(file, error))
    {
        return std::nullopt;
    }
    try
    {
        return TrainCheckpoint{artifacts::ReadArtifactHeader(file).updates};
    }
    catch (std::exception const&)
    {
        // A checkpoint of another format, or one being replaced: it exists, that is all we know.
        return TrainCheckpoint{};
    }
}

std::string DescribeTrainStart(std::optional<TrainCheckpoint> const& checkpoint, TrainStart start)
{
    if (!checkpoint)
    {
        return start == TrainStart::Resume ? "No checkpoint yet: Train cannot resume (see Launch settings)."
                                           : "No checkpoint yet: Train starts a new training.";
    }
    std::string const found = CheckpointSentence(*checkpoint);
    switch (start)
    {
    case TrainStart::Fresh:
        return found + " Train starts from scratch and archives that run.";
    case TrainStart::Resume:
        return found + " Train resumes from it.";
    case TrainStart::Default:
        break;
    }
    return found + " Train continues from it by default.";
}

} // namespace ppokit::editor
